"""Short-horizon, fixed-target purchasing proxies using causal future costs.

This is a separate declared ten-second protocol. It neither changes the older
60-second gate nor submits orders. Observed future books provide labels and
later quote-proxy scoring only; a controller receives current prefix features.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict,dataclass
from decimal import Decimal,localcontext,ROUND_FLOOR
import itertools
import json
import math

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .python_data import DataError
from .cost_curve_data import FEATURE_NAMES,build_cost_dataset
from .cost_curve_models import _physical,_day_weights
from .slope_strategy import (StrategyConfig,StrategyError,BASE_FEATURES,NS,_prepare,
    _partitions,_program_windows,VisibleLiquidityLedger,parse_ask_ladder)

VERSION='causal-future-cost-fixed-target-acquisition-v1'
INPUT_FEATURES=list(dict.fromkeys([*BASE_FEATURES,*FEATURE_NAMES,'slope_asymmetry']))
POLICIES=('fastest_feasible','twap','future_L_only','future_power','future_flex')
MAX_PROGRAM_CASES=10000


def _number(value,name,positive=False):
    if isinstance(value,(str,bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)):
        raise DataError('Use a finite numeric acquisition setting: '+name)
    result=float(value)
    if not math.isfinite(result) or result<0 or positive and result==0:
        raise DataError('Invalid acquisition setting: '+name)
    return result


@dataclass(frozen=True)
class AcquisitionConfig:
    quantity:float=100.
    history_seconds:int=10
    forecast_seconds:int=10
    deadline_seconds:int=10
    step_seconds:int=1
    max_child_quantity:float=25.
    max_depth_fraction:float=.05
    latency_steps:int=1
    quantity_quantum:float=5.
    risk_bps:tuple=(0.,.1,1.)
    primary_risk_bps:float=0.
    fee_scenarios:tuple=(0.,.01)
    primary_fee:float=0.
    adverse_bps:float=0.
    budget_buffer_bps:float=100.
    max_programs_per_day:int=200
    start_time_ny:str='09:30'
    end_time_ny:str='16:00'
    selected_dates:tuple|None=None

    def validate(self):
        for key,low,high in [('history_seconds',2,120),('forecast_seconds',1,60),
            ('deadline_seconds',1,60),('max_programs_per_day',1,1000)]:
            if type(getattr(self,key)) is not int or not low<=getattr(self,key)<=high:
                raise DataError('Invalid acquisition integer setting: '+key)
        if self.step_seconds!=1 or self.latency_steps!=1 or self.forecast_seconds!=self.deadline_seconds:
            raise DataError('Short acquisition requires one-second steps/latency and matching forecast/deadline')
        for key in ('quantity','max_child_quantity','max_depth_fraction','quantity_quantum'):
            _number(getattr(self,key),key,True)
        if (self.max_depth_fraction>1 or self.quantity/self.quantity_quantum>200
                or self.quantity_quantum>self.quantity or self.quantity>1e6):
            raise DataError('Acquisition quantity grid or depth cap exceeds its bound')
        for key in ('risk_bps','fee_scenarios'):
            values=getattr(self,key)
            if type(values) is not tuple or not 1<=len(values)<=8:
                raise DataError('Use bounded immutable acquisition scenarios')
            converted=[_number(v,key) for v in values]
            if len(set(converted))!=len(converted) or max(converted)>100:
                raise DataError('Acquisition scenarios must be distinct and bounded')
        if self.primary_risk_bps not in self.risk_bps or self.primary_fee not in self.fee_scenarios:
            raise DataError('Primary acquisition scenarios must be included')
        _number(self.adverse_bps,'adverse bps');_number(self.budget_buffer_bps,'budget buffer')
        if self.adverse_bps>1000 or self.budget_buffer_bps>10000:
            raise DataError('Acquisition price/cash sensitivity exceeds its bound')
        self.strategy_config().validate()
        return self

    def strategy_config(self,model_config=None):
        model_config=model_config or AcquisitionModelConfig()
        return StrategyConfig(horizon_seconds=self.forecast_seconds,lookback_seconds=self.history_seconds,
            deadline_seconds=self.deadline_seconds,step_seconds=1,quantity=self.quantity,
            max_child_quantity=self.max_child_quantity,max_depth_fraction=self.max_depth_fraction,
            latency_steps=1,budget_buffer_bps=self.budget_buffer_bps,
            start_time_ny=self.start_time_ny,end_time_ny=self.end_time_ny,selected_dates=self.selected_dates,
            max_episodes_per_day=self.max_programs_per_day,min_train_rows=model_config.min_train_origins,
            min_validation_rows=model_config.min_validation_origins,minimum_holdout_rows=model_config.min_test_origins)


@dataclass(frozen=True)
class AcquisitionModelConfig:
    ridge_penalties:tuple=(.0001,.01,.1,1.,10.)
    power_grid:tuple=(1.1,1.25,1.5,1.75,2.,2.5,3.)
    boosting_candidates:tuple=((80,7,1.),(120,15,5.))
    min_train_origins:int=30
    min_validation_origins:int=10
    min_test_origins:int=10
    min_samples_leaf:int=20
    seed:int=20261111
    threads:int=2

    def validate(self):
        for key,low,high in [('min_train_origins',2,10000),('min_validation_origins',1,10000),
            ('min_test_origins',1,10000),('min_samples_leaf',2,1000),('seed',0,2**32-1),('threads',1,8)]:
            if type(getattr(self,key)) is not int or not low<=getattr(self,key)<=high:
                raise DataError('Invalid future-cost model setting: '+key)
        for key,lower,upper in [('ridge_penalties',1e-8,1e5),('power_grid',1.,4.)]:
            values=getattr(self,key)
            if type(values) is not tuple or not 1<=len(values)<=20:
                raise DataError('Use bounded immutable forecast parameter grids')
            numbers=[_number(v,key,True) for v in values]
            if len(set(numbers))!=len(numbers) or min(numbers)<lower or max(numbers)>upper:
                raise DataError('Invalid future-cost candidate grid')
        if type(self.boosting_candidates) is not tuple or not 1<=len(self.boosting_candidates)<=4:
            raise DataError('Use one through four future-cost tree candidates')
        for item in self.boosting_candidates:
            if (type(item) is not tuple or len(item)!=3 or type(item[0]) is not int or not 1<=item[0]<=300
                or type(item[1]) is not int or not 2<=item[1]<=63 or _number(item[2],'tree regularization')>100):
                raise DataError('Invalid future-cost tree candidate')
        if len(self.boosting_candidates)*(len(self.power_grid)+1)>80:
            raise DataError('Too many future-cost candidate fits')
        return self


def _numeric(frame,columns):
    if not isinstance(frame,pd.DataFrame) or not set(columns).issubset(frame):
        raise DataError('Current causal acquisition features are unavailable')
    try:result=frame[list(columns)].apply(pd.to_numeric,errors='raise').to_numpy(float)
    except (ValueError,TypeError):raise DataError('Acquisition features must be numeric') from None
    if not np.isfinite(result).all():raise DataError('Acquisition features must be finite; no imputation')
    return result


def build_acquisition_dataset(frames,config=None,model_config=None):
    config=(config or AcquisitionConfig()).validate();mc=(model_config or AcquisitionModelConfig()).validate()
    frame,features,examples,episodes,counts=_prepare(frames,config.strategy_config(mc))
    static=build_cost_dataset(frames,selected_dates=config.selected_dates,
        start_time_ny=config.start_time_ny,end_time_ny=config.end_time_ny)
    geometry=static['states'].set_index('grid_id',drop=False)
    if features.empty:raise DataError('No causal history-qualified acquisition features')
    features=features.copy();extra=[c for c in FEATURE_NAMES if c not in features]
    if not features.grid_id.isin(geometry.index).all():
        raise DataError('Causal acquisition features lack strictly qualified source geometry')
    for name in extra:features[name]=features.grid_id.map(geometry[name])
    _numeric(features,INPUT_FEATURES)
    lookup={(str(row['session_id']),int(row['_ns'])):row for row in frame.to_dict('records')}
    # Never create a continuous prefix by dropping a failed source/geometry row.
    # The old chronological preparation retains the full grid; this additional
    # source gate applies to EVERY observation used by the current history.
    identity=['session_id','episode_id','day']+[c for c in ('epoch','clock_epoch','clock_generation','generation','request_generation') if c in frame]
    for feature in features.to_dict('records'):
        end=int(feature['decision_ns'])
        history=[lookup.get((str(feature['session_id']),end-h*NS)) for h in range(config.history_seconds+1)]
        if (any(row is None or row['grid_id'] not in geometry.index for row in history)
                or len({tuple(str(row[c]) for c in identity) for row in history})!=1):
            raise DataError('Acquisition history crosses a strict geometry, source, epoch or generation barrier')
    feature_lookup={str(row['grid_id']):row for row in features.to_dict('records')}
    u=np.linspace(0.,1.,21);kept=[];label_rows=[];inputs=[];L=[];E=[];excluded=Counter()
    for origin in examples.to_dict('records'):
        feature=feature_lookup[origin['grid_id']];future_rows=[];curves=[];levels=[]
        for h in range(1,config.forecast_seconds+1):
            future=lookup.get((str(origin['session_id']),int(origin['decision_ns'])+h*NS))
            if (future is None or not future['_valid'] or not future['_selected']
                    or future['grid_id'] not in geometry.index
                    or any(str(future[c])!=str(lookup[(str(origin['session_id']),int(origin['decision_ns']))][c]) for c in identity)):
                raise DataError('A future acquisition label crosses a strict source barrier')
            asks=parse_ask_ladder(future['ask_ladder_json'])
            if len(asks)!=10:raise DataError('Future acquisition curves require ten selected ASK prices')
            if sum((q for _,q in asks),Decimal(0))<Decimal(str(config.quantity)):
                excluded['origin_future_full_quantity_capacity']+=1;break
            price=np.array([float(p) for p,_ in asks]);size=np.array([float(q) for _,q in asks])
            taken=np.clip(config.quantity*u[None,:]-(np.cumsum(size)-size)[:,None],0.,size[:,None])
            excess=(price-price[0])@taken/(float(feature['midpoint'])*config.quantity)*10000
            curves.append(excess);levels.append(10000*(price[0]/float(feature['midpoint'])-1))
            future_rows.append((h,future,float(price[0])))
        if len(future_rows)!=config.forecast_seconds:continue
        kept.append(origin)
        for (h,future,best),l,e in zip(future_rows,levels,curves):
            label_rows.append(dict(origin_grid_id=origin['grid_id'],session_id=origin['session_id'],day=origin['day'],
                origin_us=origin['decision_us'],origin_ns=origin['decision_ns'],label_us=future['decision_us'],
                label_ns=future['decision_ns'],horizon_seconds=h,current_midpoint=float(feature['midpoint']),
                future_best_ask=best,true_L_bps=l))
            inputs.append({**{name:feature[name] for name in INPUT_FEATURES},'horizon_seconds':h})
            L.append(l);E.append(e)
    origins=pd.DataFrame(kept)
    if origins.empty:raise DataError('No complete strict future acquisition surfaces')
    splits,reason=_partitions(origins,config.strategy_config(mc))
    if reason:raise DataError('Future acquisition forecast gate: '+reason)
    partition_by_day={day:part for part,days in splits.items() for day in days}
    origins['partition']=origins.day.map(partition_by_day)
    labels=pd.DataFrame(label_rows);labels['partition']=labels.day.map(partition_by_day)
    features['partition']=features.day.map(partition_by_day).fillna('not_in_forecast_partitions')
    E=np.asarray(E,float);L=np.asarray(L,float)
    _physical(E,u,np.zeros(len(E)))
    if not np.isfinite(L).all() or np.any(L<=-10000):raise DataError('Future best ASK labels imply a nonpositive price')
    programs,program_counts=_program_windows(frame,features,config.strategy_config(mc))
    accepted=[]
    for pid,rows in programs:
        part=partition_by_day.get(rows[0]['day'])
        if part is None:excluded['program_no_forecast_partition']+=1;continue
        if not all(row['grid_id'] in feature_lookup and row['grid_id'] in geometry.index for row in rows):
            excluded['program_missing_causal_feature_or_current_quantity_capacity']+=1;continue
        accepted.append((pid,part,rows))
    counts.update(program_counts);counts.update(excluded)
    counts.update(complete_future_surface_origins=len(origins),future_horizon_rows=len(labels),
        common_eligible_programs=len(accepted),original_60_second_protocol_changed=False)
    return dict(config=config,frame=frame,features=features,origins=origins,label_rows=labels,
        forecast_inputs=pd.DataFrame(inputs),L=L,E=E,u=u,program_rows=accepted,
        splits=splits,eligibility=counts,source_audit=static['audit'])


def _raw_design(features,horizons,forecast_seconds):
    current=_numeric(features,INPUT_FEATURES)
    return np.column_stack([np.repeat(current,len(horizons),axis=0),
                            np.tile(np.asarray(horizons,float)/forecast_seconds,len(features))])


def _excess(model,z,u):
    if model['kind']=='power':
        amplitude=np.maximum(0.,np.expm1(model['estimator'].predict(z)))
        result=amplitude[:,None]*u[None,:]**model['exponent']
    elif model['kind']=='flex':
        middle=(u[:-1]+u[1:])/2
        x=np.column_stack([np.tile(middle,len(z)),np.repeat(z,len(middle),axis=0)])
        marginal=np.maximum(0.,np.expm1(model['estimator'].predict(x))).reshape(len(z),len(middle))
        if (np.diff(marginal,axis=1)<-1e-8*(1+np.max(marginal,axis=1))[:,None]).any():
            raise DataError('Future excess marginal predictions lost native monotonicity')
        result=np.column_stack([np.zeros(len(z)),np.cumsum(marginal*np.diff(u)[None,:],axis=1)])
    else:raise DataError('Unknown future excess-cost model')
    return _physical(result,u,np.zeros(len(z)))


def predict_future_surfaces(fitted,features,horizons=None):
    horizons=list(range(1,fitted['forecast_seconds']+1)) if horizons is None else list(horizons)
    if (not horizons or len(set(horizons))!=len(horizons)
            or any(type(h) is not int or not 1<=h<=fitted['forecast_seconds'] for h in horizons)):
        raise DataError('Choose distinct known future acquisition horizons')
    raw=_raw_design(features,horizons,fitted['forecast_seconds'])
    z=(raw-fitted['scaler_mean'])/fitted['scaler_span']
    if len(z)*len(fitted['u'])>1_000_000:raise DataError('Future surface prediction exceeds its bound')
    with threadpool_limits(limits=fitted['model_config'].threads):
        L=fitted['L_model'].predict(z)
        if not np.isfinite(L).all() or np.any(L<=-10000):
            raise DataError('Forecast future best ASK must remain positive')
        power=_excess(fitted['E_models']['power'],z,fitted['u'])
        flex=_excess(fitted['E_models']['flex'],z,fitted['u'])
    shape=(len(features),len(horizons))
    return dict(L=L.reshape(shape),powerE=power.reshape(*shape,len(fitted['u'])),
                flexE=flex.reshape(*shape,len(fitted['u'])),u=fitted['u'].copy())


def _forecast_score(labels,trueL,trueE,predL,predE,u):
    error=predL[:,None]+predE[:,1:]/u[None,1:]-(trueL[:,None]+trueE[:,1:]/u[None,1:])
    row=pd.DataFrame(dict(day=labels.day.astype(str).to_numpy(),origin=labels.origin_grid_id.astype(str).to_numpy(),
        mse=np.mean(error*error,axis=1),mae=np.mean(np.abs(error),axis=1),bias=np.mean(error,axis=1)))
    # Complete common h surfaces give equal horizon mass within each origin.
    daily=row.groupby(['day','origin'])[['mse','mae','bias']].mean().groupby('day').mean()
    mean=daily.mean()
    return dict(mse=float(mean.mse),mae=float(mean.mae),bias=float(mean.bias))


def fit_future_cost_models(data,config=None,model_config=None,progress=None):
    config=(config or AcquisitionConfig()).validate();mc=(model_config or AcquisitionModelConfig()).validate()
    if ('config' not in data or data['config'].quantity!=config.quantity
            or data['config'].forecast_seconds!=config.forecast_seconds):
        raise DataError('Future cost labels cannot be refitted under a different quantity or horizon')
    labels=data['label_rows'];inputs=data['forecast_inputs'];u=data['u']
    train=np.flatnonzero(labels.partition.eq('train'));validation=np.flatnonzero(labels.partition.eq('validation'))
    if not len(train) or not len(validation):raise DataError('Future cost training/validation are unavailable')
    columns=INPUT_FEATURES+['horizon_seconds']
    raw=_numeric(inputs,columns);raw[:,-1]/=config.forecast_seconds
    mean=raw[train].mean(axis=0);span=raw[train].std(axis=0);span=np.where(span>1e-12,span,1.)
    z=(raw-mean)/span
    weights=_day_weights(labels.iloc[train].day)
    candidates=[];ridge_candidates=[]
    with threadpool_limits(limits=mc.threads):
        for alpha in mc.ridge_penalties:
            model=Ridge(alpha=float(alpha),fit_intercept=True).fit(z[train],data['L'][train],sample_weight=weights)
            prediction=model.predict(z[validation]);error=prediction-data['L'][validation]
            if not np.isfinite(prediction).all() or np.any(prediction<=-10000):
                raise DataError('Best-ASK candidate implies invalid validation prices')
            table=pd.DataFrame(dict(day=labels.iloc[validation].day.to_numpy(),origin=labels.iloc[validation].origin_grid_id.to_numpy(),error2=error**2))
            mse=float(table.groupby(['day','origin']).error2.mean().groupby('day').mean().mean())
            if not math.isfinite(mse):raise DataError('Best-ASK validation loss is not finite')
            row=dict(family='L_ridge',candidate='alpha='+str(alpha),validation_mse_bps2=mse,selected=False)
            candidates.append(row);ridge_candidates.append((mse,float(alpha),model,row))
        _,alpha,L_model,selected=min(ridge_candidates,key=lambda item:(item[0],item[1]));selected['selected']=True
        L_validation=L_model.predict(z[validation])
        if not np.isfinite(L_validation).all() or np.any(L_validation<=-10000):raise DataError('Selected best-ASK forecast implies invalid validation prices')
        E_models={};selected_settings={}
        for family in ('power','flex'):
            best=None;serial=0
            powers=mc.power_grid if family=='power' else (None,)
            for exponent in powers:
                if family=='power':
                    basis=u**float(exponent)
                    amplitude=np.maximum(0.,data['E'][train]@basis/np.dot(basis,basis))
                    response=np.log1p(amplitude);fit_z=z[train];fit_weights=weights
                else:
                    middle=(u[:-1]+u[1:])/2
                    fit_z=np.column_stack([np.tile(middle,len(train)),np.repeat(z[train],len(middle),axis=0)])
                    marginal=np.diff(data['E'][train],axis=1)/np.diff(u)[None,:]
                    if np.any(marginal<-1e-8):raise DataError('Future excess training labels are not monotone')
                    response=np.log1p(np.maximum(0.,marginal)).ravel();fit_weights=np.repeat(weights/len(middle),len(middle))
                for setting in mc.boosting_candidates:
                    serial+=1
                    if progress:progress(dict(phase='fit_future_cost_candidate',family=family,exponent=exponent,boosting=list(setting)))
                    estimator=HistGradientBoostingRegressor(max_iter=setting[0],max_leaf_nodes=setting[1],
                        l2_regularization=float(setting[2]),min_samples_leaf=mc.min_samples_leaf,
                        early_stopping=False,random_state=mc.seed,
                        monotonic_cst=None if family=='power' else [1]+[0]*z.shape[1])
                    estimator.fit(fit_z,response,sample_weight=fit_weights)
                    model=dict(kind=family,estimator=estimator,exponent=float(exponent) if exponent is not None else None)
                    prediction=_excess(model,z[validation],u)
                    metric=_forecast_score(labels.iloc[validation],data['L'][validation],data['E'][validation],L_validation,prediction,u)
                    if not all(math.isfinite(value) for value in metric.values()):
                        raise DataError('Future excess validation loss must be finite')
                    row=dict(family=family,candidate=('p='+str(exponent)+';' if exponent is not None else '')+'boost='+str(setting),
                        validation_mse_bps2=metric['mse'],selected=False)
                    candidates.append(row)
                    if best is None or (metric['mse'],serial)<best[:2]:best=(metric['mse'],serial,model,row,setting)
            _,_,model,row,setting=best;row['selected']=True;E_models[family]=model
            selected_settings[family]=dict(exponent=model['exponent'],boosting=list(setting),validation_mse_bps2=row['validation_mse_bps2'])
    availability=max(labels.loc[labels.partition.isin(['train','validation']),'label_us'].map(int))
    fitted=dict(quantity=float(config.quantity),forecast_seconds=config.forecast_seconds,u=u.copy(),
        feature_names=INPUT_FEATURES.copy(),scaler_mean=mean,scaler_span=span,L_model=L_model,E_models=E_models,
        config=config,model_config=mc,candidate_scores=pd.DataFrame(candidates),
        metadata=dict(version=VERSION,source='NEW future cost forecasts, not Notebook10 models',
            quantity=float(config.quantity),feature_names=INPUT_FEATURES+['known_horizon_seconds/forecast_seconds'],
            scaler_fitted_on='TRAIN origin-horizon rows only, shared by L and both E families',
            scaler_mean=mean.tolist(),scaler_span=span.tolist(),feature_clipping=False,
            training_feature_min=raw[train].min(axis=0).tolist(),training_feature_max=raw[train].max(axis=0).tolist(),
            availability_label_us=str(availability),ridge_alpha=alpha,selected_settings=selected_settings,
            splits=data['splits'],labels_weight='equal date, equal origin inside date, equal horizon inside origin',
            expanded_marginal_weight='each origin-horizon weight divided equally across the twenty intervals',
            selection='L ridge on validation best-ASK MSE; E candidates on validation full average-cost MSE including the SAME frozen L forecast',
            E_normalization='1e4 sum(future_ASK-future_best_ASK)*taken(Q*u)/(current_midpoint*Q)',
            L_normalization='1e4*(future_best_ASK/current_midpoint-1); may be negative',
            E_shape='zero anchored, nonnegative, monotone, convex; no current halfspread floor',
            early_stopping=False,test_labels_used_for_fitting_or_selection=False,
            future_book_response='Observed unaffected books; own market impact and gross replenishment are not identified',
            versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)))
    return fitted


def optimize_purchase_plan(L,E,u,remaining,quantity,current_cap,quantum=5.,risk_bps=0.,
                           fee_per_child=0.,current_midpoint=1.):
    """Finite-grid causal controller; returns the FIRST next-observation child.

    Current capacity is deliberately held fixed in all anticipated slots. The
    cumulative inventory base is Q-r, so no child receives a freshly reset book.
    Objective units are bps times reported quantity, relative to CURRENT mid.
    Equal objectives use the same earliest/largest-child tie break for all arms.
    """
    Q=_decimal(quantity,'planner quantity',True);R=_decimal(remaining,'planner remaining')
    cap=_decimal(current_cap,'planner cap');dq=_decimal(quantum,'planner quantum',True)
    risk=_number(risk_bps,'planner risk');fee=_number(fee_per_child,'planner fee')
    mid=_number(current_midpoint,'planner midpoint',True)
    L=np.asarray(L,float);E=np.asarray(E,float);u=np.asarray(u,float)
    if (L.ndim!=1 or not 1<=len(L)<=60 or E.shape!=(len(L),len(u))
            or not np.isfinite(L).all() or np.any(L<=-10000) or R>Q
            or dq>Q or Q/dq>200 or len(u)<3 or u[0]!=0 or u[-1]!=1 or np.any(np.diff(u)<=0)):
        raise DataError('Invalid finite-grid purchasing problem')
    _physical(E,u,np.zeros(len(L)))
    if R==0:return dict(feasible=True,quantity=0.,quantity_exact='0',plan=[0.]*len(L),plan_exact=['0']*len(L),objective=0.,reason='target_already_acquired')
    # States remain exact initial residual minus integer quanta, plus zero.
    residuals=[R-k*dq for k in range(int(R//dq)+1) if R-k*dq>0]+[Decimal(0)]
    states=sorted(set(residuals));initial=R
    values={Decimal(0):0.};paths={Decimal(0):[]}
    for h in range(len(L)-1,-1,-1):
        next_values={};next_paths={}
        for r in states:
            options=[Decimal(0)]+[k*dq for k in range(1,int(min(cap,r)//dq)+1)]
            if r<=cap and r>0:options.append(r)
            best=None
            for q in sorted(set(options),reverse=True):
                after=r-q
                if after not in values:continue
                cumulative=Q-r
                increment=float(Q)*(np.interp(float((cumulative+q)/Q),u,E[h])-np.interp(float(cumulative/Q),u,E[h]))
                stage=float(q)*L[h]+increment+risk*float(Q)*float(after/Q)**2+(fee*10000/mid if q>0 else 0.)
                cost=float(stage+values[after])
                tolerance=1e-9*(1+abs(cost)+(abs(best[0]) if best is not None else 0))
                if best is None or cost<best[0]-tolerance:
                    best=(cost,q,after)
            if best is not None:
                next_values[r]=best[0];next_paths[r]=[best[1]]+paths[best[2]]
        values,paths=next_values,next_paths
    if initial not in values:
        return dict(feasible=False,quantity=float(min(cap,R)),quantity_exact=str(min(cap,R)),plan=[],plan_exact=[],objective=np.nan,
                    reason='finite_grid_infeasible_common_fastest_recovery')
    return dict(feasible=True,quantity=float(paths[initial][0]),quantity_exact=str(paths[initial][0]),
                plan=[float(q) for q in paths[initial]],plan_exact=[str(q) for q in paths[initial]],
                objective=float(values[initial]),reason='causal_finite_grid_optimum')


def _decimal(value,name,positive=False):
    if isinstance(value,Decimal):result=value
    else:result=Decimal(str(_number(value,name,positive)))
    if not result.is_finite() or result<0 or positive and result==0:
        raise DataError('Invalid exact acquisition quantity: '+name)
    return result


def _consume_exact(ledger,quantity,cash_available,fee,adverse_bps):
    """Use the existing ledger's state while retaining exact Decimal cap/target."""
    desired=_decimal(quantity,'exact child',True);fee=_decimal(fee,'exact fee')
    multiplier=Decimal(1)+_decimal(adverse_bps,'exact adverse')/Decimal(10000)
    cash=max(Decimal(0),_decimal(cash_available,'available cash')-fee)
    remain=desired;notional=Decimal(0);filled=Decimal(0);used=[]
    for price,size in ledger.visible():
        effective=price*multiplier
        with localcontext() as context:
            context.rounding=ROUND_FLOOR
            affordable=max(Decimal(0),(cash-notional)/effective)
        take=min(remain,size,affordable)
        if take<=0:break
        ledger.available[price]-=take;filled+=take;remain-=take;notional+=take*effective
        used.append([str(price),str(take)])
        if remain==0:break
    charged=fee if filled>0 else Decimal(0)
    return dict(quantity=filled,notional=notional,fee=charged,total_cash=notional+charged,levels=used)


def _program_identity(rows,config):
    if len(rows)!=config.deadline_seconds+1:
        raise DataError('Purchasing programs require the complete declared deadline window')
    fields=['session_id','episode_id','day']+[c for c in ('epoch','clock_epoch','clock_generation','generation','request_generation') if c in rows[0]]
    if len({tuple(str(r.get(c)) for c in fields) for r in rows})!=1:
        raise DataError('Purchasing window crosses a date, session, epoch or generation')
    times=[int(r['decision_ns']) for r in rows]
    wall=[int(r['decision_us']) for r in rows]
    # The qualified replay grid is MONOTONIC nanoseconds. Wall timestamps are
    # mapped from the latest callback and floored to microseconds, so even a
    # qualified exact one-second grid can have 999999/1000001 us wall deltas.
    # Retain the actual wall evidence, reject reversal, and keep the original
    # source clock/raw plus episode/epoch/generation barriers above/below.
    if any(b-a!=NS for a,b in zip(times,times[1:])) or any(b<=a for a,b in zip(wall,wall[1:])):
        raise DataError('Purchasing window must retain its exact one-second clock grid')
    for r in rows:
        if (str(r.get('_valid',r.get('valid',False))).lower() not in ('true','1') or str(r.get('_selected',True)).lower() not in ('true','1')
                or str(r.get('quality'))!='two_sided_unverified'
                or any(str(r.get(k)).lower() not in ('true','1') for k in ('timing_eligible','clock_qualified','raw_watermarks_match'))
                or any(str(r.get(k))!=v for k,v in {'source':'ibkr_tws','symbol':'SPY','venue':'BATS','contract_id':'756733'}.items())
                or len(parse_ask_ladder(r['ask_ladder_json']))!=10):
            raise DataError('Purchasing window lacks strictly qualified direct SPY/BATS L10 data')


def verify_model_availability(fitted,feature_start_us,partition):
    """TRAIN/VAL policy replay is diagnostic; only later prefixes are evaluable."""
    cutoff=int(fitted['metadata']['availability_label_us'])
    if partition=='development_holdout':
        if cutoff>=int(feature_start_us):
            raise DataError('Future-cost models were not available before this evaluation prefix')
        return 'post_selection_available'
    if partition=='train':return 'in_sample_diagnostic'
    if partition=='validation':return 'model_selection_diagnostic'
    raise DataError('Unknown whole-date acquisition partition')


def simulate_acquisition_program(rows,policy,config,feature_lookup,forecast_lookup=None,
        program_id='1',partition='development_holdout',risk_bps=0.,fee_per_child=0.):
    """Delayed-ASK counterfactual with one child and a persistent price ledger.

    ``forecast_lookup`` is keyed ONLY by the released current grid identity.
    It contains fitted predictions, never a realized future ladder/label.
    """
    config.validate();_program_identity(rows,config)
    if policy not in POLICIES:raise DataError('Unknown acquisition policy')
    risk=_number(risk_bps,'program risk');fee=_number(fee_per_child,'program fee')
    Q=Decimal(str(config.quantity));remaining=Q
    m0=Decimal(str(_number(rows[0]['midpoint'],'arrival midpoint',True)))
    mT=Decimal(str(_number(rows[-1]['midpoint'],'terminal midpoint',True)))
    budget=Q*m0*(Decimal(1)+Decimal(str(config.budget_buffer_bps))/Decimal(10000))
    spent=Decimal(0);principal=Decimal(0);fees=Decimal(0);pending=None
    ledger=VisibleLiquidityLedger();fills=[];decisions=[];reasons=Counter()
    components={key:Decimal(0) for key in ('timing','spread','walking','adverse','fees')}
    common=dict(program_id=str(program_id),partition=partition,policy=policy,
                risk_bps=risk,fee_per_child=fee,day=rows[0]['day'])
    N=config.deadline_seconds
    for i,row in enumerate(rows):
        ledger.update(row['ask_ladder_json'])
        if pending is not None:
            if i!=pending['fill_index']:raise DataError('More than one delayed child or invalid latency')
            cap=min(remaining,Decimal(str(config.max_child_quantity)),
                ledger.observed_depth()*Decimal(str(config.max_depth_fraction)),ledger.available_depth(),pending['quantity'])
            fill=_consume_exact(ledger,cap,budget-spent,fee,config.adverse_bps) if cap>0 else dict(
                quantity=Decimal(0),notional=Decimal(0),fee=Decimal(0),total_cash=Decimal(0),levels=[])
            filled=fill['quantity'];base=sum((Decimal(p)*Decimal(q) for p,q in fill['levels']),Decimal(0))
            mid=Decimal(str(_number(row['midpoint'],'fill midpoint',True)))
            best=parse_ask_ladder(row['ask_ladder_json'])[0][0]
            piece=dict(timing=filled*(mid-m0),spread=filled*(best-mid),walking=base-filled*best,
                       adverse=fill['notional']-base,fees=fill['fee'])
            for name,value in piece.items():components[name]+=value
            remaining-=filled;spent+=fill['total_cash'];principal+=fill['notional'];fees+=fill['fee']
            if filled<pending['quantity']:reasons['partial_or_unfilled_child_cancelled']+=1
            fills.append(dict(common,session_id=row['session_id'],episode_id=row['episode_id'],
                decision_grid_id=pending['grid_id'],fill_grid_id=row['grid_id'],
                decision_us=pending['decision_us'],fill_us=row['decision_us'],
                decision_ns=pending['decision_ns'],fill_ns=row['decision_ns'],
                requested_quantity=float(pending['quantity']),filled_quantity=float(filled),
                unfilled_child_quantity=float(pending['quantity']-filled),remaining_quantity=float(remaining),
                proxy_price=float(fill['notional']/filled) if filled>0 else np.nan,
                base_proxy_price=float(base/filled) if filled>0 else np.nan,
                research_notional=float(fill['notional']),research_fee=float(fill['fee']),
                cumulative_research_cash=float(spent),levels_used_json=json.dumps(fill['levels']),
                **{name+'_notional':float(value) for name,value in piece.items()},
                execution_basis='later_displayed_ASK_persistent_NET_visible_ledger_not_verified_fills'))
            pending=None
        if remaining==0 or i==N:continue
        slots=N-i
        cap=min(remaining,Decimal(str(config.max_child_quantity)),
            ledger.observed_depth()*Decimal(str(config.max_depth_fraction)),ledger.available_depth())
        current_mid=float(row['midpoint']);objective=np.nan;feasible=True
        if policy=='fastest_feasible':desired=cap;reason='fastest_feasible_same_caps'
        elif policy=='twap':desired=min(cap,remaining/Decimal(slots));reason='equal_remaining_pace'
        else:
            feature=feature_lookup.get(row['grid_id'])
            prediction=None if forecast_lookup is None else forecast_lookup.get(row['grid_id'])
            if feature is None or prediction is None:
                raise DataError('An adaptive controller lacks qualified CURRENT features or frozen forecasts')
            L=np.asarray(prediction['L'],float)[:slots]
            E=np.zeros((slots,len(prediction['u']))) if policy=='future_L_only' else np.asarray(
                prediction['powerE'] if policy=='future_power' else prediction['flexE'],float)[:slots]
            if 'quantity' not in prediction or float(prediction['quantity'])!=float(config.quantity):
                raise DataError('Future cost surfaces cannot be reused for a different target quantity')
            solution=optimize_purchase_plan(L,E,prediction['u'],remaining,Q,cap,
                config.quantity_quantum,risk,fee,current_mid)
            desired=Decimal(solution['quantity_exact']);objective=solution['objective'];feasible=solution['feasible'];reason=solution['reason']
            if not feasible:reasons['planning_infeasible_common_fastest_recovery']+=1
        desired=min(max(Decimal(0),desired),cap);reasons[reason]+=1
        benchmark_shift=10000*float(remaining/Q)*(current_mid/float(m0)-1)
        decisions.append(dict(common,decision_grid_id=row['grid_id'],decision_us=row['decision_us'],decision_ns=row['decision_ns'],
            executed_quantity=float(Q-remaining),remaining_quantity=float(remaining),current_cap=float(cap),
            requested_quantity=float(desired),requested_quantity_exact=str(desired),optimizer_feasible=feasible,decision_reason=reason,
            planned_objective_bps_qty_current=objective,
            planned_objective_bps_reference_arrival=objective*current_mid/float(m0)/float(Q)+benchmark_shift,
            planned_remaining_cost_benchmark_shift_bps=benchmark_shift,
            planned_objective_scope='remaining acquisition shortfall plus proxy inventory penalty, relative to original arrival',
            released_feature_start_us=feature_lookup.get(row['grid_id'],{}).get('feature_start_us'),
            future_ladders_used_as_decision_inputs=False))
        if desired>0:
            pending=dict(quantity=desired,fill_index=i+1,grid_id=row['grid_id'],
                         decision_us=row['decision_us'],decision_ns=row['decision_ns'])
    if pending is not None or spent>budget or remaining<0:
        raise DataError('Acquisition ledger violated deadline, budget or target')
    executed=Q-remaining;shortfall=principal+fees-executed*m0;opportunity=remaining*(mT-m0)
    if abs(sum(components.values(),Decimal(0))-shortfall)>Decimal('1e-8'):
        raise DataError('Acquisition cost decomposition does not reconcile')
    factor=Decimal(10000)/(m0*Q);completed=remaining==0
    result=dict(common,session_id=rows[0]['session_id'],episode_id=rows[0]['episode_id'],
        start_us=rows[0]['decision_us'],deadline_us=rows[-1]['decision_us'],target_quantity=float(Q),
        executed_quantity=float(executed),remaining_quantity=float(remaining),completed=bool(completed),
        target_quantity_exact=str(Q),executed_quantity_exact=str(executed),remaining_quantity_exact=str(remaining),
        completion_rate=float(executed/Q),arrival_midpoint=float(m0),terminal_midpoint=float(mT),
        research_cash_budget=float(budget),research_cash_spent=float(spent),research_principal=float(principal),research_fees=float(fees),
        final_cash=float(budget-spent),terminal_marked_wealth=float(budget-spent+executed*mT),
        executed_shortfall_bps=float(shortfall*factor),unfinished_mark_bps=float(opportunity*factor),
        marked_shortfall_bps=float((shortfall+opportunity)*factor),
        **{name+'_bps':float(value*factor) for name,value in components.items()},
        planning_fallbacks=reasons['planning_infeasible_common_fastest_recovery'],
        positive_proxy_children=sum(f['filled_quantity']>0 for f in fills),
        status='completed_proxy_program' if completed else 'unfinished_proxy_program',reasons_json=json.dumps(reasons,sort_keys=True),
        quantity_unit='feed_reported_units_not_certified_shares',cash_unit='research_notional_not_verified_buying_power')
    return result,decisions,fills


def _forecast_tables(data,fitted):
    origin_features=data['features'].set_index('grid_id').loc[data['origins'].grid_id].reset_index()
    forecast=predict_future_surfaces(fitted,origin_features)
    L=forecast['L'].ravel();power=forecast['powerE'].reshape(-1,len(data['u']))
    flex=forecast['flexE'].reshape(-1,len(data['u']));u=data['u'];labels=data['label_rows']
    if len(L)!=len(labels):raise DataError('Forecast output lost original origin-horizon row alignment')
    rows=[];metrics=[];positive=len(u)-1
    prediction=labels.loc[labels.index.repeat(positive)].reset_index(drop=True).copy()
    prediction['size_fraction']=np.tile(u[1:],len(labels))
    prediction['reported_quantity']=prediction.size_fraction*data['config'].quantity
    for name,values in [('true_E',data['E']),('power_E',power),('flex_E',flex)]:
        prediction[name]=values[:,1:].ravel()
    prediction['predicted_L_bps']=np.repeat(L,positive)
    prediction['true_average_cost_bps']=np.repeat(data['L'],positive)+data['E'][:,1:].ravel()/prediction.size_fraction
    prediction['power_average_cost_bps']=prediction.predicted_L_bps+prediction.power_E/prediction.size_fraction
    prediction['flex_average_cost_bps']=prediction.predicted_L_bps+prediction.flex_E/prediction.size_fraction
    prediction['L_only_average_cost_bps']=prediction.predicted_L_bps
    raw=_numeric(data['forecast_inputs'],INPUT_FEATURES+['horizon_seconds']);raw[:,-1]/=data['config'].forecast_seconds
    lower=np.asarray(fitted['metadata']['training_feature_min']);upper=np.asarray(fitted['metadata']['training_feature_max'])
    out=np.any((raw<lower-1e-12)|(raw>upper+1e-12),axis=1)
    prediction['outside_training_feature_range']=np.repeat(out,positive)
    for partition in data['splits']:
        for day in ['all',*sorted(labels.loc[labels.partition.eq(partition),'day'].unique())]:
            mask=labels.partition.eq(partition).to_numpy()
            if day!='all':mask&=labels.day.eq(day).to_numpy()
            idx=np.flatnonzero(mask)
            if not len(idx):continue
            for model,curves in [('L_only',np.zeros_like(data['E'])),('power',power),('flex',flex)]:
                score=_forecast_score(labels.iloc[idx],data['L'][idx],data['E'][idx],L[idx],curves[idx],u)
                metrics.append(dict(partition=partition,model=model,day=day,origins=labels.iloc[idx].origin_grid_id.nunique(),
                    horizon_rows=len(idx),positive_size_points=positive,rmse_average_cost_bps=math.sqrt(score['mse']),
                    mae_average_cost_bps=score['mae'],bias_average_cost_bps=score['bias'],
                    outside_training_range_horizon_rows=int(out[idx].sum())))
            score=_forecast_score(labels.iloc[idx],data['L'][idx],np.zeros_like(data['E'][idx]),L[idx],np.zeros_like(data['E'][idx]),u)
            metrics.append(dict(partition=partition,model='L_component',day=day,origins=labels.iloc[idx].origin_grid_id.nunique(),
                horizon_rows=len(idx),positive_size_points=positive,rmse_average_cost_bps=math.sqrt(score['mse']),
                mae_average_cost_bps=score['mae'],bias_average_cost_bps=score['bias'],outside_training_range_horizon_rows=int(out[idx].sum())))
    return pd.DataFrame(metrics),prediction


def summarize_acquisitions(programs,config):
    """All-case completion, and cost deltas ONLY on all-five-complete programs."""
    if programs.empty:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    required={'program_id','partition','day','policy','risk_bps','fee_per_child','completed','target_quantity','executed_quantity'}
    if not required.issubset(programs) or programs.duplicated(['program_id','partition','policy','risk_bps','fee_per_child']).any():
        raise DataError('Purchasing summaries need unique matched program-policy identities')
    summaries=[];paired=[]
    keys=['partition','risk_bps','fee_per_child']
    for key,group in programs.groupby(keys,sort=True):
        partition,risk,fee=key
        counts=group.groupby('program_id').policy.agg(lambda s:set(s))
        if not counts.map(lambda s:s==set(POLICIES)).all():
            raise DataError('All acquisition policies must retain the same complete opportunity cohort')
        target=group.groupby('program_id').target_quantity.nunique()
        if not target.eq(1).all():raise DataError('Matched acquisition policies have different targets')
        complete=group.groupby('program_id').completed.all()
        ids=sorted(complete[complete].index.astype(str));common=group[group.program_id.astype(str).isin(ids)]
        if len(common) and not np.allclose(common.executed_quantity,common.target_quantity,rtol=1e-10,atol=1e-8):
            raise DataError('Completed purchasing comparisons contain unequal acquired quantities')
        for policy,g in group.groupby('policy',sort=True):
            daily=g.groupby('day')[['executed_shortfall_bps','marked_shortfall_bps']].mean()
            summaries.append(dict(partition=partition,policy=policy,risk_bps=float(risk),fee_per_child=float(fee),
                programs=len(g),completed_programs=int(g.completed.sum()),program_completion_rate=float(g.completed.mean()),
                mean_quantity_completion_rate=float(g.completion_rate.mean()),total_remaining_quantity=float(g.remaining_quantity.sum()),
                mean_executed_shortfall_bps=float(daily.executed_shortfall_bps.mean()),mean_marked_shortfall_bps=float(daily.marked_shortfall_bps.mean()),
                common_completed_programs=len(ids),primary_scenario=bool(risk==config.primary_risk_bps and fee==config.primary_fee),
                cost_summary_scope='all cases descriptive; incomplete executed costs are NOT equivalent-target comparisons'))
        comparisons=[(p,'twap') for p in POLICIES if p!='twap']+[
            ('future_flex','future_power'),('future_power','future_L_only'),('future_flex','future_L_only')]
        for policy,reference in comparisons:
            if len(ids):
                a=common[common.policy.eq(policy)].set_index('program_id')
                b=common[common.policy.eq(reference)].set_index('program_id').loc[a.index]
                differences=pd.DataFrame(dict(day=a.day,delta=a.executed_shortfall_bps-b.executed_shortfall_bps))
                delta=float(differences.groupby('day').delta.mean().mean())
            else:delta=np.nan
            paired.append(dict(partition=partition,risk_bps=float(risk),fee_per_child=float(fee),policy=policy,reference_policy=reference,
                programs_total=len(counts),common_completed_programs=len(ids),common_completed_days=common.day.nunique(),
                mean_delta_shortfall_bps=delta,common_completed_program_ids_json=json.dumps(ids),
                status='matched_all_five_complete' if ids else 'unavailable_no_common_completed_programs',
                interpretation='candidate minus reference; negative cheaper on this identical completed target cohort'))
    summary=pd.DataFrame(summaries);completion=summary.drop(columns=['mean_executed_shortfall_bps','mean_marked_shortfall_bps','cost_summary_scope']).copy()
    return summary,pd.DataFrame(paired),completion


def run_portfolio_acquisition(frames,config=None,model_config=None,progress=None):
    """Fit NEW causal forecasts and replay a fixed-target SPY/cash proxy pilot.

    The complete-window cohort is retrospective coverage selection, not a live
    eligibility signal. No broker session or account is used by this function.
    """
    cfg=(config or AcquisitionConfig()).validate();mc=(model_config or AcquisitionModelConfig()).validate()
    if progress:progress(dict(phase='audit_full_source_grid_and_build_future_labels'))
    data=build_acquisition_dataset(frames,cfg,mc);data['config']=cfg
    fitted=fit_future_cost_models(data,cfg,mc,progress)
    metrics,predictions=_forecast_tables(data,fitted)
    feature_lookup={row['grid_id']:row for row in data['features'].to_dict('records')}
    all_predictions=predict_future_surfaces(fitted,data['features'])
    forecast_lookup={row.grid_id:dict(L=all_predictions['L'][i],powerE=all_predictions['powerE'][i],
        flexE=all_predictions['flexE'][i],u=all_predictions['u'],quantity=fitted['quantity']) for i,row in enumerate(data['features'].itertuples(index=False))}
    cases=len(data['program_rows'])*len(cfg.risk_bps)*len(cfg.fee_scenarios)*len(POLICIES)
    if cases>MAX_PROGRAM_CASES:raise DataError('Acquisition policy replay exceeds its declared bound')
    cohort=[];programs=[];decisions=[];fills=[]
    for pid,partition,rows in data['program_rows']:
        first=feature_lookup[rows[0]['grid_id']]
        availability=verify_model_availability(fitted,first['feature_start_us'],partition)
        cohort.append(dict(program_id=pid,partition=partition,day=rows[0]['day'],session_id=rows[0]['session_id'],
            episode_id=rows[0]['episode_id'],feature_start_us=first['feature_start_us'],start_us=rows[0]['decision_us'],
            deadline_us=rows[-1]['decision_us'],target_quantity=cfg.quantity,model_availability_status=availability))
        if progress:progress(dict(phase='replay_fixed_target_program',program_id=pid,partition=partition,policy_cases=cases))
        for risk,fee,policy in itertools.product(cfg.risk_bps,cfg.fee_scenarios,POLICIES):
            outcome,decision,fill=simulate_acquisition_program(rows,policy,cfg,feature_lookup,forecast_lookup,pid,partition,risk,fee)
            outcome['model_availability_status']=availability
            programs.append(outcome);decisions.extend(decision);fills.extend(fill)
    programs=pd.DataFrame(programs);summary,paired,completion=summarize_acquisitions(programs,cfg)
    parameters=dict(version=VERSION,config=asdict(cfg),model_config=asdict(mc),policies=list(POLICIES),
        input_features=INPUT_FEATURES,model_metadata=fitted['metadata'],
        protocol='Separate prespecified ten-second acquisition pilot; old sixty-second eligibility is unchanged',
        timing_basis='exact one-second monotonic replay grid; preserved qualified wall mapping may jitter at microsecond precision and must remain increasing',
        objective='q*L_h+Q*(E_h((Q-r+q)/Q)-E_h((Q-r)/Q))+risk*Q*((r-q)/Q)^2+1(q>0)*fee*10000/current_mid',
        optimizer='finite-grid rolling dynamic program; execute first child one observed second later, then replan',
        anticipated_capacity='CURRENT observed/available depth and child caps held fixed; no future depth or ladder inputs',
        cumulative_inventory='actual executed quantity is retained as each replanned E base, never a fresh child book',
        quantity_lattice='prespecified quantum plus exact fractional remaining endpoint; actual quantities are never rounded',
        tie_break='earliest largest child among equal objectives within relative tolerance 1e-9',
        planning_budget='hard principal-plus-fee cap at later quote execution; planner current-cap approximation does not guarantee future affordability',
        risk_interpretation='prespecified residual-inventory urgency penalty in bps times feed units, not estimated portfolio risk',
        fees='prespecified research-notional fee per positive child; not verified IBKR commission',
        paired_costs='candidate-reference executed IS on exactly the ALL FIVE completed same-target program IDs; equal program weight inside day, equal day weight',
        incomplete='all incomplete outcomes retained; terminal opportunity mark is not an execution or a completed purchase',
        deployment='TRAIN in-sample; VAL model-selection diagnostics; development_holdout only after maxTRAIN/VAL label timestamp precedes prefix',
        counterfactual='price-keyed persistent NET-visible-change ledger; unaffected observed future books do not identify own impact/gross refill/actual fills',
        inference='overlapping forecast origins are not independent dates; a few windows on one held-out date support only a feasibility pilot',
        initial_and_final_cash='common arrival Q*mid*(1+buffer); final cash=budget-principal-fees; SPY terminal holdings marked at observed terminal midpoint',
        no_model_or_sensitivity_selection_on_holdout=True,no_orders=True)
    return dict(status='completed_offline_acquisition_proxy_pilot',dataset=data,fitted=fitted,splits=data['splits'],
        forecast_candidate_scores=fitted['candidate_scores'],forecast_metrics=metrics,forecast_predictions=predictions,
        program_cohort=pd.DataFrame(cohort),decisions=pd.DataFrame(decisions),fills=pd.DataFrame(fills),programs=programs,
        policy_summary=summary,matched_completed_pairs=paired,completion_summary=completion,
        eligibility=data['eligibility'],parameters=parameters)
