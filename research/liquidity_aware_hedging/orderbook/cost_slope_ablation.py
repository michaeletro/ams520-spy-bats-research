"""Matched static-cost feature ablations, without changing frozen Notebook09.

Current-book cost approximation is not future prediction, execution savings or
causal impact. No-slope arms have their own feature pipeline: they never append
the slope-derived regime indicators used by the earlier all-feature models.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn
import threadpoolctl
from threadpoolctl import threadpool_limits

from .python_data import DataError
from .cost_curve_data import (FEATURE_NAMES, build_cost_dataset, split_dates,
    calibrate_slope_regimes, apply_slope_regimes, training_sample_indices,
    exact_costs_at_quantities)
from .cost_curve_models import (CostModelConfig, CostModelError, _numeric, _grid,
    _indices, _day_weights, _amplitude, _booster, _physical, curve_score)
from .cost_model_study import curve_metrics, prediction_table

VERSION = 'matched-static-cost-slope-ablation-v1'
MAX_CANDIDATE_FITS = 140
MAX_PREDICT_CELLS = 50_000_000
MAX_FIXED_ROWS = 2_000_000
BASE = ('spread_bps', 'log_ask_depth', 'log_bid_depth', 'depth_imbalance')
CONCENTRATION = ('ask_hhi', 'bid_hhi', 'ask_top_fraction')
SLOPES = ('ask_linear_slope_bps', 'bid_linear_slope_bps',
          'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000')
CURVATURE = ('ask_quadratic_curvature_bps',)
REGIME_VARIABLE = 'ask_slope_quantity_bps_per_1000'


def feature_arms():
    """Declare every predictor input; preserve the original feature ordering."""
    choices = [('spread_depth', BASE, False),
        ('concentration', BASE+CONCENTRATION, False),
        ('continuous_slopes', BASE+CONCENTRATION+SLOPES, False),
        ('geometry_without_slopes', BASE+CONCENTRATION+CURVATURE, False),
        ('full_geometry', BASE+CONCENTRATION+SLOPES+CURVATURE, False),
        ('full_regime', BASE+CONCENTRATION+SLOPES+CURVATURE, True),
        ('concentration_regime', BASE+CONCENTRATION, True)]
    result = {}
    for name, allowed, regimes in choices:
        columns = [column for column in FEATURE_NAMES if column in allowed]
        result[name] = dict(feature_names=columns, include_regimes=regimes,
            required_source_columns=list(dict.fromkeys(columns+([REGIME_VARIABLE] if regimes else []))),
            predictor_columns=columns+(['regime_low','regime_middle','regime_high'] if regimes else []),
            contains_continuous_slopes=bool(set(columns).intersection(SLOPES)),
            contains_curvature=bool(set(columns).intersection(CURVATURE)))
    return result


CONTRASTS = [
    dict(label='concentration_added', baseline_arm='spread_depth', enhanced_arm='concentration', primary=False),
    dict(label='continuous_slopes_added', baseline_arm='concentration', enhanced_arm='continuous_slopes', primary=True),
    dict(label='curvature_without_slopes', baseline_arm='concentration', enhanced_arm='geometry_without_slopes', primary=False),
    dict(label='slopes_given_other_geometry', baseline_arm='geometry_without_slopes', enhanced_arm='full_geometry', primary=True),
    dict(label='curvature_given_slopes', baseline_arm='continuous_slopes', enhanced_arm='full_geometry', primary=False),
    dict(label='regime_encoding_given_slopes', baseline_arm='full_geometry', enhanced_arm='full_regime', primary=True),
    dict(label='categorical_slope_information', baseline_arm='concentration', enhanced_arm='concentration_regime', primary=True),
]


@dataclass(frozen=True)
class AblationConfig:
    quantities: tuple = (100., 250., 500., 1000.)
    train_per_day: int = 1000
    seed: int = 20261111
    start_time_ny: str = '09:30'
    end_time_ny: str = '16:00'
    selected_dates: tuple | None = None

    def validate(self):
        if type(self.quantities) is not tuple or not 1 <= len(self.quantities) <= 20:
            raise DataError('Fixed quantities must be a bounded immutable tuple')
        values = []
        for value in self.quantities:
            if isinstance(value, (str, bool, np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)):
                raise DataError('Fixed quantities must be finite positive numeric values')
            number = float(value)
            if not math.isfinite(number) or not 0 < number <= 1e9:
                raise DataError('Fixed quantity exceeds its observed-data research bound')
            values.append(number)
        if len(set(values)) != len(values):
            raise DataError('Fixed quantities must be distinct')
        if type(self.train_per_day) is not int or not 30 <= self.train_per_day <= 10000:
            raise DataError('Choose 30 through 10000 fitting states per training day')
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise DataError('Invalid deterministic ablation sample seed')
        return self


def _labels(states, calibration):
    return apply_slope_regimes(states, calibration)


def ablation_features(fitted, states, arm):
    """Only explicitly flagged arms read the slope-derived regime variable."""
    if arm not in fitted['feature_arms']:
        raise CostModelError('Unknown frozen ablation feature arm')
    definition = fitted['feature_arms'][arm]
    prep = fitted['preprocessing_by_arm'][arm]
    raw = _numeric(states, definition['feature_names'])
    clipped = np.clip(raw, prep['minimum'], prep['maximum'])
    scaled = np.clip((clipped-prep['minimum'])/prep['span'], 0., 1.)
    if definition['include_regimes']:
        labels = _labels(states, fitted['calibration'])
        scaled = np.column_stack([scaled, *[labels==label for label in ('low','middle','high')]])
    return scaled


def _predict_queries(fitted, model, states, queries):
    """Direct per-row fractions; monotone curves integrate only native nodes."""
    query = np.asarray(queries, dtype=float)
    if (query.ndim != 2 or query.shape[0] != len(states) or not np.isfinite(query).all()
            or np.any(query < 0) or np.any(query > 1)):
        raise CostModelError('Cost queries must remain inside selected observed capacity')
    h = _numeric(states,['spread_bps'])[:,0]/2
    if np.any(h<0):raise CostModelError('Observed spread cannot be negative')
    floor = h[:,None]*query
    if model['kind']=='spread': return floor
    if model['kind']=='power':
        for name in ('amplitude','exponent'):
            value=model.get(name)
            if (isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating))
                    or not math.isfinite(float(value))):
                raise CostModelError('Power model parameters must remain finite numeric values')
        if model['amplitude']<0 or not 1<=model['exponent']<=4:
            raise CostModelError('Power model parameters violate nonnegative convex cost constraints')
        return floor+model['amplitude']*query**model['exponent']
    z = ablation_features(fitted,states,model['arm'])
    if model['kind']=='state_power':
        amplitude = np.maximum(0., np.expm1(model['estimator'].predict(z)))
        return floor+amplitude[:,None]*query**model['exponent']
    if model['kind']!='monotone_marginal':
        raise CostModelError('Unknown ablation model family')
    base = fitted['x']; mid=(base[:-1]+base[1:])/2
    output = []
    for start in range(0,len(states),2000):
        part = z[start:start+2000]
        design=np.column_stack([np.tile(mid,len(part)),np.repeat(part,len(mid),axis=0)])
        marginal=np.maximum(0.,np.expm1(model['estimator'].predict(design))).reshape(len(part),len(mid))
        if (not np.isfinite(marginal).all()
                or (np.diff(marginal,axis=1)<-1e-8*(1+np.max(marginal,axis=1))[:,None]).any()):
            raise CostModelError('Native marginal predictions violate size monotonicity')
        integral=np.column_stack([np.zeros(len(part)),np.cumsum(marginal*np.diff(base)[None,:],axis=1)])
        output.extend(np.interp(q,base,row) for q,row in zip(query[start:start+len(part)],integral))
    return floor+np.asarray(output)


def predict_ablation_curves(fitted, states, x=None, models=None):
    """Predict static cost curves; optional models permits slope-free deployment."""
    grid=_grid(fitted['x'] if x is None else x,512)
    names=list(fitted['models']) if models is None else list(models)
    if not names or len(set(names))!=len(names) or not set(names).issubset(fitted['models']):
        raise CostModelError('Select distinct known ablation models')
    if len(states)*len(grid)*len(names)>MAX_PREDICT_CELLS:
        raise CostModelError('Ablation predictions exceed their combined cell bound')
    if grid[-1]>fitted['x'][-1]:
        raise CostModelError('Ablation prediction cannot extrapolate selected capacity')
    if not len(states): return {name:np.empty((0,len(grid))) for name in names}
    query=np.broadcast_to(grid,(len(states),len(grid)))
    h=_numeric(states,['spread_bps'])[:,0]/2
    with threadpool_limits(limits=fitted['config'].threads):
        return {name:_physical(_predict_queries(fitted,fitted['models'][name],states,query),grid,h) for name in names}


def fit_slope_ablation_models(data, train_indices, validation_indices,
                             training_indices=None, *, model_config=None, progress=None):
    """Fit on TRAIN; one validation-selected capacity is shared by every arm."""
    config=(model_config or CostModelConfig()).validate()
    states=data['states'];n=len(states);x=_grid(data['x'])
    train=_indices(train_indices,n,'training');validation=_indices(validation_indices,n,'validation')
    sample=_indices(train if training_indices is None else training_indices,n,'fitting')
    if (len(train)<config.min_train_states or len(sample)<config.min_train_states
            or len(validation)<config.min_validation_states or len(sample)>20000
            or not set(sample).issubset(train) or set(train).intersection(validation)):
        raise CostModelError('Ablation training/validation samples are invalid or too small')
    train_days=sorted(states.iloc[train].day.astype(str).unique())
    val_days=sorted(states.iloc[validation].day.astype(str).unique())
    if max(train_days)>=min(val_days):raise CostModelError('Ablation dates must be strictly chronological')
    for ids,days in ((train,train_days),(validation,val_days)):
        if set(ids)!=set(np.flatnonzero(states.day.astype(str).isin(days))):
            raise CostModelError('Ablation partitions must contain entire dates')
    arms=feature_arms()
    fit_count=len(arms)*len(config.boosting_candidates)*(len(config.power_grid)+1)
    if fit_count>MAX_CANDIDATE_FITS:
        raise CostModelError('Ablation candidate fits exceed the bounded shared-capacity protocol')
    truth=np.asarray(data['total_cost_bps_depth'],dtype=float)
    h=_numeric(states,['spread_bps'])[:,0]/2
    if truth.shape!=(n,len(x)):raise CostModelError('Static target shape mismatch')
    _physical(truth,x,h)
    expected=np.diff(truth,axis=1)/np.diff(x)[None,:]-h[:,None]
    marginal=np.asarray(data['marginal_excess_bps'],dtype=float)
    if (marginal.shape!=expected.shape or not np.isfinite(marginal).all()
            or not np.allclose(marginal,expected,rtol=1e-9,atol=1e-7)):
        raise CostModelError('Marginal labels disagree with the common static cost target')
    calibration=calibrate_slope_regimes(states,train_days)
    fitted=dict(models={},feature_arms=arms,preprocessing_by_arm={},calibration=calibration,
                x=x.copy(),config=config,metadata={})
    for arm,definition in arms.items():
        raw=_numeric(states.iloc[train],definition['feature_names'])
        low,high=raw.min(axis=0),raw.max(axis=0)
        fitted['preprocessing_by_arm'][arm]=dict(feature_names=definition['feature_names'],
            minimum=low,maximum=high,span=np.where(high-low>1e-12,high-low,1.))
    fitting,checking=states.iloc[sample],states.iloc[validation]
    weights=_day_weights(fitting.day)
    residual=np.maximum(0.,truth[sample]-h[sample,None]*x[None,:])
    z={arm:ablation_features(fitted,fitting,arm) for arm in arms}
    scores=[]; selections={}

    def score_one(family,candidate,arm,model):
        try:
            query=np.broadcast_to(x,(len(checking),len(x)))
            pred=_physical(_predict_queries(fitted,model,checking,query),x,h[validation])
            metric=curve_score(truth[validation],pred,x,checking.day)
            row=dict(family=family,candidate=candidate,arm=arm,status='converged',
                validation_mse_bps=metric['rmse_bps']**2,validation_rmse_bps=metric['rmse_bps'],
                validation_mae_bps=metric['mae_bps'],shared_validation_mse_bps=None,selected=False)
        except (CostModelError,ValueError,FloatingPointError):
            row=dict(family=family,candidate=candidate,arm=arm,status='failed',
                validation_mse_bps=None,validation_rmse_bps=None,validation_mae_bps=None,
                shared_validation_mse_bps=None,selected=False)
        scores.append(row)
        return row

    with threadpool_limits(limits=config.threads):
        for label,exponent in [('spread_only',None),('linear_marginal',2.),('square_root',1.5)]:
            model=(dict(kind='spread') if exponent is None else
                dict(kind='power',exponent=exponent,amplitude=_amplitude(residual,x,exponent,weights)[0]))
            row=score_one('global',label,'global',model)
            if row['status']!='converged':raise CostModelError('Global ablation benchmark failed')
            row['selected']=True;row['shared_validation_mse_bps']=row['validation_mse_bps']
            fitted['models']['global__'+label]=model
        candidates=[]
        for exponent in config.power_grid:
            model=dict(kind='power',exponent=float(exponent),amplitude=_amplitude(residual,x,float(exponent),weights)[0])
            row=score_one('global_fitted_power','p='+str(exponent),'global',model)
            if row['status']=='converged':candidates.append((row['validation_mse_bps'],len(scores)-1,model))
        if not candidates:raise CostModelError('Global power benchmark has no valid candidate')
        _,chosen,model=min(candidates,key=lambda item:(item[0],item[1]))
        scores[chosen]['selected']=True;scores[chosen]['shared_validation_mse_bps']=scores[chosen]['validation_mse_bps']
        fitted['models']['global__fitted_power']=model

        for family in ('state_power','monotone_marginal'):
            powers=config.power_grid if family=='state_power' else (None,)
            best=None;serial=0
            for exponent in powers:
                response=(np.log1p(_amplitude(residual,x,float(exponent),weights)[1]) if exponent is not None else
                          np.log1p(np.maximum(0.,marginal[sample])).ravel())
                for settings in config.boosting_candidates:
                    serial+=1
                    candidate=('p='+str(exponent)+';' if exponent is not None else '')+'boost='+str(tuple(settings))
                    candidate_models={};candidate_rows=[]
                    for arm in arms:
                        if progress:progress(dict(phase='fit_ablation_candidate',family=family,arm=arm,candidate=candidate))
                        if family=='state_power':
                            estimator=_booster(settings,config)
                            estimator.fit(z[arm],response,sample_weight=weights)
                            model=dict(kind=family,arm=arm,exponent=float(exponent),estimator=estimator)
                        else:
                            mid=(x[:-1]+x[1:])/2
                            design=np.column_stack([np.tile(mid,len(fitting)),np.repeat(z[arm],len(mid),axis=0)])
                            estimator=_booster(settings,config,monotone=[1]+[0]*z[arm].shape[1])
                            estimator.fit(design,response,sample_weight=np.repeat(weights,len(mid)))
                            model=dict(kind=family,arm=arm,estimator=estimator)
                        candidate_models[arm]=model
                        candidate_rows.append(score_one(family,candidate,arm,model))
                    if all(row['status']=='converged' for row in candidate_rows):
                        shared=float(np.mean([row['validation_mse_bps'] for row in candidate_rows]))
                        for row in candidate_rows:row['shared_validation_mse_bps']=shared
                        if best is None or (shared,serial)<best[:2]:
                            best=(shared,serial,candidate,candidate_models)
            if best is None:raise CostModelError('No common valid capacity candidate for '+family)
            shared,_,candidate,models=best
            selections[family]=dict(candidate=candidate,mean_validation_mse_bps=shared,
                boosting=list(next(iter(models.values()))['estimator'].get_params()[key]
                              for key in ('max_iter','max_leaf_nodes','l2_regularization')),
                exponent=next(iter(models.values())).get('exponent'),arms=list(arms))
            for row in scores:
                if row['family']==family and row['candidate']==candidate:row['selected']=True
            for arm in arms:fitted['models'][arm+'__'+family]=models[arm]
    fitted['candidate_scores']=pd.DataFrame(scores)
    fitted['metadata']=dict(version=VERSION,feature_arms=arms,model_names=list(fitted['models']),
        selected_common_candidates=selections,
        global_parameters={name:{key:value for key,value in model.items() if key!='estimator'}
            for name,model in fitted['models'].items() if name.startswith('global__')},
        selected_estimator_parameters={name:dict(parameters=model['estimator'].get_params(),
            exponent=model.get('exponent'),arm=model['arm']) for name,model in fitted['models'].items()
            if 'estimator' in model},
        common_capacity_selection='minimum arithmetic mean of date-balanced validation MSE across ALL seven arms, never mean RMSE',
        feature_order='original Notebook09 feature order within every subset',
        preprocessing_by_arm={arm:{key:(value.tolist() if isinstance(value,np.ndarray) else value)
            for key,value in prep.items()} for arm,prep in fitted['preprocessing_by_arm'].items()},
        regime_calibration=calibration,training_dates=train_days,validation_dates=val_days,
        training_population_states=len(train),fitting_states=len(sample),validation_states=len(validation),
        candidate_booster_fits=fit_count,maximum_candidate_booster_fits=MAX_CANDIDATE_FITS,
        fitting_weight='equal date mass, equal sampled state mass inside date, mean-one row weights',
        sampled_states_per_date={str(k):int(v) for k,v in fitting.day.value_counts().sort_index().items()},
        sample_indices=[int(v) for v in sample],early_stopping=False,refit_after_validation=False,
        test_labels_used_for_fitting_or_selection=False,
        slope_free_guarantee='For frozen common capacity, slope-free predictions use only their declared source feature columns; no regime computation.',
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
            scipy=scipy.__version__,sklearn=sklearn.__version__,threadpoolctl=threadpoolctl.__version__))
    return fitted


def ablation_diagnostics(fitted, states):
    rows=[]
    for arm,definition in fitted['feature_arms'].items():
        prep=fitted['preprocessing_by_arm'][arm]
        raw=_numeric(states,definition['feature_names'])
        outside=(raw<prep['minimum'][None,:])|(raw>prep['maximum'][None,:])
        frame=states[['grid_id','session_id','day']].astype(str).copy()
        frame=frame.assign(arm=arm,feature_outside_training_range=outside.any(axis=1),
            feature_values_clipped=outside.sum(axis=1),include_regimes=definition['include_regimes'])
        rows.append(frame)
    return pd.concat(rows,ignore_index=True)


def paired_date_deltas(states,x,truth,predictions):
    rows=[];positive=np.asarray(x)>0
    actual=np.asarray(truth)[:,positive]
    per_model={name:((np.asarray(value)[:,positive]-actual)/np.asarray(x)[None,positive])
               for name,value in predictions.items()}
    for family in ('state_power','monotone_marginal'):
        for contrast in CONTRASTS:
            base=contrast['baseline_arm']+'__'+family;enhanced=contrast['enhanced_arm']+'__'+family
            table=pd.DataFrame(dict(day=states.day.astype(str).to_numpy(),
                mse_baseline=np.mean(per_model[base]**2,axis=1),
                mse_enhanced=np.mean(per_model[enhanced]**2,axis=1),
                mae_baseline=np.mean(np.abs(per_model[base]),axis=1),
                mae_enhanced=np.mean(np.abs(per_model[enhanced]),axis=1)))
            daily=table.groupby('day',sort=True).mean()
            for day in [*daily.index,'all']:
                mean=daily.mean() if day=='all' else daily.loc[day]
                rows.append(dict(family=family,contrast=contrast['label'],primary=contrast['primary'],
                    baseline_model=base,enhanced_model=enhanced,day=str(day),
                    states=len(table) if day=='all' else int(table.day.eq(day).sum()),
                    mse_baseline=float(mean.mse_baseline),mse_enhanced=float(mean.mse_enhanced),
                    delta_mse=float(mean.mse_enhanced-mean.mse_baseline),
                    mae_baseline=float(mean.mae_baseline),mae_enhanced=float(mean.mae_enhanced),
                    delta_mae=float(mean.mae_enhanced-mean.mae_baseline)))
    return pd.DataFrame(rows)


def fixed_quantity_comparison(data,indices,fitted,quantities):
    """Same quantity and same capacity cohort; report estimation error only."""
    ids=_indices(indices,len(data['states']),'fixed-quantity')
    AblationConfig(quantities=quantities).validate()
    states=data['states'].iloc[ids].reset_index(drop=True)
    q=np.asarray(quantities,dtype=float);n=len(states);k=len(q)
    if n*k>MAX_FIXED_ROWS or n*k*len(fitted['models'])>MAX_PREDICT_CELLS:
        raise DataError('Fixed-quantity comparisons exceed bounded export cells')
    depth=np.asarray(data['depth'])[ids]
    if depth.shape!=(n,) or not np.isfinite(depth).all() or np.any(depth<=0):
        raise DataError('Fixed-quantity comparison requires finite positive observed depth')
    requested=np.broadcast_to(q,(n,k))
    supported=requested<=depth[:,None]
    fractions=requested/depth[:,None]
    true_f=exact_costs_at_quantities(data,ids,requested)
    if not np.isfinite(true_f[supported]).all() or not np.isnan(true_f[~supported]).all():
        raise DataError('Fixed-quantity truth disagrees with observed capacity')
    rows={name:np.repeat(states[name].astype(str).to_numpy(),k)
          for name in ('grid_id','session_id','day','slope_regime')}
    rows.update(reported_quantity=requested.ravel(),visible_ask_depth=np.repeat(depth,k),
        supported=supported.ravel(),size_fraction=fractions.ravel(),
        halfspread_bps=np.repeat(_numeric(states,['spread_bps'])[:,0]/2,k),
        true_total_cost_bps_depth=true_f.ravel(),true_average_cost_bps=(depth[:,None]*true_f/requested).ravel())
    predictions={}
    # Public callers may supply a stale/damaged model bundle. Check every native
    # curve with the same spread/zero/monotonicity/convexity rules as curve
    # prediction before direct per-row queries; do not trust model provenance
    # alone or turn an invalid cost into an apparently feasible cheap purchase.
    native=predict_ablation_curves(fitted,states)
    del native
    with threadpool_limits(limits=fitted['config'].threads):
        for name,model in fitted['models'].items():
            f=_predict_queries(fitted,model,states,np.minimum(fractions,1.))
            if not np.isfinite(f[supported]).all():
                raise CostModelError('Fixed-quantity predictions must remain finite inside observed capacity')
            f[~supported]=np.nan
            predictions[name]=depth[:,None]*f/requested
            rows[name+'_total_cost_bps_depth']=f.ravel()
            rows[name+'_average_cost_bps']=predictions[name].ravel()
    table=pd.DataFrame(rows);metrics=[];coverage=[]
    groups=[('all','all',np.arange(n))]
    groups += [('date',str(day),np.flatnonzero(states.day.astype(str).eq(str(day)))) for day in sorted(states.day.unique())]
    groups += [('regime',str(regime),np.flatnonzero(states.slope_regime.eq(regime))) for regime in sorted(states.slope_regime.unique())]
    true_average=depth[:,None]*true_f/requested
    for j,quantity in enumerate(q):
        for scope,label,group in groups:
            eligible=group[supported[group,j]]
            common=dict(reported_quantity=float(quantity),scope=scope,date_or_regime=label,
                states=len(group),supported_states=len(eligible),unsupported_states=len(group)-len(eligible),
                days=states.iloc[eligible].day.nunique(),coverage_fraction=len(eligible)/len(group) if len(group) else None)
            coverage.append(common)
            for name,pred in predictions.items():
                error=pred[eligible,j]-true_average[eligible,j]
                errors=pd.DataFrame(dict(day=states.iloc[eligible].day.astype(str).to_numpy(),
                    mse=error**2,mae=np.abs(error),bias=error))
                mean=errors.groupby('day').mean().mean() if len(errors) else None
                metrics.append(dict(model=name,**common,
                    rmse_average_cost_bps=float(np.sqrt(mean.mse)) if mean is not None else None,
                    mae_average_cost_bps=float(mean.mae) if mean is not None else None,
                    bias_average_cost_bps=float(mean.bias) if mean is not None else None))
    return table,pd.DataFrame(metrics),pd.DataFrame(coverage)


def run_slope_ablation(frames,config=None,model_config=None,progress=None):
    config=(config or AblationConfig()).validate()
    if progress:progress(dict(phase='build_qualified_static_cost_dataset'))
    data=build_cost_dataset(frames,selected_dates=config.selected_dates,
        start_time_ny=config.start_time_ny,end_time_ny=config.end_time_ny)
    states=data['states'];splits=split_dates(states)
    calibration=calibrate_slope_regimes(states,splits['train'])
    states['slope_regime']=apply_slope_regimes(states,calibration)
    indices={key:np.flatnonzero(states.day.astype(str).isin(days)) for key,days in splits.items()}
    sampling=training_sample_indices(states,splits['train'],max_per_day=config.train_per_day,seed=config.seed)
    fitted=fit_slope_ablation_models(data,indices['train'],indices['validation'],sampling['indices'],
                                    model_config=model_config,progress=progress)
    test=states.iloc[indices['test']].reset_index(drop=True)
    if progress:progress(dict(phase='held_out_ablation_evaluation',test_states=len(test)))
    predicted=predict_ablation_curves(fitted,test)
    truth=data['total_cost_bps_depth'][indices['test']]
    metrics=curve_metrics(test,data['x'],truth,predicted)
    predictions=prediction_table(test,data['x'],truth,predicted)
    paired=paired_date_deltas(test,data['x'],truth,predicted)
    fixed,fixed_metrics,coverage=fixed_quantity_comparison(data,indices['test'],fitted,config.quantities)
    diagnostics=ablation_diagnostics(fitted,test)
    parameters=dict(status='static_cost_slope_ablation_evaluated',version=VERSION,config=asdict(config),
        model_config=asdict(fitted['config']),splits=splits,dataset_audit=data['audit'],
        feature_arms=fitted['feature_arms'],contrasts=CONTRASTS,
        shared_candidate_selection=fitted['metadata']['selected_common_candidates'],
        regime_calibration=calibration,training_sampling=sampling['audit'],model_metadata=fitted['metadata'],
        target='current displayed ASK crossing-cost approximation, not future cost or causal impact',
        fixed_quantity_target='D*F(q/D)/q in average concession bps; same q, states and capacity eligibility for every model',
        equal_target_interpretation='All models buying the same quantity at the same observed ladder incur the same exact cost; only estimated cost errors differ.',
        capacity='Unsupported quantities remain flagged with unavailable exact and predicted costs; no extrapolation.',
        weighting='equal date mass, equal snapshots within date, equal positive size points',
        comparison_protocol='common model capacity per family chosen by mean validation MSE across seven arms',
        direct_slope_redundancy='quantity slope equals 1000*normalized slope/depth; both representations are not independent information',
        regime_information='Regime onehots are slope information; only full_regime and concentration_regime append them.',
        no_slope_interpretation='prediction-input independence conditional on frozen common capacity; common validation selection also uses other arms',
        inference='Paired date-level descriptive errors only; snapshots are correlated and dates were explored previously.',
        untouched_final_test=False,causal_slope_effect_identified=False,
        execution_savings_estimated=False,profitability_established=False,
        uninterrupted_temporal_programs_created=False,source_quality_rules_changed=False,
        source_archives_modified=False,broker_contacted=False,orders_submitted=False)
    return dict(status=parameters['status'],dataset=data,fitted=fitted,splits=splits,sampling=sampling,
        feature_arms=fitted['feature_arms'],candidate_scores=fitted['candidate_scores'],
        predictions=predictions,metrics=metrics,paired_date_deltas=paired,
        fixed_quantity_predictions=fixed,fixed_quantity_metrics=fixed_metrics,
        fixed_quantity_coverage=coverage,diagnostics=diagnostics,parameters=parameters)
