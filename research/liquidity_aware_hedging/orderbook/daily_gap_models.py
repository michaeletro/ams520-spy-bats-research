"""New timestamp-causal models for strict-history and observed-snapshot tracks.

Original source gates, estimator families and predictor arms are reused. The
observed-snapshot track retains generation barriers as explicit diagnostics;
it does not promote a sampled history to a continuous native-book path.
"""
from __future__ import annotations
from collections import OrderedDict
from decimal import Decimal
from functools import lru_cache
import math
import re
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import zero_price_purchasing as zero
from . import slope_strategy as strategy
from .slope_chronology import FRAME_FIELDS
from .cost_curve_models import _day_weights
from .python_data import DataError

VERSION='daily-gap-models-v1'
TRACKS=('strict_history','discrete_snapshot')
FEATURE_ARMS=zero.FEATURE_ARMS
DELTA_LAGS=zero.DELTA_LAGS
base=zero.base
ab=zero.ab
_validate_config=zero._validate_config
feature_manifest=zero.feature_manifest


def chronological_strata(frame, maximum=200):
    """Fixed midpoint index strata from ONLY the supplied already-known pool."""
    if type(maximum) is not int or not 1<=maximum<=200:
        raise DataError('Calibration selection is bounded at 200 origins per date')
    if frame.empty:return frame.copy()
    if frame.grid_id.duplicated().any():raise DataError('Calibration origins must be unique')
    ordered=frame.assign(_strata_order=frame.decision_us.map(int)).sort_values(['_strata_order','grid_id'],kind='stable')
    n=len(ordered)
    positions=np.arange(n) if n<=maximum else ((2*np.arange(maximum)+1)*n)//(2*maximum)
    return ordered.iloc[positions].drop(columns='_strata_order').copy()


def _identity(row, track):
    names=['session_id','day','run_id','epoch']+[n for n in ('clock_epoch','clock_generation','request_generation') if n in row]
    if track=='strict_history':names+=['generation','episode_id']
    return tuple(str(row.get(n,'')) for n in names)


def _track_runs(records, track, qualified_ids, capacities, quantity):
    pending=[];previous=None
    for row in records:
        good=bool(row['_valid'] and row['_selected'] and row['grid_id'] in qualified_ids and capacities.get(row['grid_id'],Decimal(0))>=quantity)
        continuous=bool(good and previous is not None and _identity(row,track)==_identity(previous,track)
                        and row['_ns']-previous['_ns']==strategy.NS)
        if continuous and track=='discrete_snapshot' and str(row['episode_id'])!=str(previous['episode_id']) and str(row['generation'])==str(previous['generation']):
            continuous=False
        if not good or not continuous:
            if pending:yield pending
            pending=[]
        if good:pending.append(row);previous=row
        else:previous=None
    if pending:yield pending


def prepare_track_data(frames, track, config=None, model_config=None, sessions=None, max_calibration_per_day=200):
    """All current features/origin identities; future E arrays remain lazy."""
    if track not in TRACKS:raise DataError('Use strict_history or discrete_snapshot')
    cfg,mc=_validate_config(config or base.AcquisitionConfig(quantity=200.),model_config or base.AcquisitionModelConfig())
    if type(max_calibration_per_day) is not int or not 1<=max_calibration_per_day<=200:
        raise DataError('Calibration selection cannot exceed 200 origins per past date')
    original_fields=set(FRAME_FIELDS)|{'clock_epoch','clock_generation','request_generation'}
    compact=frames[[c for c in frames.columns if c in original_fields]].copy()
    frame=strategy._frame_table(compact,cfg.strategy_config(mc))
    static=base.build_cost_dataset(compact,selected_dates=cfg.selected_dates,start_time_ny=cfg.start_time_ny,end_time_ny=cfg.end_time_ny)
    geometry=static['states'].set_index('grid_id',drop=False)
    selected=frame['_valid']&frame['_selected']
    if not set(frame.loc[selected,'grid_id']).issubset(set(geometry.index)):
        raise DataError('A qualified source history lacks unchanged exact ladder geometry')
    for name in ('ask_side_age_s','bid_side_age_s'):
        if name in frame:
            ages=pd.to_numeric(frame.loc[selected,name],errors='coerce')
            if ages.isna().any() or (~np.isfinite(ages)).any() or ages.lt(0).any() or ages.gt(5.).any():
                raise DataError('A valid row contradicts the five-second side-age limit')
    for _,group in frame.groupby('session_id',sort=False):
        generations=group.generation.map(int).tolist()
        if any(b<a for a,b in zip(generations,generations[1:])):
            raise DataError('Native generation counters cannot regress within a capture')
    records=frame.to_dict('records')
    rows={str(row['grid_id']):row for row in records}
    by_native={(str(row['session_id']),int(row['_ns'])):row for row in records}
    capacities={gid:sum((q for _,q in base.parse_ask_ladder(rows[gid]['ask_ladder_json'])),Decimal(0)) for gid in geometry.index}
    quantity=Decimal(str(cfg.quantity));features=[];origins=[];run_audit=[];u=np.linspace(0.,1.,21)
    for number,run in enumerate(_track_runs(records,track,set(geometry.index),capacities,quantity),1):
        n=len(run)
        run_audit.append(dict(track=track,day=run[0]['day'],session_id=run[0]['session_id'],run_number=number,grid_rows=n,
            source_span_seconds=n-1,source_first_grid_id=run[0]['grid_id'],source_last_grid_id=run[-1]['grid_id']))
        for k in range(10,n):
            history=run[k-10:k+1];current=run[k]
            feature,reason=strategy._current_features(history,cfg.strategy_config(mc))
            if feature is None:continue
            gid=str(current['grid_id'])
            for name in base.FEATURE_NAMES:
                if name not in feature:feature[name]=geometry.loc[gid,name]
            current_slopes=zero.fp._row_slopes(current)
            for name in ab.REMOVED_SLOPE_FEATURES:zero.fp._close(float(feature[name]),current_slopes[name],name)
            for lag in DELTA_LAGS:
                prior=zero.fp._row_slopes(run[k-lag])
                for name in ab.REMOVED_SLOPE_FEATURES:feature[f'delta_{name}_lag{lag}s']=current_slopes[name]-prior[name]
            L,_=zero.current_surface(current,cfg.quantity,u)
            barriers=sum(str(a['generation'])!=str(b['generation']) for a,b in zip(history,history[1:]))
            strict=all(_identity(a,'strict_history')==_identity(current,'strict_history') for a in history)
            feature.update(feature_start_ns=str(history[0]['_ns']),zero_price_L_bps=L,track=track,
                strict_history_eligible=bool(strict),native_generation_barrier_edges_in_history=barriers,
                native_generation_counter_increase_in_history=int(current['generation'])-int(history[0]['generation']))
            features.append(feature)
            if k+10>=n:continue
            window=run[k-10:k+11];future=run[k+10]
            origins.append(dict(grid_id=gid,session_id=str(current['session_id']),day=str(current['day']),decision_us=str(current['_us']),
                decision_ns=str(current['_ns']),feature_start_us=feature['feature_start_us'],feature_start_ns=feature['feature_start_ns'],
                label_us=str(future['_us']),label_ns=str(future['_ns']),track=track,
                strict_full_path_eligible=all(_identity(a,'strict_history')==_identity(current,'strict_history') for a in window),
                native_generation_barrier_edges_in_full_window=sum(str(a['generation'])!=str(b['generation']) for a,b in zip(window,window[1:]))))
    feature_table=pd.DataFrame(features)
    if not feature_table.empty:base._numeric(feature_table,list(FEATURE_ARMS['slope_changes'])+['zero_price_L_bps'])
    origin_columns=['grid_id','session_id','day','decision_us','decision_ns','feature_start_us','feature_start_ns','label_us','label_ns','track','strict_full_path_eligible','native_generation_barrier_edges_in_full_window']
    origin_table=pd.DataFrame(origins,columns=origin_columns)
    if feature_table.empty:feature_table=pd.DataFrame(columns=['grid_id','session_id','day','decision_us','decision_ns','feature_start_us','feature_start_ns',*FEATURE_ARMS['slope_changes'],'zero_price_L_bps'])
    if feature_table.grid_id.duplicated().any() or origin_table.grid_id.duplicated().any():raise DataError('Prepared identities are duplicated')
    dates=sorted(set(frame.day.astype(str))|(set(sessions.recording_date.astype(str)) if sessions is not None else set()))
    coverage=pd.DataFrame([dict(track=track,day=day,feature_rows=int(feature_table.day.eq(day).sum()),full_label_origin_candidates=int(origin_table.day.eq(day).sum()),
        individually_valid_rth_rows=int((selected&frame.day.eq(day)).sum())) for day in dates])
    return dict(version=VERSION,track=track,config=cfg,model_config=mc,max_calibration_per_day=max_calibration_per_day,
        frame=frame,features=feature_table,origin_candidates=origin_table,origins=origin_table,u=u,
        coverage=coverage,run_audit=pd.DataFrame(run_audit),source_audit=static['audit'],
        _rows=rows,_native_rows=by_native,_features=feature_table.set_index('grid_id',drop=False),_origins=origin_table.set_index('grid_id',drop=False),
        source_gates_unchanged=True,strict_native_generation_gate_required=track=='strict_history',
        labels_lazy=True,gap_diagnostics_are_predictors=False)


def choose_release_schedule(data, decision_rows=None):
    """Earliest causal refit per date; future TEST counts are never inspected."""
    origins=data['origin_candidates'].copy();features=data['features']
    if origins.empty or features.empty:return dict(releases=[],audit=pd.DataFrame(),candidate_audit=pd.DataFrame())
    for name in ('decision_us','feature_start_us','label_us'):origins['_'+name]=origins[name].map(int)
    if origins._decision_us.duplicated().any():raise DataError('Ambiguous origin clocks cannot order roles')
    candidates=features if decision_rows is None else decision_rows
    if set(candidates.grid_id.astype(str))!=set(features.grid_id.astype(str)) or len(candidates)!=len(features):
        raise DataError('Refit candidates must contain ALL qualified current feature rows, not a sampled execution cohort')
    candidates=features
    candidates=candidates.copy();candidates['_order']=candidates.decision_us.map(int);candidates=candidates.sort_values(['_order','grid_id'],kind='stable')
    releases=[];audit=[];candidate_audit=[];mc=data['model_config']
    for day in sorted(candidates.day.astype(str).unique()):
        chosen=None;attempts=0
        for candidate in candidates[candidates.day.astype(str).eq(day)].itertuples():
            attempts+=1;history_start=int(candidate.feature_start_us)
            past=origins[origins._label_us<history_start]
            selected=pd.concat([chronological_strata(g,data['max_calibration_per_day']) for _,g in past.groupby('day',sort=True)],ignore_index=True) if len(past) else past.copy()
            selected=selected.sort_values(['_decision_us','grid_id'],kind='stable')
            validation=selected.tail(mc.min_validation_origins)
            if len(validation)<mc.min_validation_origins:continue
            train=selected[selected._label_us<int(validation._feature_start_us.min())]
            if len(train)<mc.min_train_origins:continue
            cutoff=int(validation._label_us.max())
            if cutoff>=history_start:raise DataError('Released labels overlap current feature history')
            release_id=f"{data['track']}|Q{data['config'].quantity:g}|{day}"
            train_ids=train.grid_id.astype(str).tolist();val_ids=validation.grid_id.astype(str).tolist()
            chosen=dict(release_id=release_id,track=data['track'],quantity=float(data['config'].quantity),day=day,
                release_grid_id=str(candidate.grid_id),release_decision_us=str(candidate.decision_us),release_feature_start_us=str(history_start),
                availability_label_us=str(cutoff),train_origin_ids=train_ids,validation_origin_ids=val_ids,
                selected_origin_ids=selected.grid_id.astype(str).tolist(),matured_origin_candidates=len(past),
                selected_calibration_origins=len(selected),train_origins=len(train),validation_origins=len(validation),
                purged_selected_origins=len(selected)-len(train)-len(validation),
                label_to_current_history_margin_seconds=(history_start-cutoff)/1000000.,
                candidate_features_checked=attempts,future_test_count_used_for_release=False)
            role={gid:'train' for gid in train_ids};role.update({gid:'validation' for gid in val_ids});selected_ids=set(selected.grid_id.astype(str))
            record=past[['grid_id','day','decision_us','feature_start_us','label_us']].copy()
            record.insert(0,'release_id',release_id);record['selected_calibration']=record.grid_id.isin(selected_ids)
            record['role']=record.grid_id.map(role).fillna('not_selected')
            record.loc[record.selected_calibration&record.role.eq('not_selected'),'role']='purged_selected'
            candidate_audit.append(record)
            break
        if chosen is not None:
            releases.append(chosen);audit.append({k:v for k,v in chosen.items() if not k.endswith('_ids')})
        else:audit.append(dict(track=data['track'],quantity=data['config'].quantity,day=day,status='insufficient_matured_purged_train_validation',candidate_features_checked=attempts,train_origins=0,validation_origins=0))
    return dict(releases=releases,audit=pd.DataFrame(audit),candidate_audit=pd.concat(candidate_audit,ignore_index=True) if candidate_audit else pd.DataFrame())


def _surface_dataset(data, roles):
    """Materialize only explicit origin IDs and their true future curves."""
    if sum(len(ids) for ids in roles.values())*10*21>1000000:
        raise DataError('Lazy materialized label batch exceeds its original prediction-size bound')
    cfg=data['config'];u=data['u'];origin_rows=[];labels=[];inputs=[];L=[];E=[];zero_L=[]
    @lru_cache(maxsize=4096)
    def ladder(gid):return base.parse_ask_ladder(data['_rows'][gid]['ask_ladder_json'])
    for partition,ids in roles.items():
        for gid in ids:
            if gid not in data['_origins'].index:raise DataError('An origin lacks complete qualified labels')
            origin=data['_origins'].loc[gid].to_dict();origin['partition']=partition;origin_rows.append(origin)
            feature=data['_features'].loc[gid].to_dict();sid=str(origin['session_id']);now=int(origin['decision_ns'])
            for h in range(1,11):
                future=data['_native_rows'].get((sid,now+h*strategy.NS))
                if future is None:raise DataError('A full-label origin lost a future snapshot')
                asks=ladder(future['grid_id'])
                if len(asks)!=10 or sum((q for _,q in asks),Decimal(0))<Decimal(str(cfg.quantity)):
                    raise DataError('A future label lost full target capacity')
                price=np.asarray([float(p) for p,_ in asks]);size=np.asarray([float(q) for _,q in asks])
                taken=np.clip(cfg.quantity*u[None,:]-(np.cumsum(size)-size)[:,None],0.,size[:,None])
                excess=(price-price[0])@taken/(float(feature['midpoint'])*cfg.quantity)*10000
                l=10000*(price[0]/float(feature['midpoint'])-1.)
                labels.append(dict(origin_grid_id=gid,session_id=sid,day=origin['day'],origin_us=origin['decision_us'],origin_ns=origin['decision_ns'],
                    label_us=future['decision_us'],label_ns=future['decision_ns'],horizon_seconds=h,current_midpoint=float(feature['midpoint']),
                    future_best_ask=price[0],true_L_bps=l,partition=partition))
                inputs.append({**{name:feature[name] for name in FEATURE_ARMS['slope_changes']},'horizon_seconds':h,'zero_price_L_bps':feature['zero_price_L_bps']})
                L.append(l);E.append(excess);zero_L.append(feature['zero_price_L_bps'])
    origin_table=pd.DataFrame(origin_rows,columns=[*data['origin_candidates'].columns,'partition'])
    label_table=pd.DataFrame(labels,columns=['origin_grid_id','session_id','day','origin_us','origin_ns','label_us','label_ns','horizon_seconds','current_midpoint','future_best_ask','true_L_bps','partition'])
    input_table=pd.DataFrame(inputs,columns=[*FEATURE_ARMS['slope_changes'],'horizon_seconds','zero_price_L_bps'])
    E=np.asarray(E,float).reshape(-1,len(u));L=np.asarray(L,float)
    if len(E):base._physical(E,u,np.zeros(len(E)))
    return dict(config=cfg,features=data['features'],origins=origin_table,label_rows=label_table,forecast_inputs=input_table,
        L=L,E=E,u=u,zero_price_L=np.asarray(zero_L,float),splits={p:tuple(ids) for p,ids in roles.items()})


def make_release_dataset(data, release):
    train=release['train_origin_ids'];validation=release['validation_origin_ids']
    if set(train)&set(validation):raise DataError('Training and validation origins overlap')
    if not set(train+validation).issubset(set(release['selected_origin_ids'])):
        raise DataError('A fitting role bypasses its declared calibration sample')
    chosen=data['_origins'].loc[release['selected_origin_ids']]
    if chosen.groupby('day').size().gt(data['max_calibration_per_day']).any():
        raise DataError('A release exceeds the per-past-date calibration cap')
    prepared=_surface_dataset(data,{'train':train,'validation':validation})
    origins=prepared['origins'];a=origins[origins.partition.eq('train')];b=origins[origins.partition.eq('validation')]
    if a.empty or b.empty or max(a.label_us.map(int))>=min(b.feature_start_us.map(int)):
        raise DataError('Training labels overlap validation information')
    if max(b.label_us.map(int))>=int(release['release_feature_start_us']):raise DataError('Labels have not matured before the complete current history')
    return prepared


def make_scoring_dataset(data, fitted, origin_ids=None):
    """Ex-post bounded TEST sample, separate from operational fit release."""
    meta=fitted['metadata'];cutoff=max(int(meta['availability_label_us']),int(meta['virtual_fit_finished_us']))
    candidates=data['origin_candidates']
    if origin_ids is not None:candidates=candidates[candidates.grid_id.isin(set(origin_ids))]
    else:candidates=candidates[candidates.day.eq(meta['release_day'])]
    candidates=candidates[(candidates.feature_start_us.map(int)>cutoff)&(candidates.decision_us.map(int)>=int(meta['release_decision_us']))]
    selected=pd.concat([chronological_strata(g,200) for _,g in candidates.groupby('day',sort=True)],ignore_index=True) if len(candidates) else candidates.copy()
    ids=selected.grid_id.astype(str).tolist();prepared=_surface_dataset(data,{'development_holdout':ids})
    prepared['scoring_gate']=dict(status='eligible' if len(ids)>=data['model_config'].min_test_origins else 'insufficient_test_origins',
        test_origins=len(ids),minimum_test_origins=data['model_config'].min_test_origins,all_candidate_origins=len(candidates),fit_or_release_uses_this_gate=False)
    return prepared


def _fit_train_validation_core(data, config=None, model_config=None, progress=None):
    cfg, mc = _validate_config(config or data['config'], model_config or base.AcquisitionModelConfig())
    if data['config'].quantity != cfg.quantity or data['config'].forecast_seconds != cfg.forecast_seconds:
        raise DataError('Zero-price quantity-specific cost labels cannot be rescaled')
    labels = data['label_rows']; inputs = data['forecast_inputs']; u = np.asarray(data['u'], float)
    train = np.flatnonzero(labels.partition.eq('train')); validation = np.flatnonzero(labels.partition.eq('validation'))
    for partition, minimum in [('train', mc.min_train_origins), ('validation', mc.min_validation_origins)]:
        if labels.loc[labels.partition.eq(partition), 'origin_grid_id'].nunique() < minimum:
            raise DataError('Zero-price fold has insufficient ' + partition + ' origins')
    origins = data['origins']
    for earlier, later in [('train', 'validation')]:
        a = origins[origins.partition.eq(earlier)]; b = origins[origins.partition.eq(later)]
        if max(a.label_us.map(int)) >= min(b.feature_start_us.map(int)):
            raise DataError('Zero-price fold information intervals overlap')
    weights = _day_weights(labels.iloc[train].day)
    arms = {}; designs = {}; candidates = []; selected = {}
    for arm, names in FEATURE_ARMS.items():
        raw = base._numeric(inputs, list(names) + ['horizon_seconds']); raw[:, -1] /= cfg.forecast_seconds
        mean = raw[train].mean(axis=0); span = raw[train].std(axis=0); span = np.where(span > 1e-12, span, 1.)
        designs[arm] = (raw - mean) / span
        arms[arm] = dict(feature_names=list(names), scaler_mean=mean, scaler_span=span,
            training_feature_min=raw[train].min(axis=0), training_feature_max=raw[train].max(axis=0), E_models={})
    with threadpool_limits(limits=mc.threads):
        for family in ('power', 'flex'):
            best = None; serial = 0
            for exponent in mc.power_grid if family == 'power' else (None,):
                prepared = {}
                for arm in FEATURE_ARMS:
                    z = designs[arm]
                    if family == 'power':
                        basis = u ** float(exponent)
                        amplitude = np.maximum(0., data['E'][train] @ basis / np.dot(basis, basis))
                        prepared[arm] = (z[train], np.log1p(amplitude), weights)
                    else:
                        middle = (u[:-1] + u[1:]) / 2
                        x = np.column_stack([np.tile(middle, len(train)), np.repeat(z[train], len(middle), axis=0)])
                        marginal = np.diff(data['E'][train], axis=1) / np.diff(u)[None, :]
                        if np.any(marginal < -1e-8):
                            raise DataError('Zero-price future excess labels lost convexity')
                        prepared[arm] = (x, np.log1p(np.maximum(0., marginal)).ravel(),
                                        np.repeat(weights / len(middle), len(middle)))
                for setting in mc.boosting_candidates:
                    serial += 1; models = {}; losses = []; rows = []
                    if progress:
                        progress(dict(phase='fit_zero_price_cost_candidate', quantity=cfg.quantity,
                                      family=family, exponent=exponent, boosting=list(setting)))
                    for arm in FEATURE_ARMS:
                        x, response, fit_weights = prepared[arm]
                        estimator = ab._fit_excess(x, response, fit_weights, family, setting, mc)
                        model = dict(kind=family, estimator=estimator,
                                     exponent=float(exponent) if exponent is not None else None)
                        prediction = base._excess(model, designs[arm][validation], u)
                        metrics = base._forecast_score(labels.iloc[validation], data['L'][validation],
                            data['E'][validation], data['zero_price_L'][validation], prediction, u)
                        if not all(math.isfinite(v) for v in metrics.values()):
                            raise DataError('Zero-price common validation loss is nonfinite')
                        row = dict(component=family, arm=arm,
                            candidate=('p=' + str(exponent) + ';' if exponent is not None else '') + 'boost=' + str(setting),
                            validation_mse_bps2=metrics['mse'], selected=False)
                        candidates.append(row); rows.append(row); losses.append(metrics['mse']); models[arm] = model
                    mean_loss = float(np.mean(losses))
                    if best is None or (mean_loss, serial) < best[:2]:
                        best = (mean_loss, serial, models, rows, setting, exponent)
            loss, _, models, rows, setting, exponent = best
            for row in rows: row['selected'] = True
            for arm in FEATURE_ARMS: arms[arm]['E_models'][family] = models[arm]
            selected[family] = dict(exponent=float(exponent) if exponent is not None else None,
                boosting=list(setting), mean_three_arm_validation_mse_bps2=loss)
    cutoff = max(labels.loc[labels.partition.isin(['train', 'validation']), 'label_us'].map(int))
    return dict(quantity=float(cfg.quantity), forecast_seconds=cfg.forecast_seconds, u=u.copy(), config=cfg,
        model_config=mc, arms=arms, candidate_scores=pd.DataFrame(candidates),
        metadata=dict(version=VERSION, availability_label_us=str(cutoff), selected_settings=selected,
            splits=data['splits'], feature_manifest=feature_manifest(), test_labels_used_for_fitting_or_selection=False,
            fitted_price_models=0, expected_price_change_bps=0.,
            price_surface='current best ASK held fixed at all horizons; common observed half-spread retained',
            capacity_selection='one common power exponent/tree setting or flexible tree setting across THREE validation arms',
            validation_loss='full future average-cost MSE with the SAME frozen current-halfspread L; no learned price forecast',
            fitting='TRAIN-only scalers and E trees, original grids; equal date/origin-horizon weighting',
            quantity_specific_fit=True, no_clipping_or_imputation=True,
            versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=base.sklearn.__version__)))


def fit_train_validation_only(data, config=None, model_config=None, progress=None):
    """Exact original E estimation, after removing every future TEST row."""
    keep=data['label_rows'].partition.isin(['train','validation']).to_numpy()
    local=dict(data)
    local['label_rows']=data['label_rows'].loc[keep].copy().reset_index(drop=True)
    local['forecast_inputs']=data['forecast_inputs'].loc[keep].copy().reset_index(drop=True)
    for name in ('L','E','zero_price_L'):local[name]=np.asarray(data[name])[keep].copy()
    local['origins']=data['origins'].loc[data['origins'].partition.isin(['train','validation'])].copy().reset_index(drop=True)
    local['splits']={k:v for k,v in data.get('splits',{}).items() if k in ('train','validation')}
    result=_fit_train_validation_core(local,config,model_config,progress)
    result['metadata']['fit_contract']='Causal TRAIN/VAL only; future TEST count and values are not inspected'
    result['metadata']['minimum_test_origins_scope']='Separate ex-post scoring guard, not a release condition'
    return result


def fit_release(data, release, *, protocol_sha256, progress=None):
    """One frozen target-specific release after caller protocol verification."""
    if not isinstance(protocol_sha256,str) or not re.fullmatch(r'[a-f0-9]{64}',protocol_sha256):
        raise DataError('A verified frozen protocol identity is required before fitting')
    if release['track']!=data['track'] or float(release['quantity'])!=float(data['config'].quantity):
        raise DataError('A release cannot be reused across tracks or target sizes')
    started=time.perf_counter()
    prepared=make_release_dataset(data,release)
    fitted=fit_train_validation_only(prepared,data['config'],data['model_config'],progress)
    train_features=data['_features'].loc[release['train_origin_ids']]
    values=train_features.ask_slope_quantity_bps_per_1000.to_numpy(float)
    low,high=map(float,np.quantile(values,[1/3,2/3]))
    regime=dict(status='qualified' if low<high else 'unclassified_degenerate_training',low_cut=low,high_cut=high,
        variable='ask_slope_quantity_bps_per_1000',train_origins=len(values),predictor=False,fitting='TRAIN origin values only')
    elapsed=time.perf_counter()-started
    cutoff=max(prepared['label_rows'].label_us.map(int))
    finish=cutoff+math.ceil(elapsed*1000000.)
    fitted['metadata'].update(track=data['track'],release_id=release['release_id'],release_day=release['day'],
        release_decision_us=release['release_decision_us'],release_feature_start_us=release['release_feature_start_us'],
        availability_label_us=str(cutoff),virtual_fit_finished_us=str(finish),fit_elapsed_seconds=elapsed,
        fit_elapsed_scope='Lazy label materialization, estimator fits and TRAIN regime calibration',
        label_to_current_history_margin_seconds=release['label_to_current_history_margin_seconds'],
        fit_finished_before_candidate_history=finish<int(release['release_feature_start_us']),
        availability_scope='Retrospective measured compute delay; not a production deployment claim',
        frozen_protocol_sha256=protocol_sha256,protocol_identity_verified_by_caller=True,
        train_origin_ids=list(release['train_origin_ids']),validation_origin_ids=list(release['validation_origin_ids']),
        selected_origin_ids=list(release['selected_origin_ids']),future_test_count_used_for_release=False,
        slope_regime_calibration=regime)
    return fitted


def forecast_provider(data_by_track_quantity, fitted_releases, *, cache_size=4096):
    """Common CURRENT-only simulator callback; all six models or one fallback."""
    if type(cache_size) is not int or not 1<=cache_size<=10000:raise DataError('Bound the current forecast cache')
    models={}
    for key,value in fitted_releases.items():
        if isinstance(value,dict) and 'metadata' in value:seq=[value]
        elif isinstance(value,dict):seq=list(value.values())
        else:seq=list(value)
        models[key]=sorted(seq,key=lambda f:(int(f['metadata']['release_decision_us']),f['metadata']['release_id']))
    cache=OrderedDict()
    def provider(row, *, track, quantity):
        key=(track,float(quantity));data=data_by_track_quantity.get(key)
        if data is None:return dict(available=False,model_available=False,feature_available=False,reason='track_quantity_unavailable',evaluation_role='pre_model_warmup')
        gid=str(row['grid_id']);decision=int(row['decision_us'])
        candidates=[f for f in models.get(key,[]) if int(f['metadata']['release_decision_us'])<=decision
            and int(f['metadata']['virtual_fit_finished_us'])<decision]
        feature=data['_features'].loc[gid] if gid in data['_features'].index else None
        if feature is None:
            return dict(available=False,model_available=bool(candidates),feature_available=False,reason='required_history_unavailable',
                evaluation_role='model_available_feature_fallback' if candidates else 'pre_model_warmup',
                release_id=candidates[-1]['metadata']['release_id'] if candidates else '')
        if int(feature.decision_us)!=decision or str(feature.session_id)!=str(row['session_id']):raise DataError('Forecast identity disagrees with current source feature')
        history=int(feature.feature_start_us)
        eligible=[f for f in candidates if int(f['metadata']['availability_label_us'])<history
                  and int(f['metadata']['virtual_fit_finished_us'])<history]
        if not eligible:
            return dict(available=False,model_available=bool(candidates),feature_available=True,reason='model_not_available_before_entire_history',
                evaluation_role='model_available_feature_fallback' if candidates else 'pre_model_warmup',
                release_id=candidates[-1]['metadata']['release_id'] if candidates else '')
        fitted=eligible[-1];meta=fitted['metadata'];cache_key=(key,meta['release_id'],gid)
        if cache_key not in cache:
            pred=zero.predict_zero_cost_surfaces(fitted,pd.DataFrame([feature.to_dict()]))
            arms={arm:{kind:pred['arms'][arm][kind][0].copy() for kind in ('powerE','flexE')} for arm in FEATURE_ARMS}
            calibration=meta.get('slope_regime_calibration',{})
            slope=float(feature.ask_slope_quantity_bps_per_1000)
            regime=('low' if slope<=calibration['low_cut'] else 'high' if slope>=calibration['high_cut'] else 'middle') if calibration.get('status')=='qualified' else 'unclassified'
            result=dict(available=True,model_available=True,feature_available=True,evaluation_role='common_qualified_model',reason='qualified_current_features_and_released_common_models',
                u=pred['u'].copy(),arms=arms,feature_start_us=str(history),availability_label_us=meta['availability_label_us'],
                virtual_fit_finished_us=meta['virtual_fit_finished_us'],release_decision_us=meta['release_decision_us'],release_id=meta['release_id'],track=track,quantity=float(quantity),
                strict_history_eligible=bool(feature.get('strict_history_eligible',track=='strict_history')),slope_regime=regime)
            for arm in arms.values():
                for value in arm.values():value.setflags(write=False)
            result['u'].setflags(write=False);cache[cache_key]=result
            if len(cache)>cache_size:cache.popitem(last=False)
        else:cache.move_to_end(cache_key)
        return cache[cache_key]
    return provider
