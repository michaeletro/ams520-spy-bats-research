"""Expanding, whole-date development evaluation of the frozen static models.

No clock/reconstruction rule or model specification is changed here. Current
displayed-cost approximation is distinct from future prediction and execution.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import date

import numpy as np
import pandas as pd

from .python_data import DataError
from .cost_curve_data import build_cost_dataset, training_sample_indices, apply_slope_regimes
from .cost_curve_models import CostModelConfig
from .cost_slope_ablation import (AblationConfig, fit_slope_ablation_models,
    predict_ablation_curves, paired_date_deltas, ablation_diagnostics,
    fixed_quantity_comparison)
from .cost_model_study import curve_metrics

VERSION = 'all-date-static-cost-expanding-v1'


def static_date_folds(states):
    """Frozen stricter warm-up: two TRAIN dates/30 states, VAL/TEST >=10.

    Date blocks are contiguous in the observed eligible-date sequence. After a
    test block, old VAL joins TRAIN and old TEST becomes VAL. Each tested state
    is scored once; later dates never supply an earlier fit or selection.
    """
    if not isinstance(states, pd.DataFrame) or not {'day', 'grid_id'} <= set(states):
        raise DataError('Static walk needs source dates and unique grid identities')
    if states.empty:
        return [], pd.DataFrame([dict(status='not_evaluated', reason='no_qualified_states')])
    if not states.grid_id.astype(str).is_unique or states.day.isna().any():
        raise DataError('Static walk needs nonmissing dates and unique source states')
    days = sorted(states.day.astype(str).unique())
    try:
        if any(date.fromisoformat(d).isoformat() != d for d in days):
            raise ValueError
    except ValueError:
        raise DataError('Static walk requires canonical observation dates') from None
    counts = states.day.astype(str).value_counts().to_dict()
    cursor = 0
    train = []
    while cursor < len(days) and (len(train) < 2 or sum(counts[d] for d in train) < 30):
        train.append(days[cursor]); cursor += 1
    val = []
    while cursor < len(days) and sum(counts[d] for d in val) < 10:
        val.append(days[cursor]); cursor += 1
    folds, audit = [], []
    while True:
        test = []
        while cursor < len(days) and sum(counts[d] for d in test) < 10:
            test.append(days[cursor]); cursor += 1
        ntr, nv, nt = (sum(counts[d] for d in a) for a in (train, val, test))
        reason = ('insufficient_train' if len(train) < 2 or ntr < 30 else
                  'insufficient_validation' if nv < 10 else
                  'insufficient_remaining_test' if nt < 10 else '')
        fold_id = 'static-expanding-' + '-through-'.join(test) if test else 'none'
        audit.append(dict(fold_id=fold_id, train_days=','.join(train),
            validation_days=','.join(val), test_days=','.join(test),
            train_states=ntr, validation_states=nv, test_states=nt,
            status='eligible' if not reason else 'not_evaluated', reason=reason))
        if reason:
            break
        if not max(train) < min(val) or not max(val) < min(test):
            raise DataError('Static walk dates overlap or reverse')
        folds.append((fold_id, dict(train=tuple(train), validation=tuple(val), test=tuple(test))))
        if cursor == len(days):
            break
        train = train + val
        val = test
    tested = [d for _, split in folds for d in split['test']]
    if len(tested) != len(set(tested)):
        raise DataError('Static walk would evaluate a date more than once')
    return folds, pd.DataFrame(audit)


def aggregate_static_metrics(daily):
    """Pool equal-date squared losses; never average RMSE across folds."""
    if daily.empty:
        return daily.copy()
    if daily.duplicated(['model', 'date_or_regime']).any():
        raise DataError('Duplicate out-of-sample static model/date score')
    rows = []
    for model, group in daily.groupby('model', sort=True):
        rows.append(dict(model=model, scope='all_expanding_test_dates', date_or_regime='all',
            states=int(group.states.sum()), days=len(group), size_points=int(group.size_points.iloc[0]),
            rmse_average_cost_bps=float(np.sqrt(np.mean(group.rmse_average_cost_bps**2))),
            mae_average_cost_bps=float(group.mae_average_cost_bps.mean()),
            bias_average_cost_bps=float(group.bias_average_cost_bps.mean()),
            rmse_normalized_total_cost=float(np.sqrt(np.mean(group.rmse_normalized_total_cost**2)))))
    return pd.DataFrame(rows)


def _subset(data, ids):
    n = len(data['states'])
    result = {}
    for key, value in data.items():
        if isinstance(value, pd.DataFrame) and len(value) == n:
            result[key] = value.iloc[ids].reset_index(drop=True).copy()
        elif isinstance(value, np.ndarray) and value.ndim and value.shape[0] == n and key != 'x':
            result[key] = value[ids].copy()
        else:
            result[key] = value
    return result


def run_static_dataset(data, config=None, model_config=None, progress=None):
    """Evaluate an already validated static dataset, retaining every fold."""
    cfg = (config or AblationConfig()).validate()
    mc = (model_config or CostModelConfig()).validate()
    if mc.min_train_states < 20 or mc.min_validation_states < 10:
        raise DataError('Original static model sample minimums cannot be relaxed')
    states = data['states']
    folds, fold_audit = static_date_folds(states)
    tables = {k: [] for k in ('metrics_by_fold', 'candidate_scores', 'paired_date_losses',
        'fixed_quantity_metrics', 'fixed_quantity_coverage', 'feature_ranges', 'training_samples')}
    models, prediction_arrays, tested_frames, seen = {}, {}, [], set()
    for fold_id, split in folds:
        days = sum((list(v) for v in split.values()), [])
        eligible = np.flatnonzero(states.day.astype(str).isin(days))
        fold_data = _subset(data, eligible)
        fstates = fold_data['states']
        ids = {key: np.flatnonzero(fstates.day.astype(str).isin(value)) for key, value in split.items()}
        sample = training_sample_indices(fstates, split['train'], max_per_day=cfg.train_per_day, seed=cfg.seed)
        if progress:
            progress(dict(phase='fit_expanding_static_fold', fold_id=fold_id, splits=split))
        fitted = fit_slope_ablation_models(fold_data, ids['train'], ids['validation'],
            sample['indices'], model_config=mc, progress=progress)
        # Evaluation strata use only this fold's earlier feature calibration.
        # The fixed-quantity helper also requires these declared strata.
        fstates['slope_regime'] = apply_slope_regimes(fstates, fitted['calibration'])
        test = fstates.iloc[ids['test']].reset_index(drop=True).copy()
        overlap = seen.intersection(test.grid_id.astype(str))
        if overlap:
            raise DataError('Repeated out-of-sample static state')
        seen.update(test.grid_id.astype(str))
        test['fold_id'] = fold_id
        predicted = predict_ablation_curves(fitted, test)
        truth = fold_data['total_cost_bps_depth'][ids['test']]
        arrays = dict(x=fold_data['x'], truth=truth, grid_id=test.grid_id.astype(str).to_numpy(dtype=str))
        arrays.update(predicted)
        prediction_arrays[fold_id] = arrays
        models[fold_id] = fitted
        tested_frames.append(test)
        raw = dict(metrics_by_fold=curve_metrics(test, data['x'], truth, predicted),
            candidate_scores=fitted['candidate_scores'],
            paired_date_losses=paired_date_deltas(test, data['x'], truth, predicted),
            feature_ranges=ablation_diagnostics(fitted, test),
            training_samples=pd.DataFrame(sample['audit']))
        _, fixed, coverage = fixed_quantity_comparison(fold_data, ids['test'], fitted, cfg.quantities)
        raw.update(fixed_quantity_metrics=fixed, fixed_quantity_coverage=coverage)
        for key, value in raw.items():
            decorated = value.copy(); decorated.insert(0, 'fold_id', fold_id)
            tables[key].append(decorated)
    assembled = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in tables.items()}
    daily = assembled['metrics_by_fold']
    daily = daily[daily.scope.eq('date')].copy() if len(daily) else daily
    assembled['metrics_by_date'] = daily
    assembled['pooled_metrics'] = aggregate_static_metrics(daily)
    paired = assembled['paired_date_losses']
    if len(paired):
        paired = paired[paired.day.ne('all')].copy()
        grouped = paired.groupby(['family', 'contrast', 'baseline_model', 'enhanced_model'], sort=True)
        rows = []
        for keys, group in grouped:
            means = group[['mse_baseline', 'mse_enhanced', 'delta_mse', 'mae_baseline', 'mae_enhanced', 'delta_mae']].mean()
            rows.append(dict(zip(['family', 'contrast', 'baseline_model', 'enhanced_model'], keys),
                **means.to_dict(), dates=len(group), states=int(group.states.sum()),
                dates_enhanced_lower_mse=int((group.delta_mse < 0).sum())))
        assembled['pooled_paired_losses'] = pd.DataFrame(rows)
    else:
        assembled['pooled_paired_losses'] = pd.DataFrame()
    assembled['fold_manifest'] = fold_audit
    assembled['test_states'] = pd.concat(tested_frames, ignore_index=True) if tested_frames else pd.DataFrame()
    parameters = dict(version=VERSION, config=asdict(cfg), model_config=asdict(mc),
        status='evaluated' if folds else 'quality_only', original_quality_rules_changed=False,
        source_dates=sorted(states.day.astype(str).unique()), folds=[dict(fold_id=f, **s) for f, s in folds],
        loss_weighting='equal test date, equal state within date, equal positive size; squared losses pooled before square root',
        input_independence='conditional on common validation-selected capacity across all seven unchanged arms',
        scope='expanded development evaluation of current displayed costs; not future prediction, acquisition savings, causal impact or profitability',
        test_state_count=len(seen), untouched_final_test=False, broker_contacted=False, orders_submitted=False)
    return dict(status=parameters['status'], tables=assembled, models=models,
        prediction_arrays=prediction_arrays, parameters=parameters, dataset_audit=data.get('audit', {}))


def run_all_date_static_cost(frames, config=None, model_config=None, progress=None):
    cfg = (config or AblationConfig()).validate()
    data = build_cost_dataset(frames, selected_dates=cfg.selected_dates,
        start_time_ny=cfg.start_time_ny, end_time_ny=cfg.end_time_ny)
    return run_static_dataset(data, cfg, model_config, progress)
