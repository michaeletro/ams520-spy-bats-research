"""Matched explicit-slope input ablation for fixed-target purchasing research.

This module reuses the frozen source qualification and exact delayed-quote
ledger.  It does not contact a broker or alter a completed acquisition study.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from decimal import Decimal
import itertools
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from . import portfolio_acquisition as base
from .cost_curve_models import _day_weights
from .python_data import DataError

VERSION = 'matched-explicit-slope-purchasing-ablation-v1'
REMOVED_SLOPE_FEATURES = (
    'ask_linear_slope_bps', 'bid_linear_slope_bps',
    'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000',
    'slope_asymmetry')
FEATURE_ARMS = {
    'without_slope': tuple(c for c in base.INPUT_FEATURES if c not in REMOVED_SLOPE_FEATURES),
    'with_slope': tuple(base.INPUT_FEATURES)}
POLICY_COMPONENTS = {
    'fastest_feasible': ('fastest_feasible', None, None),
    'twap': ('twap', None, None),
    'L_only_without_slope': ('future_L_only', 'without_slope', None),
    'L_only_with_slope': ('future_L_only', 'with_slope', None),
    'power_without_slope': ('future_power', 'without_slope', 'without_slope'),
    'power_with_slope': ('future_power', 'with_slope', 'with_slope'),
    'flex_without_slope': ('future_flex', 'without_slope', 'without_slope'),
    'flex_with_slope': ('future_flex', 'with_slope', 'with_slope'),
    'power_curve_only': ('future_power', 'without_slope', 'with_slope'),
    'flex_curve_only': ('future_flex', 'without_slope', 'with_slope')}
POLICIES = tuple(POLICY_COMPONENTS)
CONTRASTS = (
    ('L_only_with_slope', 'L_only_without_slope'),
    ('power_with_slope', 'power_without_slope'),
    ('flex_with_slope', 'flex_without_slope'),
    ('power_curve_only', 'power_without_slope'),
    ('flex_curve_only', 'flex_without_slope'),
    *((p, ref) for p in POLICIES if p not in ('fastest_feasible', 'twap')
      for ref in ('twap', 'fastest_feasible')),
    ('fastest_feasible', 'twap'),
    ('flex_with_slope', 'power_with_slope'),
    ('flex_without_slope', 'power_without_slope'))
MAX_TARGETS = 8
MAX_CASES = 20000


def feature_manifest():
    return dict(
        arms={k: list(v) for k, v in FEATURE_ARMS.items()},
        removed_explicit_inputs=list(REMOVED_SLOPE_FEATURES),
        regime_inputs_used=False,
        scope='incremental explicit slope features conditional on other current book geometry/cost/history',
        retained_overlapping_information='current_target_bps, spread/depth, concentration and curvature remain in both arms',
        feature_scaling='TRAIN-only per-arm/component mean and standard deviation, no clipping or imputation',
        L_design='current inputs x, known horizon fraction h, and causal x*h interactions',
        E_design='current inputs x and known horizon fraction h; trees learn interactions natively',
        removed_L_interactions=[c + '*known_horizon_fraction' for c in REMOVED_SLOPE_FEATURES])


def _validate_feature_arms():
    no = FEATURE_ARMS['without_slope']; yes = FEATURE_ARMS['with_slope']
    if (set(yes) - set(no) != set(REMOVED_SLOPE_FEATURES)
            or any('slope' in c or 'regime' in c for c in no)
            or len(set(yes)) != len(yes) or len(set(no)) != len(no)):
        raise DataError('Explicit-slope ablation input manifest is inconsistent')


def _raw(features, columns, horizons, forecast_seconds):
    current = base._numeric(features, columns)
    return np.column_stack([np.repeat(current, len(horizons), axis=0),
        np.tile(np.asarray(horizons, float) / forecast_seconds, len(features))])


def _L_design(surface_raw):
    """State-dependent horizon response; no realized future state is an input."""
    return np.column_stack([surface_raw, surface_raw[:, :-1] * surface_raw[:, -1, None]])


def _L_names(columns):
    return list(columns) + ['known_horizon_fraction'] + [c + '*known_horizon_fraction' for c in columns]


def _best_ask_score(labels, true, predicted):
    if not np.isfinite(predicted).all() or np.any(predicted <= -10000):
        raise DataError('Ablation forecast implies invalid future best ASK')
    table = pd.DataFrame(dict(day=labels.day.to_numpy(),
        origin=labels.origin_grid_id.to_numpy(), squared_error=(predicted - true) ** 2))
    value = float(table.groupby(['day', 'origin']).squared_error.mean().groupby('day').mean().mean())
    if not math.isfinite(value):
        raise DataError('Ablation validation loss must be finite')
    return value


def _fit_excess(z, response, weights, family, setting, model_config):
    estimator = HistGradientBoostingRegressor(
        max_iter=setting[0], max_leaf_nodes=setting[1],
        l2_regularization=float(setting[2]), min_samples_leaf=model_config.min_samples_leaf,
        early_stopping=False, random_state=model_config.seed,
        monotonic_cst=None if family == 'power' else [1] + [0] * (z.shape[1] - 1))
    estimator.fit(z, response, sample_weight=weights)
    return estimator


def fit_slope_pair(data, config=None, model_config=None, progress=None):
    """Select one common setting per component using BOTH validation arms.

    Coefficients, scaler and trees use TRAIN labels only.  The common selected
    capacity makes the ablation conditional on that frozen capacity choice.
    No test labels or policy outcomes select a setting.
    """
    _validate_feature_arms()
    cfg = (config or base.AcquisitionConfig()).validate()
    mc = (model_config or base.AcquisitionModelConfig()).validate()
    if ('config' not in data or data['config'].quantity != cfg.quantity
            or data['config'].forecast_seconds != cfg.forecast_seconds):
        raise DataError('Ablation labels cannot be rescaled to another target/horizon')
    labels = data['label_rows']; inputs = data['forecast_inputs']; u = np.asarray(data['u'], float)
    train = np.flatnonzero(labels.partition.eq('train'))
    validation = np.flatnonzero(labels.partition.eq('validation'))
    if not len(train) or not len(validation):
        raise DataError('Ablation requires earlier TRAIN and validation labels')
    for partition, minimum in [('train', mc.min_train_origins),
            ('validation', mc.min_validation_origins), ('development_holdout', mc.min_test_origins)]:
        if labels.loc[labels.partition.eq(partition), 'origin_grid_id'].nunique() < minimum:
            raise DataError('Ablation fold does not meet original minimum ' + partition + ' origins')
    weights = _day_weights(labels.iloc[train].day)
    arms = {}; designs = {}; L_designs = {}; candidates = []
    for arm, columns in FEATURE_ARMS.items():
        raw = base._numeric(inputs, list(columns) + ['horizon_seconds'])
        raw[:, -1] /= cfg.forecast_seconds
        mean = raw[train].mean(axis=0); span = raw[train].std(axis=0)
        span = np.where(span > 1e-12, span, 1.)
        designs[arm] = (raw - mean) / span
        L_raw = _L_design(raw)
        L_mean = L_raw[train].mean(axis=0); L_span = L_raw[train].std(axis=0)
        L_span = np.where(L_span > 1e-12, L_span, 1.)
        L_designs[arm] = (L_raw - L_mean) / L_span
        arms[arm] = dict(feature_names=list(columns), scaler_mean=mean, scaler_span=span,
            training_feature_min=raw[train].min(axis=0), training_feature_max=raw[train].max(axis=0),
            design_feature_names=_L_names(columns), L_design_feature_names=_L_names(columns),
            L_scaler_mean=L_mean, L_scaler_span=L_span,
            L_training_feature_min=L_raw[train].min(axis=0), L_training_feature_max=L_raw[train].max(axis=0),
            E_models={})
    with threadpool_limits(limits=mc.threads):
        ridge_candidates = []
        for alpha in mc.ridge_penalties:
            fitted = {}; scores = []
            for arm in FEATURE_ARMS:
                z = L_designs[arm]
                model = Ridge(alpha=float(alpha), fit_intercept=True).fit(
                    z[train], data['L'][train], sample_weight=weights)
                loss = _best_ask_score(labels.iloc[validation], data['L'][validation], model.predict(z[validation]))
                row = dict(component='L_ridge', arm=arm, candidate='alpha=' + str(alpha),
                    validation_mse_bps2=loss, selected=False)
                candidates.append(row); scores.append(loss); fitted[arm] = model
            ridge_candidates.append((float(np.mean(scores)), float(alpha), fitted))
        _, alpha, L_models = min(ridge_candidates, key=lambda x: (x[0], x[1]))
        for row in candidates:
            row['selected'] = row['candidate'] == 'alpha=' + str(alpha)
        for arm in FEATURE_ARMS:
            arms[arm]['L_model'] = L_models[arm]
        validation_L = {arm: L_models[arm].predict(L_designs[arm][validation]) for arm in FEATURE_ARMS}
        selected_settings = {}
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
                        x = np.column_stack([np.tile(middle, len(train)),
                            np.repeat(z[train], len(middle), axis=0)])
                        marginal = np.diff(data['E'][train], axis=1) / np.diff(u)[None, :]
                        if np.any(marginal < -1e-8):
                            raise DataError('Ablation excess labels lost convexity')
                        prepared[arm] = (x, np.log1p(np.maximum(0., marginal)).ravel(),
                            np.repeat(weights / len(middle), len(middle)))
                for setting in mc.boosting_candidates:
                    serial += 1; models = {}; score = []; rows = []
                    if progress:
                        progress(dict(phase='fit_paired_slope_candidate', family=family,
                            exponent=exponent, boosting=list(setting), quantity=cfg.quantity))
                    for arm in FEATURE_ARMS:
                        x, response, fit_weights = prepared[arm]
                        estimator = _fit_excess(x, response, fit_weights, family, setting, mc)
                        model = dict(kind=family, estimator=estimator,
                            exponent=float(exponent) if exponent is not None else None)
                        prediction = base._excess(model, designs[arm][validation], u)
                        metric = base._forecast_score(labels.iloc[validation], data['L'][validation],
                            data['E'][validation], validation_L[arm], prediction, u)
                        if not all(math.isfinite(v) for v in metric.values()):
                            raise DataError('Ablation validation cost loss is not finite')
                        row = dict(component=family, arm=arm,
                            candidate=('p=' + str(exponent) + ';' if exponent is not None else '') + 'boost=' + str(setting),
                            validation_mse_bps2=metric['mse'], selected=False)
                        rows.append(row); candidates.append(row); score.append(metric['mse']); models[arm] = model
                    mean_loss = float(np.mean(score))
                    if best is None or (mean_loss, serial) < best[:2]:
                        best = (mean_loss, serial, models, rows, setting, exponent)
            loss, _, models, rows, setting, exponent = best
            for row in rows:
                row['selected'] = True
            for arm in FEATURE_ARMS:
                arms[arm]['E_models'][family] = models[arm]
            selected_settings[family] = dict(exponent=float(exponent) if exponent is not None else None,
                boosting=list(setting),mean_paired_validation_mse_bps2=loss)
    cutoff = max(labels.loc[labels.partition.isin(['train', 'validation']), 'label_us'].map(int))
    return dict(quantity=float(cfg.quantity), forecast_seconds=cfg.forecast_seconds, u=u.copy(),
        config=cfg, model_config=mc, arms=arms, candidate_scores=pd.DataFrame(candidates),
        metadata=dict(version=VERSION, quantity=float(cfg.quantity), feature_manifest=feature_manifest(),
            availability_label_us=str(cutoff), ridge_alpha=alpha, selected_settings=selected_settings,
            splits=data['splits'], test_labels_used_for_fitting_or_selection=False, early_stopping=False,
            paired_capacity_selection='mean of the two arms validation losses; common alpha/exponent/boost setting within component',
            fitting='TRAIN coefficients/scalers/trees only; equal date and origin-horizon loss mass',
            expanded_marginal_weights='each origin-horizon mass divided equally across twenty intervals',
            no_slope_claim='conditional on common selected capacities; retained geometry/current-target cost overlaps slope information',
            versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=base.sklearn.__version__),
            quantity_specific_fit=True,
            L_design='TRAIN-standardized [x,h,x*h], h=known_horizon/declared_horizon; slope removal includes its interactions',
            L_specification_reason='prespecified mathematical correction: state-horizon interactions allow state-dependent timing; additive state effects would cancel at fixed quantity',
            L_specification_set_before_policy_outcomes=True,
            E_design='TRAIN-standardized [x,h]; common bounded tree candidate grids with native state-horizon interactions',
            counterfactual='delayed displayed quotes with persistent net-visible ledger; no observed real fills or identified own impact'))


def predict_slope_pair(fitted, features, horizons=None):
    horizons = list(range(1, fitted['forecast_seconds'] + 1)) if horizons is None else list(horizons)
    if (not horizons or len(set(horizons)) != len(horizons)
            or any(type(h) is not int or not 1 <= h <= fitted['forecast_seconds'] for h in horizons)):
        raise DataError('Choose distinct supported ablation forecast horizons')
    if len(features) * len(horizons) * len(fitted['u']) > 1_000_000:
        raise DataError('Ablation forecast request exceeds its bound')
    result = dict(u=fitted['u'].copy(), quantity=fitted['quantity'], arms={})
    shape = (len(features), len(horizons))
    with threadpool_limits(limits=fitted['model_config'].threads):
        for arm, model in fitted['arms'].items():
            raw = _raw(features, model['feature_names'], horizons, fitted['forecast_seconds'])
            z = (raw - model['scaler_mean']) / model['scaler_span']
            L_raw = _L_design(raw)
            L_z = (L_raw - model['L_scaler_mean']) / model['L_scaler_span']
            L = model['L_model'].predict(L_z)
            if not np.isfinite(L).all() or np.any(L <= -10000):
                raise DataError('Ablation prediction implies invalid best ASK')
            outside = np.any((raw < model['training_feature_min'] - 1e-12)
                | (raw > model['training_feature_max'] + 1e-12), axis=1)
            L_outside = np.any((L_raw < model['L_training_feature_min'] - 1e-12)
                | (L_raw > model['L_training_feature_max'] + 1e-12), axis=1)
            result['arms'][arm] = dict(L=L.reshape(shape),
                powerE=base._excess(model['E_models']['power'], z, fitted['u']).reshape(*shape, len(fitted['u'])),
                flexE=base._excess(model['E_models']['flex'], z, fitted['u']).reshape(*shape, len(fitted['u'])),
                outside_training_range=(outside | L_outside).reshape(shape),
                outside_L_training_range=L_outside.reshape(shape),
                outside_E_training_range=outside.reshape(shape))
    return result


def chronological_folds(data, model_config=None):
    """Expanding earlier TRAIN dates, preceding validation date, later test day.

    All original minimum origin counts and nonoverlapping information windows
    apply. Earlier dates without enough past data remain training/selection
    diagnostics; they never become out-of-sample by using a future model.
    """
    mc = (model_config or base.AcquisitionModelConfig()).validate()
    origins = data['origins']; days = sorted(origins.day.unique()); folds = []; audit = []
    for index in range(2, len(days)):
        split = dict(train=days[:index-1], validation=[days[index-1]],
            development_holdout=[days[index]])
        counts = {part: int(origins.day.isin(part_days).sum()) for part, part_days in split.items()}
        reason = None
        for part, minimum in [('train', mc.min_train_origins),
                ('validation', mc.min_validation_origins), ('development_holdout', mc.min_test_origins)]:
            if counts[part] < minimum:
                reason = 'insufficient_' + part + '_origins'; break
        for earlier, later in [('train', 'validation'), ('validation', 'development_holdout')]:
            a = origins[origins.day.isin(split[earlier])]
            b = origins[origins.day.isin(split[later])]
            if len(a) and len(b) and max(a.label_us.map(int)) >= min(b.feature_start_us.map(int)):
                raise DataError('Ablation fold information windows overlap')
        fold_id = 'test-' + str(days[index])
        audit.append(dict(fold_id=fold_id, test_day=days[index], train_days=','.join(split['train']),
            validation_days=','.join(split['validation']), train_origins=counts['train'],
            validation_origins=counts['validation'], test_origins=counts['development_holdout'],
            status='eligible' if reason is None else 'not_evaluated', reason=reason or ''))
        if reason is None:
            folds.append((fold_id, split))
    return folds, pd.DataFrame(audit)


def _fold_data(data, split):
    mapping = {day: part for part, days in split.items() for day in days}
    result = dict(data, splits=split)
    for name in ('origins', 'label_rows', 'features'):
        result[name] = data[name].copy()
        result[name]['partition'] = result[name].day.map(mapping).fillna('not_in_fold')
    return result


def _slope_calibration(features, training_days):
    values = features.loc[features.day.isin(training_days), 'ask_slope_quantity_bps_per_1000'].to_numpy(float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise DataError('Training slope diagnostics require finite earlier features')
    low, high = map(float, np.quantile(values, [1/3, 2/3]))
    return dict(variable='ask_slope_quantity_bps_per_1000', low_cut=low, high_cut=high,
        status='distinct_training_terciles' if low < high else 'no_distinct_training_terciles',
        scope='descriptive evaluation strata only; never included in either predictor arm',
        fitted_on='all causal feature rows on TRAIN dates only')


def _regime(value, calibration):
    if calibration['status'] != 'distinct_training_terciles':
        return 'unseparated_training_slope'
    return 'low' if value <= calibration['low_cut'] else 'high' if value >= calibration['high_cut'] else 'middle'


def _forecast_tables(data, fitted):
    use = data['origins'].partition.isin(['train', 'validation', 'development_holdout'])
    origins = data['origins'].loc[use]
    current = data['features'].set_index('grid_id').loc[origins.grid_id].reset_index()
    predicted = predict_slope_pair(fitted, current)
    mask = data['label_rows'].partition.isin(['train', 'validation', 'development_holdout']).to_numpy()
    labels = data['label_rows'].loc[mask].reset_index(drop=True)
    trueL = data['L'][mask]; trueE = data['E'][mask]; u = data['u']; width = len(u)
    no = predicted['arms']['without_slope']; yes = predicted['arms']['with_slope']
    flat = {arm: dict(L=values['L'].ravel(), powerE=values['powerE'].reshape(-1, width),
        flexE=values['flexE'].reshape(-1, width), outside=values['outside_training_range'].ravel(),
        L_outside=values['outside_L_training_range'].ravel(), E_outside=values['outside_E_training_range'].ravel())
        for arm, values in predicted['arms'].items()}
    if len(flat['without_slope']['L']) != len(labels):
        raise DataError('Ablation origin-horizon prediction identities lost alignment')
    prediction = labels.loc[labels.index.repeat(width-1)].reset_index(drop=True).copy()
    prediction['size_fraction'] = np.tile(u[1:], len(labels))
    prediction['reported_quantity'] = prediction.size_fraction * fitted['quantity']
    prediction['true_E'] = trueE[:, 1:].ravel()
    prediction['true_average_cost_bps'] = np.repeat(trueL, width-1) + prediction.true_E / prediction.size_fraction
    for arm, values in flat.items():
        prediction['predicted_L_' + arm + '_bps'] = np.repeat(values['L'], width-1)
        prediction['power_E_' + arm] = values['powerE'][:, 1:].ravel()
        prediction['flex_E_' + arm] = values['flexE'][:, 1:].ravel()
        prediction['outside_training_range_' + arm] = np.repeat(values['outside'], width-1)
        prediction['outside_L_training_range_' + arm] = np.repeat(values['L_outside'], width-1)
        prediction['outside_E_training_range_' + arm] = np.repeat(values['E_outside'], width-1)
    metrics = []
    for policy, (engine_policy, L_arm, E_arm) in POLICY_COMPONENTS.items():
        if L_arm is None:
            continue
        L = flat[L_arm]['L']
        E = np.zeros_like(trueE) if E_arm is None else flat[E_arm]['powerE' if engine_policy == 'future_power' else 'flexE']
        prediction[policy + '_average_cost_bps'] = np.repeat(L, width-1) + E[:, 1:].ravel() / prediction.size_fraction
        for partition in ('train', 'validation', 'development_holdout'):
            for day in ['all', *sorted(labels.loc[labels.partition.eq(partition), 'day'].unique())]:
                idx = np.flatnonzero((labels.partition.eq(partition)
                    & (True if day == 'all' else labels.day.eq(day))).to_numpy())
                if not len(idx):
                    continue
                score = base._forecast_score(labels.iloc[idx], trueL[idx], trueE[idx], L[idx], E[idx], u)
                metrics.append(dict(partition=partition, policy=policy, day=day,
                    origins=labels.iloc[idx].origin_grid_id.nunique(), horizon_rows=len(idx),
                    positive_size_points=width-1, rmse_average_cost_bps=math.sqrt(score['mse']),
                    mae_average_cost_bps=score['mae'], bias_average_cost_bps=score['bias'],
                    outside_training_range_horizon_rows=int((flat[L_arm]['L_outside'][idx]
                        | (flat[E_arm]['E_outside'][idx] if E_arm else False)).sum())))
    return pd.DataFrame(metrics), prediction


def _decorate(table, target_quantity, fold_id):
    result = table.copy()
    if 'target_quantity' not in result:
        result.insert(0, 'target_quantity', float(target_quantity))
    if 'fold_id' not in result:
        result.insert(0, 'fold_id', fold_id)
    return result


def _concat(tables):
    nonempty = [table for table in tables if isinstance(table, pd.DataFrame) and len(table)]
    return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()


def summarize_matched_programs(programs):
    """Preserve every policy case; compare costs on ALL TEN complete targets."""
    if programs.empty:
        return {name: pd.DataFrame() for name in ('policy_summary', 'completion_summary',
            'matched_pair_summary', 'program_pairs', 'regime_summary')}
    identity = ['target_quantity', 'fold_id', 'partition', 'risk_bps', 'fee_per_child', 'program_id']
    if programs.duplicated(identity + ['policy']).any():
        raise DataError('Ablation purchase cases must have unique identities')
    summary = []; pair_summary = []; pairs = []; regimes = []
    grouping = ['target_quantity', 'fold_id', 'partition', 'risk_bps', 'fee_per_child']
    for group_key, group in programs.groupby(grouping, sort=True):
        common_fields = dict(zip(grouping, group_key))
        ids = []
        for pid, cases in group.groupby('program_id', sort=True):
            if set(cases.policy) != set(POLICIES) or len(cases) != len(POLICIES):
                raise DataError('Ablation policies must share every purchasing opportunity')
            for name in ('target_quantity', 'arrival_midpoint', 'terminal_midpoint', 'research_cash_budget'):
                if cases[name].nunique() != 1:
                    raise DataError('Ablation policy target or market anchor differs')
            complete = bool(cases.completed.all())
            if complete and any(Decimal(str(q)) != 0 for q in cases.remaining_quantity_exact):
                raise DataError('An ablation completed target retains an exact obligation')
            if complete:
                ids.append(str(pid))
            indexed = cases.set_index('policy')
            for policy, reference in CONTRASTS:
                a, b = indexed.loc[policy], indexed.loc[reference]
                pairs.append(dict(common_fields, program_id=str(pid), day=a.day,
                    slope_regime=a.initial_slope_regime, policy=policy, reference_policy=reference,
                    all_ten_completed=complete,
                    delta_shortfall_bps=float(a.executed_shortfall_bps-b.executed_shortfall_bps) if complete else np.nan,
                    delta_research_spent=float(a.research_cash_spent-b.research_cash_spent) if complete else np.nan,
                    delta_terminal_wealth=float(a.terminal_marked_wealth-b.terminal_marked_wealth) if complete else np.nan,
                    candidate_remaining_quantity=float(a.remaining_quantity),
                    reference_remaining_quantity=float(b.remaining_quantity)))
        common = group[group.program_id.astype(str).isin(ids)]
        for policy, cases in group.groupby('policy', sort=True):
            conditional = common[common.policy.eq(policy)]
            means = cases.groupby('day')[['executed_shortfall_bps', 'marked_shortfall_bps']].mean().mean()
            row = dict(common_fields, policy=policy, programs=len(cases), completed_programs=int(cases.completed.sum()),
                program_completion_rate=float(cases.completed.mean()), total_remaining_quantity=float(cases.remaining_quantity.sum()),
                common_completed_programs=len(ids), common_completed_days=int(common.day.nunique()),
                mean_executed_shortfall_bps=float(means.executed_shortfall_bps),
                mean_marked_shortfall_bps=float(means.marked_shortfall_bps),
                mean_completed_cost_bps=float(conditional.groupby('day').executed_shortfall_bps.mean().mean()) if len(conditional) else np.nan,
                positive_walking_programs=int(cases.positive_walking_children.gt(0).sum()),
                mean_positive_walking_children=float(cases.positive_walking_children.mean()),
                mean_walking_bps=float(cases.groupby('day').walking_bps.mean().mean()),
                mean_positive_proxy_children=float(cases.positive_proxy_children.mean()),
                planning_fallbacks=int(cases.planning_fallbacks.sum()),
                cost_scope='unconditional costs descriptive; equal-target comparison uses all-ten-completed cohort only')
            summary.append(row)
            for regime, reg in cases.groupby('initial_slope_regime', sort=True):
                joined = conditional[conditional.initial_slope_regime.eq(regime)]
                regimes.append(dict(common_fields, policy=policy, slope_regime=regime,
                    programs=len(reg), completed_programs=int(reg.completed.sum()),
                    common_completed_programs=len(joined),
                    mean_completed_cost_bps=float(joined.groupby('day').executed_shortfall_bps.mean().mean()) if len(joined) else np.nan,
                    total_remaining_quantity=float(reg.remaining_quantity.sum())))
        for policy, reference in CONTRASTS:
            a = common[common.policy.eq(policy)].set_index('program_id')
            b = common[common.policy.eq(reference)].set_index('program_id').reindex(a.index)
            differences = pd.DataFrame(dict(day=a.day, delta=a.executed_shortfall_bps-b.executed_shortfall_bps))
            pair_summary.append(dict(common_fields, policy=policy, reference_policy=reference,
                programs_total=group.program_id.nunique(), common_completed_programs=len(ids),
                common_completed_days=int(common.day.nunique()),
                common_completed_program_ids_json=__import__('json').dumps(sorted(ids)),
                mean_delta_shortfall_bps=float(differences.groupby('day').delta.mean().mean()) if len(ids) else np.nan,
                status='matched_all_ten_complete' if len(ids) else 'unavailable_no_jointly_completed_targets'))
    policy_summary = pd.DataFrame(summary)
    return dict(policy_summary=policy_summary,
        completion_summary=policy_summary.drop(columns=['mean_executed_shortfall_bps', 'mean_marked_shortfall_bps',
            'mean_completed_cost_bps', 'mean_walking_bps', 'cost_scope']),
        matched_pair_summary=pd.DataFrame(pair_summary), program_pairs=pd.DataFrame(pairs),
        regime_summary=pd.DataFrame(regimes))


def run_purchase_slope_ablation(frames, targets=(100., 150., 200., 225., 250.),
        base_config=None, model_config=None, primary_quantity=None, progress=None):
    """Run one prespecified target grid, with all strict source days retained.

    A quantity-specific fit is required for each target. All target policies
    receive identical windows. Unsupported targets retain explicit gate rows.
    """
    cfg0 = (base_config or base.AcquisitionConfig(risk_bps=(0.,), fee_scenarios=(0., .01))).validate()
    mc = (model_config or base.AcquisitionModelConfig()).validate()
    if type(targets) is not tuple or not 1 <= len(targets) <= MAX_TARGETS:
        raise DataError('Use a bounded immutable declared acquisition target list')
    quantities = tuple(base._number(q, 'ablation target quantity', True) for q in targets)
    if len(set(quantities)) != len(quantities):
        raise DataError('Acquisition ablation target quantities must be distinct')
    primary_quantity = quantities[0] if primary_quantity is None else base._number(primary_quantity, 'primary target', True)
    if primary_quantity not in quantities:
        raise DataError('The primary acquisition quantity must be declared before evaluation')
    target_objects = {}; target_audit = []; tables = {name: [] for name in (
        'day_coverage', 'fold_manifest', 'forecast_candidate_scores', 'forecast_metrics',
        'forecast_predictions', 'program_cohort', 'program_windows', 'causal_features',
        'forecast_origins', 'future_label_rows', 'forecast_inputs', 'decisions', 'fills', 'programs')}
    total_cases = 0
    for quantity in quantities:
        cfg = replace(cfg0, quantity=quantity).validate()
        key = format(quantity, 'g'); objects = dict(config=cfg, folds={})
        target_objects[key] = objects
        child_bound = cfg.max_child_quantity * cfg.deadline_seconds / cfg.latency_steps
        initial_audit = dict(target_quantity=quantity, primary_target=quantity == primary_quantity,
            deadline_seconds=cfg.deadline_seconds, child_cap=cfg.max_child_quantity,
            child_only_max_quantity=child_bound, scheduling_slack_child_bound=child_bound-quantity,
            forced_schedule_boundary=quantity == child_bound)
        if quantity > child_bound:
            target_audit.append(dict(initial_audit, status='not_evaluated',
                reason='target_exceeds_declared_deadline_child_bound', forecast_origins=0, programs=0, folds=0))
            continue
        if progress:
            progress(dict(phase='build_strict_quantity_specific_ablation_data', quantity=quantity))
        try:
            data = base.build_acquisition_dataset(frames, cfg, mc)
        except DataError as error:
            reason = str(error)
            known_gate = reason.startswith('Future acquisition forecast gate:') or reason in (
                'No causal history-qualified acquisition features', 'No complete strict future acquisition surfaces')
            if not known_gate:
                raise
            target_audit.append(dict(initial_audit, status='not_evaluated', reason=reason,
                forecast_origins=0, programs=0, folds=0))
            continue
        objects['dataset'] = data
        folds, fold_manifest = chronological_folds(data, mc)
        tables['fold_manifest'].append(_decorate(fold_manifest, quantity, 'all'))
        frame = data['frame']; coverage = []
        for day, clock_rows in frame.groupby('day', sort=True):
            roles = sorted({part for _, split in folds for part, days in split.items() if day in days})
            n_origins = int(data['origins'].day.eq(day).sum())
            coverage.append(dict(day=day, clock_rows=len(clock_rows),
                selected_clock_rows=int(clock_rows._selected.sum()),
                selected_qualified_rows=int((clock_rows._selected & clock_rows._valid).sum()),
                selected_invalid_rows=int((clock_rows._selected & ~clock_rows._valid).sum()),
                causal_feature_rows=int(data['features'].day.eq(day).sum()), forecast_origins=n_origins,
                complete_programs=sum(rows[0]['day'] == day for _, _, rows in data['program_rows']),
                fold_roles=','.join(roles),
                reason='' if roles else 'no_eligible_exact_history_plus_future_window' if not n_origins else 'no_chronologically_qualified_fold'))
        tables['day_coverage'].append(_decorate(pd.DataFrame(coverage), quantity, 'all'))
        target_audit.append(dict(initial_audit, status='evaluated' if folds else 'not_evaluated',
            reason='' if folds else 'no_forward_fold_passes_original_origin_minima',
            forecast_origins=len(data['origins']), programs=len(data['program_rows']), folds=len(folds)))
        for fold_id, split in folds:
            fold_data = _fold_data(data, split)
            if progress:
                progress(dict(phase='fit_paired_slope_fold', quantity=quantity, fold_id=fold_id, splits=split))
            fitted = fit_slope_pair(fold_data, cfg, mc, progress)
            calibration = _slope_calibration(fold_data['features'], split['train'])
            fitted['metadata']['slope_regime_calibration'] = calibration
            fitted['metadata']['fold_id'] = fold_id
            metrics, forecasts = _forecast_tables(fold_data, fitted)
            objects['folds'][fold_id] = dict(fitted=fitted, dataset=fold_data,
                forecast_metrics=metrics, forecast_predictions=forecasts)
            tables['forecast_candidate_scores'].append(_decorate(fitted['candidate_scores'], quantity, fold_id))
            tables['forecast_metrics'].append(_decorate(metrics, quantity, fold_id))
            tables['forecast_predictions'].append(_decorate(forecasts, quantity, fold_id))
            for name in ('features', 'origins', 'label_rows', 'forecast_inputs'):
                table_name = {'features': 'causal_features', 'origins': 'forecast_origins',
                    'label_rows': 'future_label_rows', 'forecast_inputs': 'forecast_inputs'}[name]
                table = fold_data[name].copy()
                if name == 'forecast_inputs':
                    for field in ('origin_grid_id', 'session_id', 'day', 'partition', 'origin_us', 'origin_ns', 'label_us', 'label_ns'):
                        if field not in table:
                            table[field] = fold_data['label_rows'][field].to_numpy()
                tables[table_name].append(_decorate(table, quantity, fold_id))
            features = fold_data['features']
            feature_lookup = {row['grid_id']: row for row in features.to_dict('records')}
            mapping = {day: part for part, days in split.items() for day in days}
            programs = [(pid, mapping[rows[0]['day']], rows) for pid, _, rows in data['program_rows'] if rows[0]['day'] in mapping]
            needed_grid_ids = {row['grid_id'] for _, _, rows in programs for row in rows}
            # Source qualification/exports retain ALL features. Controller
            # forecasts are needed only at released accepted-program rows;
            # scored forecast diagnostics still retain every eligible origin.
            controller_features = features.loc[features.grid_id.isin(needed_grid_ids)].copy()
            surfaces = predict_slope_pair(fitted, controller_features) if len(controller_features) else None
            forecast_lookups = {}
            for policy, (engine_policy, L_arm, E_arm) in POLICY_COMPONENTS.items():
                if L_arm is None:
                    continue
                if surfaces is None:
                    forecast_lookups[policy] = {}
                    continue
                L_values = surfaces['arms'][L_arm]
                E_values = surfaces['arms'][E_arm] if E_arm else L_values
                forecast_lookups[policy] = {row.grid_id: dict(L=L_values['L'][i],
                    powerE=E_values['powerE'][i], flexE=E_values['flexE'][i],
                    u=surfaces['u'], quantity=quantity) for i, row in enumerate(controller_features.itertuples(index=False))}
            cases = len(programs) * len(POLICIES) * len(cfg.risk_bps) * len(cfg.fee_scenarios)
            total_cases += cases
            if total_cases > MAX_CASES:
                raise DataError('Matched acquisition ablation exceeds its declared case bound')
            for pid, partition, rows in programs:
                first = feature_lookup[rows[0]['grid_id']]
                availability = base.verify_model_availability(fitted, first['feature_start_us'], partition)
                best_size = base.parse_ask_ladder(rows[0]['ask_ladder_json'])[0][1]
                common = dict(target_quantity=quantity, fold_id=fold_id, program_id=str(pid),
                    partition=partition, day=rows[0]['day'], session_id=rows[0]['session_id'],
                    episode_id=rows[0]['episode_id'], feature_start_us=first['feature_start_us'],
                    start_us=rows[0]['decision_us'], deadline_us=rows[-1]['decision_us'],
                    model_availability_status=availability,
                    initial_best_ask_size=float(best_size), initial_Q_to_best_ask_size=quantity/float(best_size),
                    initial_slope_regime=_regime(first['ask_slope_quantity_bps_per_1000'], calibration),
                    initial_ask_quantity_slope=first['ask_slope_quantity_bps_per_1000'],
                    forced_schedule_boundary=quantity == child_bound,
                    scheduling_slack_child_bound=child_bound-quantity)
                tables['program_cohort'].append(pd.DataFrame([common]))
                windows = pd.DataFrame([{**{field: row[field] for field in frames.columns},
                    'program_id': str(pid), 'partition': partition, 'program_grid_offset': offset}
                    for offset, row in enumerate(rows)])
                tables['program_windows'].append(_decorate(windows, quantity, fold_id))
                if progress:
                    progress(dict(phase='replay_slope_ablation_program', quantity=quantity,
                        fold_id=fold_id, program_id=pid, partition=partition))
                for risk, fee, policy in itertools.product(cfg.risk_bps, cfg.fee_scenarios, POLICIES):
                    engine_policy, L_arm, E_arm = POLICY_COMPONENTS[policy]
                    outcome, decisions, fills = base.simulate_acquisition_program(rows,
                        engine_policy, cfg, feature_lookup, forecast_lookups.get(policy),
                        pid, partition, risk, fee)
                    outcome.update(common, policy=policy, engine_policy=engine_policy,
                        L_feature_arm=L_arm or 'none', E_feature_arm=E_arm or 'none',
                        positive_walking_children=sum(fill['walking_notional'] > 0 for fill in fills),
                        children_with_positive_quantity=sum(fill['filled_quantity'] > 0 for fill in fills))
                    tables['programs'].append(pd.DataFrame([outcome]))
                    for name, records in [('decisions', decisions), ('fills', fills)]:
                        table = pd.DataFrame(records)
                        table['policy'] = policy; table['engine_policy'] = engine_policy
                        if name == 'fills':
                            table['positive_walking_cost'] = table.walking_notional.gt(0) if len(table) else pd.Series(dtype=bool)
                        tables[name].append(_decorate(table, quantity, fold_id))
    assembled = {name: _concat(parts) for name, parts in tables.items()}
    assembled['target_audit'] = pd.DataFrame(target_audit)
    assembled.update(summarize_matched_programs(assembled['programs']))
    status = 'completed_matched_slope_acquisition_proxy_study' if len(assembled['programs']) else 'quality_only_no_eligible_target_fold'
    parameters = dict(version=VERSION, targets=list(quantities), primary_quantity=primary_quantity,
        base_config=asdict(cfg0), model_config=asdict(mc), feature_manifest=feature_manifest(),
        policies={name: dict(engine_policy=p[0], L_arm=p[1], E_arm=p[2]) for name, p in POLICY_COMPONENTS.items()},
        contrasts=[list(pair) for pair in CONTRASTS],
        total_policy_cases=len(assembled['programs']),
        qualification='frozen original full grid/source/contract/L10/raw/clock/epoch/generation/history/capacity rules',
        chronology='expanding earlier TRAIN dates, preceding validation date, later test day; original 30/10/10 origin minima',
        all_days='every original grid day is retained in coverage, including days without eligible temporal windows',
        prediction_scope='controller forecasts only on every accepted program gridID; diagnostic forecasts on all eligible origins; all source feature rows still audited/exported',
        capacity_selection='one common validation-selected component setting across both feature arms; no heldout or policy-outcome tuning',
        no_slope_scope='incremental explicit slope inputs conditional on retained geometry/current-cost features and frozen common settings',
        paired_cost_cohort='all ten policies complete exactly the same target; incomplete outcomes remain explicit',
        boundary_control='Q=childcap*slots has zero scheduling slack when every delayed cap/fill reaches childcap; ties there are structural',
        actual_quote_scoring='persistent price-keyed net-visible ledger, exact Decimal quantities/cash, later observed quotes',
        limitations='retrospective complete-window selection; explored development dates; feed units not certified shares; no real fills/own impact identified',
        no_test_selection=True, no_orders=True, no_broker_contact=True, original_quality_checks_changed=False)
    return dict(status=status, targets=target_objects, tables=assembled, parameters=parameters)
