"""Offline equal-target acquisition with zero expected best-ask movement.

Only excess displayed-book costs are learned.  The common best-ask component
is the CURRENT observed half-spread at every anticipated horizon.  All source,
prefix, latency, capacity and persistent visible-liquidity guards are reused.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from decimal import Decimal
import itertools
import math

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import portfolio_acquisition as base
from . import purchase_slope_ablation as ab
from . import future_price_forecast as fp
from .cost_curve_models import _day_weights
from .python_data import DataError
from .slope_strategy import NS

VERSION = 'zero-expected-price-movement-purchasing-v1'
DELTA_LAGS = (1, 5, 10)
FEATURE_ARMS = {
    'no_slopes': tuple(ab.FEATURE_ARMS['without_slope']),
    'slopes': tuple(ab.FEATURE_ARMS['with_slope']),
    'slope_changes': tuple(ab.FEATURE_ARMS['with_slope']) + tuple(
        f'delta_{name}_lag{lag}s' for lag in DELTA_LAGS for name in ab.REMOVED_SLOPE_FEATURES)}
POLICY_COMPONENTS = {
    'fastest_feasible': ('fastest_feasible', None, None),
    'twap': ('twap', None, None),
    'current_book_persistence': ('future_power', None, 'current_observed_ladder'),
    **{family + '_' + arm: ('future_' + family, arm, family)
       for family in ('power', 'flex') for arm in FEATURE_ARMS}}
POLICIES = tuple(POLICY_COMPONENTS)
CONTRASTS = tuple((p, 'twap') for p in POLICIES if p != 'twap') + tuple(
    (family + '_' + a, family + '_' + b)
    for family in ('power', 'flex')
    for a, b in [('slopes', 'no_slopes'), ('slope_changes', 'slopes'),
                 ('slope_changes', 'no_slopes')])


def feature_manifest():
    return dict(arms={arm: list(names) for arm, names in FEATURE_ARMS.items()},
        slope_change_lags_seconds=list(DELTA_LAGS),
        slope_change_definition='signed s(t)-s(t-lag) in original units; raw original ten-second prefix only',
        expected_price_change_bps=0., learned_price_models=0,
        common_price_surface='all horizons hold current observed best ASK fixed, retaining the current half-spread',
        no_slope_scope='incremental named slopes conditional on common market/history/current-cost/geometry inputs and common VAL capacity',
        regimes_in_predictors=False, transformations='TRAIN-only mean/population standard deviation, no clipping or missing-value imputation')


def _validate_config(config, model_config):
    cfg = config.validate(); mc = model_config.validate()
    if (cfg.history_seconds != 10 or cfg.forecast_seconds != 10 or cfg.deadline_seconds != 10
            or cfg.step_seconds != 1 or cfg.latency_steps != 1
            or cfg.max_child_quantity != 25. or cfg.max_depth_fraction != .05):
        raise DataError('Zero-price study must preserve the declared ten-second history/deadline and original latency/caps')
    if (mc.min_train_origins < 30 or mc.min_validation_origins < 10 or mc.min_test_origins < 10):
        raise DataError('Zero-price study cannot weaken the original 30/10/10 origin minima')
    if any('slope' in name or 'regime' in name for name in FEATURE_ARMS['no_slopes']):
        raise DataError('Slope information leaked into the no-slope predictor')
    return cfg, mc


def current_surface(row, quantity, u):
    """Observed current ask ladder only; no future depth is a decision input."""
    asks = base.parse_ask_ladder(row['ask_ladder_json'])
    q = float(quantity); u = np.asarray(u, float)
    if q <= 0 or len(asks) != 10 or sum((n for _, n in asks), Decimal(0)) < Decimal(str(q)):
        raise DataError('Current persistence reference requires qualified current full-target capacity')
    price = np.asarray([float(p) for p, _ in asks]); sizes = np.asarray([float(n) for _, n in asks])
    mid = float(row['midpoint'])
    taken = np.clip(q * u[None, :] - (np.cumsum(sizes) - sizes)[:, None], 0., sizes[:, None])
    E = (price - price[0]) @ taken / (mid * q) * 10000
    base._physical(E[None, :], u, np.zeros(1))
    L = 10000 * (price[0] / mid - 1)
    if not math.isfinite(L) or L <= 0:
        raise DataError('Current half-spread must be strictly positive')
    return float(L), E


def build_zero_price_dataset(frames, config=None, model_config=None):
    cfg, mc = _validate_config(config or base.AcquisitionConfig(quantity=200.),
                               model_config or base.AcquisitionModelConfig())
    data = base.build_acquisition_dataset(frames, cfg, mc)
    features = data['features'].copy()
    lookup = {(str(row['session_id']), int(row['decision_ns'])): row
              for row in data['frame'].to_dict('records')}
    identity = ['session_id', 'episode_id', 'day'] + [name for name in
        ('epoch', 'clock_epoch', 'clock_generation', 'generation', 'request_generation') if name in data['frame']]
    for index, feature in features.iterrows():
        now = int(feature.decision_ns); sid = str(feature.session_id)
        current = lookup[(sid, now)]
        current_slopes = fp._row_slopes(current)
        for name in ab.REMOVED_SLOPE_FEATURES:
            fp._close(float(feature[name]), current_slopes[name], name)
        for lag in DELTA_LAGS:
            past = lookup.get((sid, now - lag * NS))
            if past is None or any(str(current[name]) != str(past[name]) for name in identity):
                raise DataError('Slope-change prefix crosses a missing observation/source/clock context')
            previous = fp._row_slopes(past)
            for name in ab.REMOVED_SLOPE_FEATURES:
                features.loc[index, f'delta_{name}_lag{lag}s'] = current_slopes[name] - previous[name]
        L, _ = current_surface(current, cfg.quantity, data['u'])
        features.loc[index, 'zero_price_L_bps'] = L
        features.loc[index, 'feature_start_ns'] = str(now - cfg.history_seconds * NS)
    base._numeric(features, list(FEATURE_ARMS['slope_changes']) + ['zero_price_L_bps'])
    feature_lookup = features.set_index('grid_id')
    inputs = data['forecast_inputs'].copy()
    for name in [n for n in FEATURE_ARMS['slope_changes'] if n not in inputs] + ['zero_price_L_bps']:
        inputs[name] = data['label_rows'].origin_grid_id.map(feature_lookup[name]).to_numpy()
    data.update(features=features, forecast_inputs=inputs,
        zero_price_L=inputs.zero_price_L_bps.to_numpy(float),
        delta_inputs_are_original_prefix=True)
    return data


def fit_zero_cost_models(data, config=None, model_config=None, progress=None):
    cfg, mc = _validate_config(config or data['config'], model_config or base.AcquisitionModelConfig())
    if data['config'].quantity != cfg.quantity or data['config'].forecast_seconds != cfg.forecast_seconds:
        raise DataError('Zero-price quantity-specific cost labels cannot be rescaled')
    labels = data['label_rows']; inputs = data['forecast_inputs']; u = np.asarray(data['u'], float)
    train = np.flatnonzero(labels.partition.eq('train')); validation = np.flatnonzero(labels.partition.eq('validation'))
    for partition, minimum in [('train', mc.min_train_origins), ('validation', mc.min_validation_origins),
                               ('development_holdout', mc.min_test_origins)]:
        if labels.loc[labels.partition.eq(partition), 'origin_grid_id'].nunique() < minimum:
            raise DataError('Zero-price fold has insufficient ' + partition + ' origins')
    origins = data['origins']
    for earlier, later in [('train', 'validation'), ('validation', 'development_holdout')]:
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


def predict_zero_cost_surfaces(fitted, features, horizons=None):
    horizons = list(range(1, fitted['forecast_seconds'] + 1)) if horizons is None else list(horizons)
    if (not horizons or len(set(horizons)) != len(horizons)
            or any(type(h) is not int or not 1 <= h <= fitted['forecast_seconds'] for h in horizons)):
        raise DataError('Use distinct supported zero-price horizons')
    if len(features) * len(horizons) * len(fitted['u']) > 1_000_000:
        raise DataError('Zero-price prediction bound exceeded')
    L = np.repeat(base._numeric(features, ['zero_price_L_bps']), len(horizons), axis=1)
    shape = (len(features), len(horizons))
    result = dict(L=L, u=fitted['u'].copy(), quantity=fitted['quantity'], arms={})
    with threadpool_limits(limits=fitted['model_config'].threads):
        for arm, model in fitted['arms'].items():
            raw = ab._raw(features, model['feature_names'], horizons, fitted['forecast_seconds'])
            z = (raw - model['scaler_mean']) / model['scaler_span']
            outside = np.any((raw < model['training_feature_min'] - 1e-12)
                             | (raw > model['training_feature_max'] + 1e-12), axis=1)
            result['arms'][arm] = dict(L=L.copy(),
                powerE=base._excess(model['E_models']['power'], z, fitted['u']).reshape(*shape, len(fitted['u'])),
                flexE=base._excess(model['E_models']['flex'], z, fitted['u']).reshape(*shape, len(fitted['u'])),
                outside_training_range=outside.reshape(shape))
    return result


def waiting_exposures(rows, fills, outcome):
    """Exact native-clock integration; actual mapped UTC evidence is unchanged."""
    start = int(rows[0]['decision_ns']); Q = Decimal(outcome['target_quantity_exact'])
    indexed = {}; positive = []
    for fill in fills:
        q = Decimal(str(fill['filled_quantity'])); when = int(fill['fill_ns'])
        if q < 0 or not start <= when <= int(rows[-1]['decision_ns']):
            raise DataError('Waiting exposure includes an invalid fill')
        indexed[when] = indexed.get(when, Decimal(0)) + q
        if q > 0: positive.append((when, q))
    remaining = Q; linear = Decimal(0); square = Decimal(0); held = Decimal(0)
    for a, b in zip(rows, rows[1:]):
        when = int(a['decision_ns']); after = int(b['decision_ns'])
        if after - when != NS: raise DataError('Waiting exposure requires the original exact native grid')
        remaining -= indexed.get(when, Decimal(0))
        if not 0 <= remaining <= Q: raise DataError('Waiting exposure violated remaining inventory')
        dt = Decimal(after - when) / Decimal(NS)
        linear += remaining * dt; square += remaining * remaining * dt; held += (Q - remaining) * dt
    remaining -= indexed.get(int(rows[-1]['decision_ns']), Decimal(0))
    # Floats in the legacy fill table may lose only last-place Decimal detail;
    # the exact parent outcome remains authoritative for completion.
    if abs(remaining - Decimal(outcome['remaining_quantity_exact'])) > Decimal('1e-8'):
        raise DataError('Waiting exposure did not reconcile to the exact residual')
    executed = Q - Decimal(outcome['remaining_quantity_exact'])
    weighted = sum((q * Decimal(when - start) / Decimal(NS) for when, q in positive), Decimal(0))
    return dict(unfilled_quantity_seconds=float(linear), unfilled_squared_quantity_seconds=float(square),
        held_quantity_seconds=float(held), target_wait_area_seconds=float(linear / Q),
        fill_weighted_wait_seconds=float(weighted / executed) if executed > 0 else np.nan,
        completion_time_seconds=float(Decimal(max(t for t, _ in positive) - start) / Decimal(NS)) if outcome['completed'] else np.nan,
        first_fill_wait_seconds=float(Decimal(min(t for t, _ in positive) - start) / Decimal(NS)) if positive else np.nan,
        max_fill_wait_seconds=float(Decimal(max(t for t, _ in positive) - start) / Decimal(NS)) if positive else np.nan,
        waiting_clock='original exact monotonic ns within a qualified context',
        exposure_unit='feed_reported_quantity_seconds_not_certified_share_or_option_Greeks')


def _forecast_tables(data, fitted):
    origins = data['origins'].loc[data['origins'].partition.isin(['train', 'validation', 'development_holdout'])]
    features = data['features'].set_index('grid_id').loc[origins.grid_id].reset_index()
    predicted = predict_zero_cost_surfaces(fitted, features)
    mask = data['label_rows'].partition.isin(['train', 'validation', 'development_holdout']).to_numpy()
    labels = data['label_rows'].loc[mask].reset_index(drop=True)
    L = predicted['L'].ravel(); trueL = data['L'][mask]; trueE = data['E'][mask]; u = data['u']
    if len(L) != len(labels): raise DataError('Zero-price forecast origin/horizon identities lost alignment')
    prediction = labels.loc[labels.index.repeat(len(u) - 1)].reset_index(drop=True).copy()
    prediction['size_fraction'] = np.tile(u[1:], len(labels))
    prediction['reported_quantity'] = prediction.size_fraction * fitted['quantity']
    prediction['true_average_cost_bps'] = np.repeat(trueL, len(u) - 1) + trueE[:, 1:].ravel() / prediction.size_fraction
    prediction['zero_price_L_bps'] = np.repeat(L, len(u) - 1)
    metrics = []
    for arm, values in predicted['arms'].items():
        for family in ('power', 'flex'):
            policy = family + '_' + arm
            E = values['powerE' if family == 'power' else 'flexE'].reshape(-1, len(u))
            prediction[policy + '_average_cost_bps'] = np.repeat(L, len(u) - 1) + E[:, 1:].ravel() / prediction.size_fraction
            prediction[policy + '_outside_training_range'] = np.repeat(values['outside_training_range'].ravel(), len(u) - 1)
            for partition in ('train', 'validation', 'development_holdout'):
                for day in ['all', *sorted(labels.loc[labels.partition.eq(partition), 'day'].unique())]:
                    idx = np.flatnonzero((labels.partition.eq(partition) & (True if day == 'all' else labels.day.eq(day))).to_numpy())
                    if not len(idx): continue
                    score = base._forecast_score(labels.iloc[idx], trueL[idx], trueE[idx], L[idx], E[idx], u)
                    metrics.append(dict(partition=partition, policy=policy, day=day,
                        origins=labels.iloc[idx].origin_grid_id.nunique(), horizon_rows=len(idx),
                        rmse_average_cost_bps=math.sqrt(score['mse']), mae_average_cost_bps=score['mae'],
                        bias_average_cost_bps=score['bias'], expected_price_change_bps=0.))
    return pd.DataFrame(metrics), prediction


def summarize_zero_programs(programs):
    if programs.empty:
        return {name: pd.DataFrame() for name in ('policy_summary', 'completion_summary', 'program_pairs', 'matched_pair_summary', 'regime_summary')}
    grouping = ['target_quantity', 'fold_id', 'partition', 'risk_bps', 'fee_per_child']
    summaries = []; pairs = []; pair_summary = []; regimes = []
    for key, group in programs.groupby(grouping, sort=True):
        common = dict(zip(grouping, key)); accepted = []
        for pid, cases in group.groupby('program_id', sort=True):
            if len(cases) != len(POLICIES) or set(cases.policy) != set(POLICIES):
                raise DataError('All zero-price policies must receive exactly the same program opportunities')
            for field in ('target_quantity', 'arrival_midpoint', 'terminal_midpoint', 'research_cash_budget'):
                if cases[field].nunique() != 1: raise DataError('Zero-price models have unequal market anchors or obligations')
            complete = bool(cases.completed.all())
            if complete and any(Decimal(str(q)) != 0 for q in cases.remaining_quantity_exact):
                raise DataError('A completed zero-price program retained an obligation')
            if complete: accepted.append(str(pid))
            indexed = cases.set_index('policy')
            for policy, reference in CONTRASTS:
                a, b = indexed.loc[policy], indexed.loc[reference]
                pairs.append(dict(common, program_id=str(pid), day=a.day, policy=policy, reference_policy=reference,
                    all_policies_completed=complete, delta_shortfall_bps=float(a.executed_shortfall_bps - b.executed_shortfall_bps) if complete else np.nan,
                    delta_walking_bps=float(a.walking_bps - b.walking_bps) if complete else np.nan,
                    delta_research_spent=float(a.research_cash_spent - b.research_cash_spent) if complete else np.nan,
                    candidate_remaining_quantity=float(a.remaining_quantity), reference_remaining_quantity=float(b.remaining_quantity)))
        joined = group[group.program_id.astype(str).isin(accepted)]
        for policy, cases in group.groupby('policy', sort=True):
            selected = joined[joined.policy.eq(policy)]
            means = cases.groupby('day')[['executed_shortfall_bps', 'marked_shortfall_bps', 'walking_bps',
                'unfilled_quantity_seconds', 'unfilled_squared_quantity_seconds', 'held_quantity_seconds', 'fill_weighted_wait_seconds']].mean().mean()
            summaries.append(dict(common, policy=policy, programs=len(cases), completed_programs=int(cases.completed.sum()),
                program_completion_rate=float(cases.completed.mean()), total_remaining_quantity=float(cases.remaining_quantity.sum()),
                common_completed_programs=len(accepted), common_completed_days=joined.day.nunique(),
                mean_completed_cost_bps=float(selected.groupby('day').executed_shortfall_bps.mean().mean()) if len(selected) else np.nan,
                **{'mean_' + field: float(value) for field, value in means.items()},
                planning_fallbacks=int(cases.planning_fallbacks.sum()),
                cost_scope='common-all-nine completed equal-target cohort; unfinished obligations remain in coverage'))
            for regime, rows in cases.groupby('initial_slope_regime', sort=True):
                matched = selected[selected.initial_slope_regime.eq(regime)]
                regimes.append(dict(common, policy=policy, slope_regime=regime, programs=len(rows),
                    completed_programs=int(rows.completed.sum()), common_completed_programs=len(matched),
                    mean_completed_cost_bps=float(matched.executed_shortfall_bps.mean()) if len(matched) else np.nan))
        for policy, reference in CONTRASTS:
            a = joined[joined.policy.eq(policy)].set_index('program_id'); b = joined[joined.policy.eq(reference)].set_index('program_id').reindex(a.index)
            delta = pd.DataFrame(dict(day=a.day, value=a.executed_shortfall_bps - b.executed_shortfall_bps))
            pair_summary.append(dict(common, policy=policy, reference_policy=reference,
                common_completed_programs=len(accepted), common_completed_days=joined.day.nunique(),
                mean_delta_shortfall_bps=float(delta.groupby('day').value.mean().mean()) if len(delta) else np.nan,
                status='matched_all_nine_complete' if len(accepted) else 'unavailable_no_common_completed_targets'))
    summary = pd.DataFrame(summaries)
    return dict(policy_summary=summary, completion_summary=summary[['target_quantity', 'fold_id', 'partition', 'risk_bps',
        'fee_per_child', 'policy', 'programs', 'completed_programs', 'program_completion_rate', 'total_remaining_quantity',
        'common_completed_programs', 'common_completed_days']].copy(),
        program_pairs=pd.DataFrame(pairs), matched_pair_summary=pd.DataFrame(pair_summary), regime_summary=pd.DataFrame(regimes))


def run_zero_price_purchasing(frames, targets=(100., 150., 200., 225., 250.), base_config=None,
        model_config=None, primary_quantity=200., recorded_dates=None, progress=None):
    cfg0, mc = _validate_config(base_config or base.AcquisitionConfig(quantity=200.), model_config or base.AcquisitionModelConfig())
    if type(targets) is not tuple or not 1 <= len(targets) <= ab.MAX_TARGETS:
        raise DataError('Use a bounded immutable zero-price target list')
    quantities = tuple(base._number(q, 'zero-price target', True) for q in targets)
    if len(set(quantities)) != len(quantities) or primary_quantity not in quantities:
        raise DataError('Distinct targets must include the prespecified primary quantity')
    days = sorted(set(recorded_dates)) if recorded_dates is not None else sorted(frames.day.unique())
    if not set(frames.day.unique()).issubset(days): raise DataError('Every original clock date must remain in the source audit')
    tables = {name: [] for name in ('day_coverage', 'fold_manifest', 'forecast_candidate_scores', 'forecast_metrics',
        'forecast_predictions', 'program_cohort', 'program_windows', 'causal_features', 'forecast_origins',
        'future_label_rows', 'forecast_inputs', 'zero_price_controller_surfaces', 'decisions', 'fills', 'programs')}
    objects = {}; target_audit = []; total_cases = 0
    for quantity in quantities:
        cfg = replace(cfg0, quantity=quantity).validate(); child_bound = cfg.max_child_quantity * cfg.deadline_seconds
        info = dict(target_quantity=quantity, primary_target=quantity == primary_quantity, child_only_max_quantity=child_bound,
                    scheduling_slack_child_bound=child_bound - quantity, forced_schedule_boundary=quantity == child_bound,
                    deadline_seconds=cfg.deadline_seconds, child_cap=cfg.max_child_quantity)
        if quantity > child_bound:
            target_audit.append(dict(info, status='not_evaluated', reason='target_exceeds_deadline_child_bound', forecast_origins=0, programs=0, folds=0)); continue
        if progress: progress(dict(phase='build_zero_price_target_data', quantity=quantity))
        try: data = build_zero_price_dataset(frames, cfg, mc)
        except DataError as error:
            if not (str(error).startswith('Future acquisition forecast gate:') or str(error) in
                    ('No causal history-qualified acquisition features', 'No complete strict future acquisition surfaces')): raise
            target_audit.append(dict(info, status='not_evaluated', reason=str(error), forecast_origins=0, programs=0, folds=0)); continue
        folds, manifest = ab.chronological_folds(data, mc); objects[format(quantity, 'g')] = dict(config=cfg, dataset=data, folds={})
        tables['fold_manifest'].append(ab._decorate(manifest, quantity, 'all'))
        for day in days:
            tables['day_coverage'].append(pd.DataFrame([dict(target_quantity=quantity, day=day,
                source_clock_rows=int(data['frame'].day.eq(day).sum()), causal_features=int(data['features'].day.eq(day).sum()),
                forecast_origins=int(data['origins'].day.eq(day).sum()),
                accepted_programs=sum(rows[0]['day'] == day for _, _, rows in data['program_rows']),
                status='retained_in_source_and_exclusion_audit')]))
        target_audit.append(dict(info, status='eligible' if folds else 'not_evaluated', reason='' if folds else 'no_chronological_fold',
            forecast_origins=len(data['origins']), programs=len(data['program_rows']), folds=len(folds)))
        raw_lookup = {str(row['grid_id']): row for row in data['frame'].to_dict('records')}
        for fold_id, split in folds:
            fold_data = ab._fold_data(data, split)
            if progress: progress(dict(phase='fit_zero_price_fold', quantity=quantity, fold_id=fold_id, splits=split))
            fitted = fit_zero_cost_models(fold_data, cfg, mc, progress)
            calibration = ab._slope_calibration(fold_data['features'], split['train'])
            fitted['metadata'].update(fold_id=fold_id, slope_regime_calibration=calibration)
            metrics, forecasts = _forecast_tables(fold_data, fitted)
            objects[format(quantity, 'g')]['folds'][fold_id] = dict(fitted=fitted, dataset=fold_data)
            for name, table in [('forecast_candidate_scores', fitted['candidate_scores']), ('forecast_metrics', metrics),
                                ('forecast_predictions', forecasts)]: tables[name].append(ab._decorate(table, quantity, fold_id))
            for field, name in [('features', 'causal_features'), ('origins', 'forecast_origins'),
                                ('label_rows', 'future_label_rows'), ('forecast_inputs', 'forecast_inputs')]:
                table = fold_data[field].copy()
                if field == 'forecast_inputs':
                    for col in ('origin_grid_id', 'session_id', 'day', 'partition', 'origin_us', 'origin_ns', 'label_us', 'label_ns'):
                        if col not in table: table[col] = fold_data['label_rows'][col].to_numpy()
                tables[name].append(ab._decorate(table, quantity, fold_id))
            features = fold_data['features']; feature_lookup = {row['grid_id']: row for row in features.to_dict('records')}
            mapping = {day: part for part, dates in split.items() for day in dates}
            programs = [(pid, mapping[rows[0]['day']], rows) for pid, _, rows in data['program_rows'] if rows[0]['day'] in mapping]
            needed = {row['grid_id'] for _, _, rows in programs for row in rows}
            controller = features[features.grid_id.isin(needed)].copy()
            predicted = predict_zero_cost_surfaces(fitted, controller) if len(controller) else None
            lookups = {p: {} for p in POLICIES}; surface_rows = []
            for i, feature in enumerate(controller.to_dict('records')):
                grid = str(feature['grid_id']); L, exactE = current_surface(raw_lookup[grid], quantity, data['u'])
                constantL = np.repeat(L, cfg.forecast_seconds)
                if not np.array_equal(predicted['L'][i], constantL): raise DataError('Expected price movement was not fixed exactly at zero')
                lookups['current_book_persistence'][grid] = dict(L=constantL, powerE=np.tile(exactE, (cfg.forecast_seconds, 1)),
                    flexE=np.tile(exactE, (cfg.forecast_seconds, 1)), u=data['u'], quantity=quantity)
                for family in ('power', 'flex'):
                    for arm in FEATURE_ARMS:
                        values = predicted['arms'][arm]
                        lookups[family + '_' + arm][grid] = dict(L=constantL, powerE=values['powerE'][i], flexE=values['flexE'][i], u=data['u'], quantity=quantity)
                for h in range(cfg.forecast_seconds):
                    surface_rows.append(dict(grid_id=grid, day=feature['day'], horizon_seconds=h + 1,
                        expected_price_change_bps=0., common_zero_price_L_bps=L,
                        current_best_ask=float(base.parse_ask_ladder(raw_lookup[grid]['ask_ladder_json'])[0][0]),
                        current_midpoint=float(feature['midpoint']), price_forecast_source='current observed best ASK, held fixed'))
            tables['zero_price_controller_surfaces'].append(ab._decorate(pd.DataFrame(surface_rows), quantity, fold_id))
            total_cases += len(programs) * len(POLICIES) * len(cfg.risk_bps) * len(cfg.fee_scenarios)
            if total_cases > ab.MAX_CASES: raise DataError('Zero-price acquisition case bound exceeded')
            for pid, partition, rows in programs:
                first = feature_lookup[rows[0]['grid_id']]
                availability = base.verify_model_availability(fitted, first['feature_start_us'], partition)
                best_size = base.parse_ask_ladder(rows[0]['ask_ladder_json'])[0][1]
                common = dict(target_quantity=quantity, fold_id=fold_id, program_id=str(pid), partition=partition, day=rows[0]['day'],
                    session_id=rows[0]['session_id'], episode_id=rows[0]['episode_id'], feature_start_us=first['feature_start_us'],
                    feature_start_ns=first['feature_start_ns'], start_us=rows[0]['decision_us'], deadline_us=rows[-1]['decision_us'],
                    start_ns=rows[0]['decision_ns'], deadline_ns=rows[-1]['decision_ns'], model_availability_status=availability,
                    initial_best_ask_size=float(best_size), initial_Q_to_best_ask_size=quantity / float(best_size),
                    initial_slope_regime=ab._regime(first['ask_slope_quantity_bps_per_1000'], calibration),
                    initial_ask_quantity_slope=first['ask_slope_quantity_bps_per_1000'],
                    forced_schedule_boundary=quantity == child_bound, scheduling_slack_child_bound=child_bound - quantity)
                tables['program_cohort'].append(pd.DataFrame([common]))
                windows = pd.DataFrame([{**{name: row[name] for name in frames.columns}, 'program_id': str(pid),
                    'partition': partition, 'program_grid_offset': offset} for offset, row in enumerate(rows)])
                tables['program_windows'].append(ab._decorate(windows, quantity, fold_id))
                if progress: progress(dict(phase='replay_zero_price_program', quantity=quantity, program_id=pid, partition=partition))
                for risk, fee, policy in itertools.product(cfg.risk_bps, cfg.fee_scenarios, POLICIES):
                    engine, arm, component = POLICY_COMPONENTS[policy]
                    outcome, decisions, fills = base.simulate_acquisition_program(rows, engine, cfg, feature_lookup,
                        lookups[policy] if engine not in ('fastest_feasible', 'twap') else None, pid, partition, risk, fee)
                    outcome.update(common, policy=policy, engine_policy=engine, E_feature_arm=arm or component or 'none',
                        price_forecast_expected_change_bps=0., learned_price_models=0,
                        positive_walking_children=sum(fill['walking_notional'] > 0 for fill in fills),
                        children_with_positive_quantity=sum(fill['filled_quantity'] > 0 for fill in fills))
                    outcome.update(waiting_exposures(rows, fills, outcome)); tables['programs'].append(pd.DataFrame([outcome]))
                    for name, records in [('decisions', decisions), ('fills', fills)]:
                        table = pd.DataFrame(records); table['policy'] = policy; table['engine_policy'] = engine
                        table['expected_price_change_bps'] = 0.
                        if name == 'fills': table['positive_walking_cost'] = table.walking_notional.gt(0) if len(table) else pd.Series(dtype=bool)
                        tables[name].append(ab._decorate(table, quantity, fold_id))
    result_tables = {name: ab._concat(parts) for name, parts in tables.items()}
    result_tables['target_audit'] = pd.DataFrame(target_audit); result_tables.update(summarize_zero_programs(result_tables['programs']))
    parameters = dict(version=VERSION, targets=list(quantities), primary_quantity=float(primary_quantity),
        base_config=asdict(cfg0), model_config=asdict(mc), feature_manifest=feature_manifest(), policies=list(POLICIES),
        contrasts=[list(pair) for pair in CONTRASTS], recorded_dates=days, total_policy_cases=len(result_tables['programs']),
        expected_price_change_bps=0., learned_price_models=0, no_orders=True, no_broker_contact=True,
        original_quality_checks_changed=False, paired_cost_cohort='all NINE policies complete the same exact quantity',
        source_scope='ibkr_tws/SPY/BATS/conId756733/L10, original clock/raw/geometry/history/future/capacity barriers',
        chronology='all eligible expanding whole-date folds; earlier TRAIN and validation remain diagnostics',
        waiting_risk='exact native-clock residual/held quantity-time and squared-residual exposure; no measured option Greeks',
        limitations='displayed-quote counterfactual; no causal own impact, verified fills or account-currency profits; explored dates')
    return dict(status='completed_zero_price_purchasing_proxy_study' if len(result_tables['programs']) else 'quality_only_no_eligible_zero_price_fold',
                targets=objects, tables=result_tables, parameters=parameters)
