"""Causal displayed-midpoint forecasts from slope levels and signed changes.

This offline study preserves the full original clock/source qualification.  It
does not forecast consolidated NBBO, identify order flow, or send orders.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation, localcontext
import json
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from . import portfolio_acquisition as base
from .cost_curve_data import FEATURE_NAMES, build_cost_dataset, _close
from .cost_curve_models import _day_weights
from .python_data import DataError
from .slope_strategy import StrategyConfig, _prepare, NS

VERSION = 'causal-displayed-midpoint-slope-changes-v1'
SLOPE_FEATURES = ('ask_linear_slope_bps', 'bid_linear_slope_bps',
    'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000', 'slope_asymmetry')
CONTROL_FEATURES = tuple(c for c in base.INPUT_FEATURES if c not in SLOPE_FEATURES)
BENCHMARKS = ('zero_return', 'training_mean', 'last_return_momentum')
ARMS = ('controls', 'slopes', 'slope_changes')
MAX_PREDICTIONS = 1_000_000


@dataclass(frozen=True)
class PriceForecastConfig:
    horizons: tuple = (1, 5, 10, 30)
    primary_horizon: int = 5
    history_seconds: int = 10
    delta_lags: tuple = (1, 5, 10)
    reference_quantity: float = 100.
    start_time_ny: str = '09:30'
    end_time_ny: str = '16:00'
    selected_dates: tuple | None = None

    def validate(self):
        if (type(self.horizons) is not tuple or not 1 <= len(self.horizons) <= 8
                or len(set(self.horizons)) != len(self.horizons)
                or any(type(h) is not int or not 1 <= h <= 120 for h in self.horizons)
                or type(self.primary_horizon) is not int or self.primary_horizon not in self.horizons):
            raise DataError('Choose distinct bounded forecast horizons and a declared primary horizon')
        if type(self.history_seconds) is not int or not 2 <= self.history_seconds <= 120:
            raise DataError('Displayed-price forecasts require bounded causal history')
        if (type(self.delta_lags) is not tuple or not 1 <= len(self.delta_lags) <= 10
                or len(set(self.delta_lags)) != len(self.delta_lags)
                or any(type(lag) is not int or not 1 <= lag <= self.history_seconds for lag in self.delta_lags)):
            raise DataError('Slope-change lags must fit the uninterrupted causal history')
        base._number(self.reference_quantity, 'price-study current-cost reference', True)
        self.strategy_config(self.horizons[0]).validate()
        return self

    def strategy_config(self, horizon):
        # The old StrategyConfig has a minimum purchasing deadline of two.  No
        # purchasing occurs here: its existing ten-second value is irrelevant
        # to these fixed-horizon forecasting labels and is never shortened.
        return StrategyConfig(horizon_seconds=horizon, lookback_seconds=self.history_seconds,
            deadline_seconds=10, quantity=self.reference_quantity, start_time_ny=self.start_time_ny,
            end_time_ny=self.end_time_ny, selected_dates=self.selected_dates)


def feature_arms(config=None):
    cfg = (config or PriceForecastConfig()).validate()
    deltas = tuple(f'delta_{name}_lag{lag}s' for lag in cfg.delta_lags for name in SLOPE_FEATURES)
    result = dict(controls=CONTROL_FEATURES, slopes=tuple(base.INPUT_FEATURES),
        slope_changes=tuple(base.INPUT_FEATURES) + deltas)
    if any('slope' in name or 'regime' in name for name in result['controls']):
        raise DataError('A slope-derived predictor leaked into the control arm')
    return result


@dataclass(frozen=True)
class PriceModelConfig:
    ridge_penalties: tuple = (.0001, .01, .1, 1., 10.)
    boosting_candidates: tuple = ((80, 7, 1.), (120, 15, 5.))
    min_train_origins: int = 30
    min_validation_origins: int = 10
    min_test_origins: int = 10
    min_samples_leaf: int = 20
    seed: int = 20261111
    threads: int = 2

    def validate(self):
        base.AcquisitionModelConfig(ridge_penalties=self.ridge_penalties,
            boosting_candidates=self.boosting_candidates, min_train_origins=self.min_train_origins,
            min_validation_origins=self.min_validation_origins, min_test_origins=self.min_test_origins,
            min_samples_leaf=self.min_samples_leaf, seed=self.seed, threads=self.threads).validate()
        return self


def feature_manifest(config=None):
    cfg = (config or PriceForecastConfig()).validate()
    return dict(arms={k: list(v) for k, v in feature_arms(cfg).items()},
        added_level_features=list(SLOPE_FEATURES), delta_lags=list(cfg.delta_lags),
        signed_delta_definition='s(t)-s(t-lag), in the original slope/asymmetry units; not absolute value or percentage',
        lag_rate_definition='delta/lag gives a per-second rate but is not duplicated as another fitted feature',
        retained_controls='current reference-size cost, spread/depth, concentration/curvature, exact prefix returns and time',
        scope='incremental explicit slope levels and trajectories conditional on retained book controls',
        regimes_are_predictors=False, no_slope_scope='input independence conditional on frozen common validation settings')


def exact_midpoint(row):
    """Reconstruct the displayed midpoint from preserved quote-price strings."""
    try:
        asks = json.loads(row['ask_ladder_json']); bids = json.loads(row['bid_ladder_json'])
        ask = Decimal(str(asks[0][0])); bid = Decimal(str(bids[0][0]))
        if not ask.is_finite() or not bid.is_finite() or bid <= 0 or bid >= ask:
            raise ValueError
        midpoint = (ask + bid) / 2
        _close(float(row['midpoint']), float(midpoint), 'midpoint')
        return midpoint
    except (ValueError, TypeError, KeyError, IndexError, InvalidOperation, json.JSONDecodeError):
        raise DataError('Price forecasting requires a preserved strictly two-sided displayed midpoint') from None


def exact_log_return(current, future):
    """The zero class comes from Decimal quote equality, not float noise."""
    if not isinstance(current, Decimal) or not isinstance(future, Decimal) or current <= 0 or future <= 0:
        raise DataError('Exact log-return endpoints must be positive Decimal midpoints')
    direction = int(future > current) - int(future < current)
    with localcontext() as context:
        context.prec = 60
        value = 0. if direction == 0 else float(Decimal(10000) * (future / current).ln())
    if not math.isfinite(value) or direction and value == 0:
        raise DataError('Nonzero exact midpoint movement is below reliable float log-return resolution')
    return value, direction


def _row_slopes(row):
    result = {name: float(row[name]) for name in SLOPE_FEATURES[:-1]}
    denominator = result['ask_slope_quantity_bps_per_1000'] + result['bid_slope_quantity_bps_per_1000']
    if not np.isfinite(list(result.values())).all() or denominator <= 0:
        raise DataError('A causal slope-change endpoint lacks finite qualified slope geometry')
    result['slope_asymmetry'] = (result['ask_slope_quantity_bps_per_1000'] - result['bid_slope_quantity_bps_per_1000']) / denominator
    return result


def build_price_forecast_data(frames, config=None):
    """Qualify the original full grid before making any nested-arm examples."""
    cfg = (config or PriceForecastConfig()).validate()
    static = build_cost_dataset(frames, selected_dates=cfg.selected_dates,
        start_time_ny=cfg.start_time_ny, end_time_ny=cfg.end_time_ny)
    geometry = static['states'].set_index('grid_id', drop=False)
    datasets = {}; rows_used = set(); audit = []; coverage = []
    midpoint_cache = {}; validated_frame = None
    for horizon in cfg.horizons:
        frame, features, original, episodes, counts = _prepare(frames, cfg.strategy_config(horizon))
        validated_frame = frame
        lookup = {(str(row['session_id']), int(row['_ns'])): row for row in frame.to_dict('records')}
        identity = ['session_id', 'episode_id', 'day'] + [name for name in
            ('epoch', 'clock_epoch', 'clock_generation', 'generation', 'request_generation') if name in frame]
        features = features.copy()
        if len(features):
            if not features.grid_id.isin(geometry.index).all():
                raise DataError('Current forecast features lack strict source/geometry qualification')
            for name in FEATURE_NAMES:
                if name not in features:
                    features[name] = features.grid_id.map(geometry[name])
        feature_lookup = {str(row['grid_id']): row for row in features.to_dict('records')}
        examples = []
        for origin in original.to_dict('records'):
            feature = dict(feature_lookup[str(origin['grid_id'])]); now = int(origin['decision_ns'])
            path = [lookup.get((str(origin['session_id']), now + offset * NS))
                for offset in range(-cfg.history_seconds, horizon + 1)]
            if (any(row is None or not row['_valid'] or not row['_selected'] or row['grid_id'] not in geometry.index for row in path)
                    or len({tuple(str(row[name]) for name in identity) for row in path}) != 1
                    or any(int(b['decision_us']) <= int(a['decision_us']) for a, b in zip(path, path[1:]))):
                raise DataError('Price-forecast history/label crosses a strict clock/source/geometry boundary')
            mids = []
            for row in path:
                key = str(row['grid_id'])
                if key not in midpoint_cache:
                    midpoint_cache[key] = exact_midpoint(row)
                mids.append(midpoint_cache[key]); rows_used.add(key)
            prefix_mids = mids[:cfg.history_seconds + 1]
            returns = np.asarray([exact_log_return(a, b)[0] / 10000 for a, b in zip(prefix_mids, prefix_mids[1:])])
            feature['log_return'] = float(returns[-1]); feature['return_sd'] = float(returns.std(ddof=0))
            current_slopes = _row_slopes(path[cfg.history_seconds])
            for name in SLOPE_FEATURES:
                _close(float(feature[name]), current_slopes[name], name)
            for lag in cfg.delta_lags:
                past = _row_slopes(path[cfg.history_seconds - lag])
                for name in SLOPE_FEATURES:
                    feature[f'delta_{name}_lag{lag}s'] = current_slopes[name] - past[name]
            y, direction = exact_log_return(prefix_mids[-1], mids[-1])
            feature.update(horizon_seconds=horizon, target_return_bps=y, target_direction=direction,
                feature_start_ns=str(now-cfg.history_seconds*NS),
                current_midpoint_exact=str(prefix_mids[-1]), future_midpoint_exact=str(mids[-1]),
                stored_current_midpoint=float(path[cfg.history_seconds]['midpoint']),
                stored_future_midpoint=float(path[-1]['midpoint']), label_grid_id=path[-1]['grid_id'],
                label_us=str(path[-1]['decision_us']), label_ns=str(path[-1]['decision_ns']),
                exact_last_return_bps=float(returns[-1] * 10000),
                context_grid_ids_json=json.dumps([str(row['grid_id']) for row in path]))
            examples.append(feature)
        examples = pd.DataFrame(examples)
        if len(examples):
            base._numeric(examples, feature_arms(cfg)['slope_changes'])
            if examples.grid_id.duplicated().any():
                raise DataError('A fixed-horizon forecast origin must be unique')
        datasets[horizon] = examples
        audit.append(dict(horizon_seconds=horizon, primary=horizon == cfg.primary_horizon,
            forecast_origins=len(examples), source_dates=int(examples.day.nunique()) if len(examples) else 0,
            original_prepare_origins=len(original), history_seconds=cfg.history_seconds,
            exact_zero_targets=int(examples.target_direction.eq(0).sum()) if len(examples) else 0))
        for day, group in frame.groupby('day', sort=True):
            origins = examples[examples.day.eq(day)] if len(examples) else pd.DataFrame()
            coverage.append(dict(horizon_seconds=horizon, day=day, original_clock_rows=len(group),
                qualified_selected_rows=int((group._selected & group._valid).sum()),
                invalid_selected_rows=int((group._selected & ~group._valid).sum()),
                forecast_origins=len(origins), exact_zero_targets=int(origins.target_direction.eq(0).sum()) if len(origins) else 0,
                reason='' if len(origins) else 'no_complete_qualified_history_and_exact_future_endpoint'))
    used = validated_frame.loc[validated_frame.grid_id.astype(str).isin(rows_used), list(frames.columns)].copy()
    return dict(config=cfg, datasets=datasets, horizon_audit=pd.DataFrame(audit),
        day_coverage=pd.DataFrame(coverage), used_source_rows=used, source_audit=static['audit'],
        feature_manifest=feature_manifest(cfg))


def chronological_blocks(examples, model_config=None):
    """One outcome-blind contiguous partition rule; minima apply to blocks."""
    mc = (model_config or PriceModelConfig()).validate()
    days = sorted(examples.day.unique()) if len(examples) else []
    if len(days) < 3:
        return [], pd.DataFrame([dict(fold_id='none', train_days='', validation_days='', test_days='',
            train_origins=0, validation_origins=0, test_origins=0, status='not_evaluated', reason='fewer_than_three_eligible_dates')])
    cursor = 0; split = dict(train=[], validation=[], development_holdout=[])
    for part, minimum in [('train', mc.min_train_origins), ('validation', mc.min_validation_origins)]:
        count = 0
        while cursor < len(days) and count < minimum:
            split[part].append(days[cursor]); count += int(examples.day.eq(days[cursor]).sum()); cursor += 1
    split['development_holdout'] = days[cursor:]
    counts = {part: int(examples.day.isin(value).sum()) for part, value in split.items()}
    reason = ''
    for part, minimum in [('train', mc.min_train_origins), ('validation', mc.min_validation_origins),
            ('development_holdout', mc.min_test_origins)]:
        if counts[part] < minimum:
            reason = 'insufficient_' + part + '_origins'; break
    for a, b in [('train', 'validation'), ('validation', 'development_holdout')]:
        earlier = examples[examples.day.isin(split[a])]; later = examples[examples.day.isin(split[b])]
        if len(earlier) and len(later) and max(earlier.label_us.map(int)) >= min(later.feature_start_us.map(int)):
            raise DataError('Displayed-price fold information windows overlap')
    test_days = split['development_holdout']
    fold_id = 'blocked-' + test_days[0] + '-through-' + test_days[-1] if test_days else 'none'
    audit = pd.DataFrame([dict(fold_id=fold_id, train_days=','.join(split['train']),
        validation_days=','.join(split['validation']), test_days=','.join(test_days),
        train_origins=counts['train'], validation_origins=counts['validation'], test_origins=counts['development_holdout'],
        status='eligible' if not reason else 'not_evaluated', reason=reason,
        rule='earliest contiguous TRAIN block reaches minimum, next VAL block reaches minimum, all remaining TEST dates')])
    return ([(fold_id, split)] if not reason else []), audit


def _mean_day_loss(frame, prediction):
    prediction = np.asarray(prediction, float)
    if len(prediction) != len(frame) or not np.isfinite(prediction).all():
        raise DataError('Displayed-return predictions must be finite and aligned')
    error = prediction - frame.target_return_bps.to_numpy(float)
    return float(pd.DataFrame(dict(day=frame.day.to_numpy(), loss=error**2)).groupby('day').loss.mean().mean())


def score_forecasts(frame):
    """Equal-date losses and exact three-class target signs; never raw-price R2."""
    if frame.empty:
        raise DataError('Forecast scoring requires the common nonempty origin cohort')
    required = ['target_return_bps', 'predicted_return_bps', 'target_direction', 'predicted_direction']
    if not np.isfinite(frame[required].to_numpy(float)).all():
        raise DataError('Forecast scoring must retain finite targets and predictions')
    if (not frame.target_direction.isin([-1,0,1]).all() or not frame.predicted_direction.isin([-1,0,1]).all()
            or not np.array_equal(frame.target_direction.to_numpy(int),np.sign(frame.target_return_bps.to_numpy(float)).astype(int))
            or not np.array_equal(frame.predicted_direction.to_numpy(int),np.sign(frame.predicted_return_bps.to_numpy(float)).astype(int))):
        raise DataError('Forecast directions must retain the exact signed three-class target and prediction')
    daily = []
    for day, group in frame.groupby('day', sort=True):
        y = group.target_return_bps.to_numpy(float); p = group.predicted_return_bps.to_numpy(float)
        actual = group.target_direction.to_numpy(int); predicted = group.predicted_direction.to_numpy(int)
        nonzero = actual != 0
        daily.append(dict(day=day, mse=float(np.mean((p-y)**2)), mae=float(np.mean(np.abs(p-y))),
            bias=float(np.mean(p-y)), zero_mse=float(np.mean(y*y)), direction=float(np.mean(actual == predicted)),
            zero_fraction=float(np.mean(actual==0)),
            nonzero_direction=float(np.mean(actual[nonzero] == predicted[nonzero])) if nonzero.any() else np.nan))
    daily = pd.DataFrame(daily); mse=float(daily.mse.mean()); zero_mse=float(daily.zero_mse.mean())
    return dict(origins=len(frame), source_dates=frame.day.nunique(), mse_return_bps2=mse,
        rmse_return_bps=math.sqrt(mse), mae_return_bps=float(daily.mae.mean()), bias_return_bps=float(daily.bias.mean()),
        zero_return_mse_bps2=zero_mse, oos_r2_vs_zero=float(1-mse/zero_mse) if zero_mse > 0 else np.nan,
        r2_status='available' if zero_mse > 0 else 'unavailable_zero_target_variation',
        three_class_accuracy=float(daily.direction.mean()),
        nonzero_actual_direction_accuracy=float(daily.nonzero_direction.mean()) if daily.nonzero_direction.notna().any() else np.nan,
        exact_zero_targets=int(frame.target_direction.eq(0).sum()), nonzero_actual_targets=int(frame.target_direction.ne(0).sum()),
        zero_target_fraction=float(frame.target_direction.eq(0).mean()), predicted_zero_count=int(frame.predicted_direction.eq(0).sum()),
        date_balanced_zero_target_fraction=float(daily.zero_fraction.mean()),
        nonzero_actual_dates=int(daily.nonzero_direction.notna().sum()),
        loss_weighting='equal source date, equal origin within source date; overlapping origins remain dependent')


def fit_price_models(examples, split, config=None, model_config=None, progress=None):
    cfg = (config or PriceForecastConfig()).validate(); mc = (model_config or PriceModelConfig()).validate()
    mapping = {day: part for part, days in split.items() for day in days}
    data = examples.copy(); data['partition'] = data.day.map(mapping)
    if data.partition.isna().any() or data.horizon_seconds.nunique() != 1:
        raise DataError('Every displayed-price example must belong to one fixed-horizon chronological partition')
    horizons = int(data.horizon_seconds.iloc[0])
    train = np.flatnonzero(data.partition.eq('train')); val = np.flatnonzero(data.partition.eq('validation'))
    for part, minimum in [('train', mc.min_train_origins), ('validation', mc.min_validation_origins),
            ('development_holdout', mc.min_test_origins)]:
        if data.loc[data.partition.eq(part), 'grid_id'].nunique() < minimum:
            raise DataError('Displayed-price block fails the original minimum ' + part + ' origins')
    for a, b in [('train', 'validation'), ('validation', 'development_holdout')]:
        earlier = data[data.partition.eq(a)]; later = data[data.partition.eq(b)]
        if max(earlier.label_us.map(int)) >= min(later.feature_start_us.map(int)):
            raise DataError('Displayed-price model information windows overlap')
    weights = _day_weights(data.iloc[train].day); y = data.target_return_bps.to_numpy(float)
    if not np.isfinite(y).all():
        raise DataError('Displayed-price labels must remain finite')
    arms = {}; designs = {}; candidates = []; settings = {}
    for arm, names in feature_arms(cfg).items():
        raw = base._numeric(data, names)
        mean = raw[train].mean(axis=0); span = raw[train].std(axis=0)
        span = np.where(span > 1e-12, span, 1.)
        designs[arm] = (raw-mean)/span
        arms[arm] = dict(feature_names=list(names), scaler_mean=mean, scaler_span=span,
            train_min=raw[train].min(axis=0), train_max=raw[train].max(axis=0), models={})
    with threadpool_limits(limits=mc.threads):
        for family in ('ridge', 'boost'):
            grid = mc.ridge_penalties if family == 'ridge' else mc.boosting_candidates
            best = None
            for serial, setting in enumerate(grid):
                fitted = {}; losses = []; rows = []
                if progress:
                    progress(dict(phase='fit_price_candidate', horizon_seconds=horizons, family=family,
                        setting=float(setting) if family == 'ridge' else list(setting)))
                for arm in ARMS:
                    if family == 'ridge':
                        model = Ridge(alpha=float(setting), fit_intercept=True)
                    else:
                        model = HistGradientBoostingRegressor(max_iter=setting[0], max_leaf_nodes=setting[1],
                            l2_regularization=float(setting[2]), min_samples_leaf=mc.min_samples_leaf,
                            early_stopping=False, random_state=mc.seed)
                    model.fit(designs[arm][train], y[train], sample_weight=weights)
                    prediction = model.predict(designs[arm][val])
                    loss = _mean_day_loss(data.iloc[val], prediction)
                    row = dict(family=family, arm=arm, candidate=('alpha='+str(setting)) if family == 'ridge' else 'boost='+str(setting),
                        validation_mse_bps2=loss, selected=False)
                    candidates.append(row); rows.append(row); losses.append(loss); fitted[arm]=model
                criterion = float(np.mean(losses))
                if not math.isfinite(criterion):
                    raise DataError('Paired displayed-price validation loss must be finite')
                if best is None or (criterion, serial) < best[:2]:
                    best = (criterion, serial, fitted, rows, setting)
            criterion, _, fitted, rows, setting = best
            for row in rows: row['selected'] = True
            for arm in ARMS: arms[arm]['models'][family] = fitted[arm]
            settings[family] = dict(setting=float(setting) if family == 'ridge' else list(setting),
                mean_arm_validation_mse_bps2=criterion)
    cutoff = max(data.loc[data.partition.isin(['train','validation']), 'label_us'].map(int))
    if cutoff >= min(data.loc[data.partition.eq('development_holdout'), 'feature_start_us'].map(int)):
        raise DataError('Displayed-price models were unavailable before evaluated histories')
    train_mean = float(np.average(y[train], weights=weights))
    return dict(config=cfg, model_config=mc, horizon_seconds=horizons, arms=arms,
        train_mean_return_bps=train_mean, candidate_scores=pd.DataFrame(candidates),
        metadata=dict(version=VERSION, horizon_seconds=horizons, splits=split,
            availability_label_us=str(cutoff), selected_settings=settings, feature_manifest=feature_manifest(cfg),
            target='1e4*log(future/current exact Decimal BATS displayed-midpoint ratio)',
            exact_zero='current and future Decimal midpoints reconstructed from quote strings are equal',
            fit='TRAIN-only models/scalers; equal-date weights; validation-only common capacity across all three arms',
            selection='arithmetic mean of date-balanced validation MSE across controls/slopes/slope_changes',
            conditional_ablation='Prediction input-independence conditional on the frozen common candidate selected across all arms',
            no_test_labels_used_for_fitting_or_selection=True, no_policy_outcomes_used=True,
            raw_price_r2_used=False, early_stopping=False, no_orders=True,
            source='ibkr_tws direct SPY/BATS conId756733; selected L10; no consolidated-price or actual-trade target',
            current_cost_reference_quantity=cfg.reference_quantity,
            retained_extra_restriction='Original current and future Q100 displayed-capacity checks remain from _prepare',
            versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=base.sklearn.__version__)))


def predict_price_models(fitted, examples):
    if len(examples) > 100000:
        raise DataError('Displayed-price forecast request exceeds its bound')
    horizon = fitted['horizon_seconds']
    if 'horizon_seconds' in examples and not examples.horizon_seconds.eq(horizon).all():
        raise DataError('Use a separately fitted model for each displayed-price horizon')
    predictions = dict(zero_return=np.zeros(len(examples)),
        training_mean=np.repeat(fitted['train_mean_return_bps'], len(examples)),
        last_return_momentum=horizon * base._numeric(examples, ['exact_last_return_bps']).ravel())
    outside = {name: np.zeros(len(examples), bool) for name in BENCHMARKS}
    with threadpool_limits(limits=fitted['model_config'].threads):
        for arm, model in fitted['arms'].items():
            raw = base._numeric(examples, model['feature_names'])
            z = (raw-model['scaler_mean'])/model['scaler_span']
            beyond = np.any((raw < model['train_min']-1e-12) | (raw > model['train_max']+1e-12), axis=1)
            for family in ('ridge', 'boost'):
                name = family + '_' + arm
                value = model['models'][family].predict(z)
                if not np.isfinite(value).all():
                    raise DataError('Displayed-price model returned a nonfinite change forecast')
                predictions[name] = value; outside[name] = beyond
    return dict(predictions=predictions, outside_training_range=outside)


def _decorate(frame, horizon, fold_id):
    result=frame.copy()
    if 'horizon_seconds' not in result: result.insert(0,'horizon_seconds',int(horizon))
    if 'fold_id' not in result: result.insert(0,'fold_id',fold_id)
    return result


def _concat(tables):
    kept = [table for table in tables if len(table)]
    return pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()


def _predictions_table(fitted, examples, split):
    mapping={day:part for part, days in split.items() for day in days}
    result=predict_price_models(fitted,examples); tables=[]
    columns=['grid_id','session_id','episode_id','day','decision_ns','decision_us','feature_start_us','feature_start_ns',
        'label_grid_id','label_ns','label_us','current_midpoint_exact','future_midpoint_exact',
        'stored_current_midpoint','stored_future_midpoint','target_return_bps','target_direction']
    for name,prediction in result['predictions'].items():
        table=examples[columns].copy(); table['partition']=examples.day.map(mapping)
        if table.partition.isna().any():raise DataError('Prediction identities lost chronological roles')
        table['model']=name
        table['family']='benchmark' if name in BENCHMARKS else name.split('_',1)[0]
        table['arm']='none' if name in BENCHMARKS else name.split('_',1)[1]
        table['predicted_return_bps']=prediction
        table['predicted_direction']=np.sign(prediction).astype(int)
        with np.errstate(over='raise',invalid='raise'):
            try:prices=examples.current_midpoint_exact.map(float).to_numpy()*np.exp(prediction/10000)
            except FloatingPointError:raise DataError('Displayed-price forecast implies an unreliable nonfinite future price') from None
        if not np.isfinite(prices).all() or np.any(prices<=0):
            raise DataError('Displayed-price forecast must imply a positive finite price')
        table['predicted_future_midpoint']=prices
        table['outside_training_range']=result['outside_training_range'][name]
        tables.append(table)
    return pd.concat(tables,ignore_index=True)


def nonoverlapping_information_origins(examples, split):
    """Evaluate frozen forecasts on disjoint causal-history-plus-label windows."""
    selected=examples[examples.day.isin(split['development_holdout'])]
    kept=[]
    for _,group in selected.groupby(['session_id','episode_id','day'],sort=True):
        previous_end=None
        for row in sorted(group.to_dict('records'),key=lambda r:int(r['decision_ns'])):
            if previous_end is None or int(row['feature_start_ns'])>previous_end:
                kept.append({name:row[name] for name in ('grid_id','session_id','episode_id','day',
                    'feature_start_ns','decision_ns','label_ns','horizon_seconds')})
                previous_end=int(row['label_ns'])
    return pd.DataFrame(kept,columns=['grid_id','session_id','episode_id','day','feature_start_ns',
        'decision_ns','label_ns','horizon_seconds'])


def summarize_price_predictions(predictions, cohort='all_qualified_origins'):
    if predictions.empty:
        return dict(metrics=pd.DataFrame(), paired_losses=pd.DataFrame(), paired_summary=pd.DataFrame(), direction_confusion=pd.DataFrame())
    metrics=[]; confusions=[]; pairs=[]; summaries=[]
    keys=['horizon_seconds','fold_id','partition']
    contrasts=[(family+'_slopes',family+'_controls') for family in ('ridge','boost')]+[
        (family+'_slope_changes',family+'_slopes') for family in ('ridge','boost')]+[
        (family+'_slope_changes',family+'_controls') for family in ('ridge','boost')]
    for key,group in predictions.groupby(keys,sort=True):
        common=dict(zip(keys,key),cohort=cohort); model_ids=None
        for model,rows in group.groupby('model',sort=True):
            if rows.grid_id.duplicated().any():raise DataError('A fixed-horizon model repeated an evaluated origin')
            ids=set(rows.grid_id)
            if model_ids is None:model_ids=ids
            elif ids!=model_ids:raise DataError('Forecast models must retain the identical common origin cohort')
            for day in ['all',*sorted(rows.day.unique())]:
                selected=rows if day=='all' else rows[rows.day.eq(day)]
                metrics.append(dict(common,model=model,day=day,**score_forecasts(selected),
                    outside_training_range_origins=int(selected.outside_training_range.sum())))
            for actual in (-1,0,1):
                for predicted in (-1,0,1):
                    confusions.append(dict(common,model=model,actual_direction=actual,predicted_direction=predicted,
                        origins=int((rows.target_direction.eq(actual)&rows.predicted_direction.eq(predicted)).sum())))
        for model,reference in contrasts:
            a=group[group.model.eq(model)].set_index('grid_id')
            b=group[group.model.eq(reference)].set_index('grid_id').reindex(a.index)
            if not np.array_equal(a.target_return_bps.to_numpy(),b.target_return_bps.to_numpy()):
                raise DataError('A nested forecast comparison changed its target cohort')
            delta=(a.predicted_return_bps-a.target_return_bps)**2-(b.predicted_return_bps-b.target_return_bps)**2
            absolute=np.abs(a.predicted_return_bps-a.target_return_bps)-np.abs(b.predicted_return_bps-b.target_return_bps)
            for index in a.index:
                pairs.append(dict(common,grid_id=index,day=a.loc[index,'day'],model=model,reference_model=reference,
                    delta_squared_error_bps2=float(delta.loc[index]),delta_absolute_error_bps=float(absolute.loc[index])))
            daily=pd.DataFrame(dict(day=a.day,delta=delta,absolute=absolute)).groupby('day')[['delta','absolute']].mean()
            summaries.append(dict(common,model=model,reference_model=reference,origins=len(a),source_dates=a.day.nunique(),
                mean_delta_mse_bps2=float(daily.delta.mean()),mean_delta_mae_bps=float(daily.absolute.mean()),
                interpretation='candidate minus reference; negative is a lower common-cohort forecasting loss'))
    return dict(metrics=pd.DataFrame(metrics),paired_losses=pd.DataFrame(pairs),paired_summary=pd.DataFrame(summaries),
        direction_confusion=pd.DataFrame(confusions))


def run_future_price_forecast(frames, config=None, model_config=None, progress=None):
    """Fit the frozen blocked chronological forecasting study, with no orders."""
    cfg=(config or PriceForecastConfig()).validate();mc=(model_config or PriceModelConfig()).validate()
    if progress:progress(dict(phase='qualify_future_price_full_source_grid'))
    data=build_price_forecast_data(frames,cfg)
    models={}; tables={name:[] for name in ('fold_manifest','examples','candidate_scores','predictions','coefficients','feature_ranges','nonoverlap_origins')}
    horizon_audit=[]
    for horizon,examples in data['datasets'].items():
        folds,audit=chronological_blocks(examples,mc)
        tables['fold_manifest'].append(_decorate(audit,horizon,'all'))
        auditrow=data['horizon_audit'].loc[lambda d:d.horizon_seconds.eq(horizon)].iloc[0].to_dict()
        auditrow.update(status='evaluated' if folds else 'quality_only',folds=len(folds),
            reason='' if folds else ';'.join(audit.reason.unique()))
        horizon_audit.append(auditrow)
        if len(examples):tables['examples'].append(_decorate(examples,horizon,'all'))
        for fold_id,split in folds:
            if progress:progress(dict(phase='fit_future_price_horizon',horizon_seconds=horizon,fold_id=fold_id,splits=split))
            fitted=fit_price_models(examples,split,cfg,mc,progress)
            models[str(horizon)+'|'+fold_id]=fitted
            tables['candidate_scores'].append(_decorate(fitted['candidate_scores'],horizon,fold_id))
            predictions=_decorate(_predictions_table(fitted,examples,split),horizon,fold_id)
            subset=nonoverlapping_information_origins(examples,split)
            tables['nonoverlap_origins'].append(_decorate(subset,horizon,fold_id))
            predictions['in_nonoverlap_sensitivity']=predictions.grid_id.isin(set(subset.grid_id)) & predictions.partition.eq('development_holdout')
            if len(predictions)>MAX_PREDICTIONS:raise DataError('Displayed-price prediction export exceeds its bound')
            tables['predictions'].append(predictions)
            role=examples.day.map({day:part for part,days in split.items() for day in days})
            for arm,armfit in fitted['arms'].items():
                for j,name in enumerate(armfit['feature_names']):
                    tables['coefficients'].append(pd.DataFrame([dict(horizon_seconds=horizon,fold_id=fold_id,arm=arm,
                        feature=name,coefficient_bps_per_train_sd=float(armfit['models']['ridge'].coef_[j]),
                        train_mean=float(armfit['scaler_mean'][j]),train_sd=float(armfit['scaler_span'][j]),
                        train_min=float(armfit['train_min'][j]),train_max=float(armfit['train_max'][j]),
                        intercept_bps=float(armfit['models']['ridge'].intercept_),
                        ridge_alpha=float(armfit['models']['ridge'].alpha))]))
                    for part in ('train','validation','development_holdout'):
                        values=base._numeric(examples.loc[role.eq(part)],[name]).ravel()
                        tables['feature_ranges'].append(pd.DataFrame([dict(horizon_seconds=horizon,fold_id=fold_id,arm=arm,
                            feature=name,partition=part,origins=len(values),below_train=int(np.sum(values<armfit['train_min'][j]-1e-12)),
                            above_train=int(np.sum(values>armfit['train_max'][j]+1e-12)),feature_clipping=False)]))
    assembled={name:_concat(value) for name,value in tables.items()}
    assembled['horizon_audit']=pd.DataFrame(horizon_audit);assembled['day_coverage']=data['day_coverage']
    assembled['used_source_rows']=data['used_source_rows']
    primary_summary=summarize_price_predictions(assembled['predictions'])
    sensitivity_summary=summarize_price_predictions(assembled['predictions'].loc[lambda d:d.in_nonoverlap_sensitivity],
        cohort='nonoverlap_information_windows') if len(assembled['predictions']) else primary_summary
    for name,table in primary_summary.items():
        assembled[name]=_concat([table,sensitivity_summary[name]])
    primary=assembled['horizon_audit'].query('horizon_seconds==@cfg.primary_horizon')
    return dict(status='completed_displayed_midpoint_forecast_study' if primary.status.eq('evaluated').any() else 'quality_only_primary_horizon_unsupported',
        datasets=data['datasets'],models=models,tables=assembled,
        parameters=dict(version=VERSION,config=asdict(cfg),model_config=asdict(mc),feature_manifest=feature_manifest(cfg),
            primary_horizon=cfg.primary_horizon,chronology='one outcome-blind contiguous TRAIN block to minimum30, next VAL block to minimum10, all remaining TEST dates with totalminimum10',
            target='BATS displayed-book midpoint log change, not consolidated NBBO, a trade price, or profit',
            fitting='separate horizon-specific models; TRAIN coefficients and transformations; common validation-selected capacity across three input arms',
            exact_zero='Decimal equality of best bid/ask quote-derived midpoints; no test-selected deadzone',
            overlap='origins overlap and are dependent; horizons reuse source paths; date counts bound independent evidence',
            dependence_sensitivity='frozen models, first TEST origin then next only when feature_start_ns>previous_kept_label_ns within session/episode/day; no refit or tuning',
            old_source_rules_changed=False,no_broker_contact=True,no_orders=True,
            temporal_target='future quote midpoint after an exact monotonic horizon in one qualified source episode',
            uncertainty='explored development data, not a prospective final test; no inferential p-values or execution claim'))
