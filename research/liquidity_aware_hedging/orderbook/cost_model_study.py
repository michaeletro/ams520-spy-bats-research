"""Offline displayed-cost approximation and matched SPY/cash sizing research.

No causal impact, future returns, executed fills or multi-asset performance are
identified here. Full observed ladders supply held-out labels and an oracle only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd

from .python_data import DataError
from .cost_curve_data import (build_cost_dataset, split_dates, calibrate_slope_regimes,
    apply_slope_regimes, training_sample_indices, exact_costs_at_quantities)
from .cost_curve_models import fit_cost_models, predict_cost_curves, prediction_diagnostics

MAX_DECISIONS = 1_000_000
MAX_PREDICTIONS = 2_000_000


def _number(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise DataError('Use a finite numeric research setting: '+name)
    number = float(value)
    if not math.isfinite(number) or number < 0 or positive and number == 0:
        raise DataError('Invalid research setting: '+name)
    return number


@dataclass(frozen=True)
class StudyConfig:
    reference_quantity: float = 1000.
    budget_buffer_bps: float = 100.
    benefit_bps: tuple = (.25, 1., 5.)
    risk_penalty_bps: float = 1.
    quantity_grid_points: int = 101
    train_per_day: int = 1000
    seed: int = 20261111
    start_time_ny: str = '09:30'
    end_time_ny: str = '16:00'
    selected_dates: tuple | None = None

    def validate(self):
        if _number(self.reference_quantity, 'reference quantity', positive=True) > 1e9:
            raise DataError('Reference quantity exceeds the bounded research domain')
        if _number(self.budget_buffer_bps, 'budget buffer') > 10000:
            raise DataError('Budget buffer exceeds its research bound')
        if _number(self.risk_penalty_bps, 'risk penalty', positive=True) > 10000:
            raise DataError('Risk penalty exceeds its research bound')
        if type(self.benefit_bps) is not tuple or not 1 <= len(self.benefit_bps) <= 10:
            raise DataError('Use one through ten immutable benefit scenarios')
        values = [_number(v, 'benefit', positive=True) for v in self.benefit_bps]
        if len(set(values)) != len(values) or max(values) > 10000:
            raise DataError('Benefit scenarios must be distinct and bounded')
        for name, low, high in [('quantity_grid_points', 3, 401), ('train_per_day', 30, 10000), ('seed', 0, 2**32-1)]:
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise DataError('Invalid integer research setting: '+name)
        return self


def validate_cost_curves(predictions, states, fractions):
    """Reject nonphysical model output; never silently project a failing model."""
    x = np.asarray(fractions, dtype=float)
    if x.ndim != 1 or len(x) < 2 or x[0] != 0 or x[-1] > 1 or np.any(np.diff(x) <= 0):
        raise DataError('Cost curves require an increasing observed-capacity grid starting at zero')
    half = pd.to_numeric(states.spread_bps, errors='raise').to_numpy(dtype=float)/2
    for name, values in predictions.items():
        value = np.asarray(values, dtype=float)
        if value.shape != (len(states), len(x)) or not np.isfinite(value).all():
            raise DataError('A cost model produced missing or malformed curves: '+name)
        if not np.allclose(value[:, 0], 0., atol=1e-10, rtol=0):
            raise DataError('A cost model violates the zero-quantity anchor: '+name)
        if np.any(value < half[:, None]*x[None, :]-1e-8):
            raise DataError('A cost model predicts less than the observed spread cost: '+name)
        slopes = np.diff(value, axis=1)/np.diff(x)[None, :]
        if np.any(slopes < -1e-8) or np.any(np.diff(slopes, axis=1) < -2e-7):
            raise DataError('A cost model has decreasing or nonconvex total cost: '+name)


def curve_metrics(states, fractions, actual, predictions):
    """Date-balanced errors on identical held-out states and positive sizes."""
    x = np.asarray(fractions, dtype=float)
    positive = x > 0
    truth = np.asarray(actual)[:, positive]
    groups = [('all', 'all', np.arange(len(states)))]
    groups += [('date', str(day), np.flatnonzero(states.day.astype(str).eq(str(day))))
               for day in sorted(states.day.astype(str).unique())]
    groups += [('regime', str(regime), np.flatnonzero(states.slope_regime.astype(str).eq(str(regime))))
               for regime in sorted(states.slope_regime.astype(str).unique())]
    rows = []
    for model, predicted in predictions.items():
        delta_total = np.asarray(predicted)[:, positive]-truth
        delta_average = delta_total/x[positive][None, :]
        per_state = pd.DataFrame(dict(day=states.day.astype(str).to_numpy(),
            mse=np.mean(delta_average**2, axis=1), mae=np.mean(np.abs(delta_average), axis=1),
            bias=np.mean(delta_average, axis=1), mse_total=np.mean(delta_total**2, axis=1)))
        for scope, label, indices in groups:
            if not len(indices):
                continue
            day_means = per_state.iloc[indices].groupby('day')[['mse', 'mae', 'bias', 'mse_total']].mean()
            average = day_means.mean()
            rows.append(dict(model=model, scope=scope, date_or_regime=label,
                states=len(indices), days=len(day_means), size_points=int(positive.sum()),
                rmse_average_cost_bps=float(np.sqrt(average['mse'])),
                mae_average_cost_bps=float(average['mae']), bias_average_cost_bps=float(average['bias']),
                rmse_normalized_total_cost=float(np.sqrt(average['mse_total']))))
    return pd.DataFrame(rows)


def prediction_table(states, fractions, actual, predictions):
    x = np.asarray(fractions, dtype=float)
    positive = x > 0
    size = x[positive]
    n, k = len(states), len(size)
    if n*k > MAX_PREDICTIONS:
        raise DataError('Held-out prediction export exceeds its bounded row count')
    rows = {name: np.repeat(states[name].astype(str).to_numpy(), k)
            for name in ('grid_id', 'session_id', 'day', 'slope_regime')}
    rows.update(size_fraction=np.tile(size, n),
        reported_quantity=(pd.to_numeric(states.ask_depth).to_numpy()[:, None]*size[None, :]).ravel(),
        halfspread_bps=np.repeat(pd.to_numeric(states.spread_bps).to_numpy()/2, k),
        true_total_cost_bps_depth=np.asarray(actual)[:, positive].ravel(),
        true_average_cost_bps=(np.asarray(actual)[:, positive]/size[None, :]).ravel())
    for model, values in predictions.items():
        rows[model+'_total_cost_bps_depth'] = np.asarray(values)[:, positive].ravel()
        rows[model+'_average_cost_bps'] = (np.asarray(values)[:, positive]/size[None, :]).ravel()
    return pd.DataFrame(rows)


def _interpolate_rows(fractions, curves, queries):
    # Every model uses the same dense representation. np.interp's endpoint
    # extension is forbidden explicitly, rather than silently buying unseen depth.
    if np.any(queries < 0) or np.any(queries > 1):
        raise DataError('Sizing query is outside selected visible capacity')
    return np.vstack([np.interp(query, fractions, curve) for query, curve in zip(queries, curves)])


def evaluate_sizing(data, indices, predicted_curves, curve_grid, config=None):
    """Matched finite-grid SPY/cash decisions, evaluated on observed book costs.

    Benefit and quadratic risk penalty are assumptions in bps-times-reported-
    quantity units. Neither is an estimated return, a P&L or a real-account rule.
    """
    config = (config or StudyConfig()).validate()
    indices = np.asarray(indices, dtype=int)
    states = data['states'].iloc[indices].reset_index(drop=True)
    n = len(states)
    if n*len(config.benefit_bps)*len(predicted_curves) > MAX_DECISIONS:
        raise DataError('Sizing comparison exceeds its bounded decision count')
    validate_cost_curves(predicted_curves, states, curve_grid)
    reference = float(config.reference_quantity)
    depth = np.asarray(data['depth'])[indices]
    midpoint = pd.to_numeric(states.midpoint).to_numpy(dtype=float)
    if np.any(depth <= 0) or np.any(midpoint <= 0) or not np.isfinite(depth).all() or not np.isfinite(midpoint).all():
        raise DataError('Sizing requires finite positive observed depth and midpoint')
    base = np.linspace(0., reference, config.quantity_grid_points)
    quantities = np.broadcast_to(base, (n, len(base))).copy()
    # Add the observed-capacity endpoint when it lies between fixed quantities.
    quantities = np.column_stack([quantities, np.minimum(reference, depth)])
    supported = quantities <= depth[:, None]
    fractions = quantities/depth[:, None]
    safe_queries = np.minimum(fractions, 1.)
    truth = exact_costs_at_quantities(data, indices, quantities)
    if truth.shape != quantities.shape or not np.isfinite(truth[supported]).all() or not np.isnan(truth[~supported]).all():
        raise DataError('Oracle capacity and cost evidence disagree')
    # Price cancels when all quantities/costs are normalized to reference units.
    principal_per_reference = quantities/reference
    true_cost_per_reference_bps = depth[:, None]*truth/reference
    budget_ratio = 1+float(config.budget_buffer_bps)/10000
    true_spend_ratio = principal_per_reference+true_cost_per_reference_bps/10000
    oracle_feasible = supported & (true_spend_ratio <= budget_ratio+1e-12)
    risk = .5*float(config.risk_penalty_bps)*(quantities/reference)**2
    positions = np.arange(n)
    result_frames = []
    for model, curves in predicted_curves.items():
        predicted = _interpolate_rows(np.asarray(curve_grid), np.asarray(curves), safe_queries)
        predicted[~supported] = np.nan
        pred_cost = depth[:, None]*predicted/reference
        pred_spend = principal_per_reference+pred_cost/10000
        model_feasible = supported & (pred_spend <= budget_ratio+1e-12)
        if not model_feasible[:, 0].all() or not oracle_feasible[:, 0].all():
            raise DataError('The zero-trade candidate must remain feasible')
        for benefit in config.benefit_bps:
            gross = float(benefit)*quantities/reference-risk
            model_objective = gross-pred_cost
            actual_objective = gross-true_cost_per_reference_bps
            chosen = np.argmax(np.where(model_feasible, model_objective, -np.inf), axis=1)
            oracle = np.argmax(np.where(oracle_feasible, actual_objective, -np.inf), axis=1)
            q = quantities[positions, chosen]
            q_oracle = quantities[positions, oracle]
            true_feasible = oracle_feasible[positions, chosen]
            actual_u = actual_objective[positions, chosen]
            oracle_u = actual_objective[positions, oracle]
            regret = np.where(true_feasible, oracle_u-actual_u, np.nan)
            if np.any(regret[true_feasible] < -1e-8):
                raise DataError('Oracle sizing regret is inconsistent with its candidate domain')
            budget_notional = midpoint*reference*budget_ratio
            pred_stock = (q/reference)/budget_ratio
            pred_cash = (budget_ratio-pred_spend[positions, chosen])/budget_ratio
            true_cash = (budget_ratio-true_spend_ratio[positions, chosen])/budget_ratio
            cost_notional = midpoint*depth*truth[positions, chosen]/10000
            frame = pd.DataFrame({key: states[key].astype(str).to_numpy()
                                  for key in ('grid_id', 'session_id', 'day', 'slope_regime')})
            frame = frame.assign(model=model, benefit_bps=float(benefit),
                reference_quantity=reference, risk_penalty_bps=float(config.risk_penalty_bps),
                budget_buffer_bps=float(config.budget_buffer_bps), visible_ask_depth=depth,
                chosen_quantity=q, oracle_quantity=q_oracle, quantity_error=q-q_oracle,
                predicted_total_cost_bps_depth=predicted[positions, chosen],
                true_total_cost_bps_depth=truth[positions, chosen],
                predicted_cost_per_reference_bps=pred_cost[positions, chosen],
                true_cost_per_reference_bps=true_cost_per_reference_bps[positions, chosen],
                predicted_stock_allocation=pred_stock, true_stock_allocation=pred_stock,
                predicted_cash_allocation=pred_cash, true_cash_allocation=true_cash,
                predicted_budget_feasible=model_feasible[positions, chosen], true_budget_feasible=true_feasible,
                utility_bps_per_reference=actual_u, oracle_utility_bps_per_reference=oracle_u,
                objective_regret_bps=regret, zero_quantity=q==0,
                budget_research_notional=budget_notional, chosen_cost_research_notional=cost_notional)
            if np.any(q > depth) or np.any(q > reference) or np.any(pred_cash < -1e-10):
                raise DataError('A model sizing decision violated its declared constraints')
            result_frames.append(frame)
    decisions = pd.concat(result_frames, ignore_index=True)
    return decisions, sizing_summary(decisions)


def sizing_summary(decisions):
    """Keep actual feasibility beside conditional regret; no winner is selected."""
    output = []
    for (model, benefit), whole in decisions.groupby(['model', 'benefit_bps'], sort=False):
        groups = [('all', whole)] + [(str(key), group) for key, group in whole.groupby('slope_regime', sort=True)]
        for regime, group in groups:
            # Equal mass to each observed day. Row counts remain raw counts.
            numeric = group.assign(budget_violation=(~group.true_budget_feasible).astype(float))
            means = numeric.groupby('day').agg(
                chosen_quantity=('chosen_quantity', 'mean'), oracle_quantity=('oracle_quantity', 'mean'),
                quantity_error=('quantity_error', 'mean'), stock=('true_stock_allocation', 'mean'),
                cash=('true_cash_allocation', 'mean'), cost=('true_cost_per_reference_bps', 'mean'),
                feasible=('true_budget_feasible', 'mean'), zero=('zero_quantity', 'mean'))
            feasible = group.loc[group.true_budget_feasible]
            regrets = feasible.groupby('day').objective_regret_bps.mean()
            output.append(dict(model=str(model), benefit_bps=float(benefit), slope_regime=regime,
                states=len(group), days=group.day.nunique(), mean_chosen_quantity=float(means.chosen_quantity.mean()),
                median_chosen_quantity=float(group.chosen_quantity.median()),
                mean_oracle_quantity=float(means.oracle_quantity.mean()), mean_quantity_error=float(means.quantity_error.mean()),
                mean_stock_allocation=float(means.stock.mean()), mean_cash_allocation=float(means.cash.mean()),
                mean_true_cost_per_reference_bps=float(means.cost.mean()),
                true_budget_violation_count=int((~group.true_budget_feasible).sum()),
                true_budget_feasible_fraction=float(means.feasible.mean()),
                mean_regret_bps_when_feasible=float(regrets.mean()) if len(regrets) else None,
                max_regret_bps_when_feasible=float(feasible.objective_regret_bps.max()) if len(feasible) else None,
                zero_quantity_fraction=float(means.zero.mean())))
    return pd.DataFrame(output)


def run_cost_model_study(frames, config=None, *, model_config=None, progress=None):
    """Build qualified static labels, fit on earlier dates, score later dates."""
    config = (config or StudyConfig()).validate()
    if progress: progress({'phase': 'build_qualified_static_curves'})
    data = build_cost_dataset(frames, selected_dates=config.selected_dates,
        start_time_ny=config.start_time_ny, end_time_ny=config.end_time_ny)
    states = data['states']
    splits = split_dates(states)
    calibration = calibrate_slope_regimes(states, splits['train'])
    states['slope_regime'] = apply_slope_regimes(states, calibration)
    data['regime_calibration'] = calibration
    indices = {key: np.flatnonzero(states.day.astype(str).isin(days)) for key, days in splits.items()}
    sampling = training_sample_indices(states, splits['train'], max_per_day=config.train_per_day, seed=config.seed)
    if progress: progress({'phase': 'fit_models', 'training_states': len(sampling['indices']),
                           'validation_states': len(indices['validation']), 'test_states': len(indices['test'])})
    fitted = fit_cost_models(data, indices['train'], indices['validation'], sampling['indices'], config=model_config)
    test = states.iloc[indices['test']].reset_index(drop=True)
    if progress: progress({'phase': 'held_out_curve_evaluation', 'test_states': len(test)})
    predicted = predict_cost_curves(fitted, test, data['x'])
    validate_cost_curves(predicted, test, data['x'])
    truth = data['total_cost_bps_depth'][indices['test']]
    metrics = curve_metrics(test, data['x'], truth, predicted)
    predictions = prediction_table(test, data['x'], truth, predicted)
    diagnostics = prediction_diagnostics(fitted, test)
    if progress: progress({'phase': 'matched_sizing_evaluation'})
    dense = np.unique(np.round(np.r_[data['x'], np.linspace(0., 1., 201)], 12))
    dense_predictions = predict_cost_curves(fitted, test, dense)
    decisions, decision_summary = evaluate_sizing(data, indices['test'], dense_predictions, dense, config)
    parameters = dict(status='static_cost_models_evaluated', config=asdict(config), splits=splits,
        dataset_audit=data['audit'], training_sampling=sampling['audit'], regime_calibration=calibration,
        model_metadata=fitted['metadata'], loss_weighting='equal date weight, equal state weight inside each date, equal positive size points',
        size_fraction_grid=data['x'].tolist(), decision_curve_grid=dense.tolist(),
        target='static displayed ASK crossing cost above the contemporaneous midpoint',
        normalized_cost='F(x)=sum(taken selected-depth fractions * outward ASK distance in bps), x=q/D',
        cost_research_notional='midpoint * selected_ASK_depth * F / 10000; not certified shares or USD buying power',
        quantity_unit='original feed-reported units, not independently certified shares',
        budget='midpoint * fixed reference reported quantity * (1 + buffer_bps / 10000)',
        sizing_objective='benefit_bps*q/reference - risk_penalty_bps*(q/reference)^2/2 - D*F(q/D)/reference',
        benefit_and_risk='prespecified utility scenarios, not estimated returns or covariance forecasts',
        decision_convention='one independent static SPY/cash hypothetical decision per held-out snapshot; no inventory carried between snapshots',
        comparison_constraints='identical quantity grid, observed capacity, research budget and utility for every cost model',
        interpolation='common dense fraction grid and linear interpolation strictly within observed selected capacity',
        oracle='exact held-out displayed book cost on the SAME finite quantity candidates; used only for labels and evaluation',
        regret='oracle-minus-chosen actual static utility in bps per reference quantity, conditional on actual budget feasibility',
        feasibility_reporting='budget violations retained explicitly; infeasible decisions never become fills and have unavailable regret',
        portfolio_scope='one asset plus cash; not a multi-asset allocation or cross-impact experiment',
        market_impact_identified=False, expected_future_execution_cost_identified=False,
        slope_forecasting_advantage_established=False, trading_profitability_established=False,
        uninterrupted_temporal_programs_created=False, original_quality_rules_relaxed=False,
        untouched_final_test=False, policy_selected_using_test=False, hypothetical_orders_submitted=False,
        broker_contacted=False, source_archives_modified=False)
    return dict(status=parameters['status'], dataset=data, fitted=fitted, splits=splits,
        sampling=sampling, regime_calibration=calibration, metrics=metrics,
        predictions=predictions, diagnostics=diagnostics, decisions=decisions,
        sizing_summary=decision_summary, parameters=parameters)
