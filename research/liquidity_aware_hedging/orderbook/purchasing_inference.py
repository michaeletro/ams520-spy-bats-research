"""Paired inference and tail diagnostics for displayed-quote purchasing proxies.

The outcome is acquisition shortfall, not identified causal market impact.  A
target/fee/risk scenario is never treated as another independent market sample.
Primary inference clusters by TEST date.  Connected, inclusive full-information
windows supply a conditional sensitivity, not independent-day replication.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import math
import re

import numpy as np
import pandas as pd

from .python_data import DataError

VERSION = 'zero-price-purchasing-paired-risk-v1'
POLICIES = ('fastest_feasible', 'twap', 'current_book_persistence',
            'power_no_slopes', 'power_slopes', 'power_slope_changes',
            'flex_no_slopes', 'flex_slopes', 'flex_slope_changes')
DEFAULT_CONTRASTS = tuple((p, 'twap') for p in POLICIES if p != 'twap') + tuple(
    (family + '_' + arm, family + '_' + baseline)
    for family in ('power', 'flex')
    for arm, baseline in [('slopes', 'no_slopes'),
                          ('slope_changes', 'no_slopes'),
                          ('slope_changes', 'slopes')])
SCENARIO = ('target_quantity', 'risk_bps', 'fee_per_child')
CASE = ('fold_id', 'program_id')
WAITING_FIELDS = ('unfilled_quantity_seconds', 'unfilled_squared_quantity_seconds',
                  'held_quantity_seconds', 'target_wait_area_seconds',
                  'fill_weighted_wait_seconds', 'completion_time_seconds',
                  'first_fill_wait_seconds', 'max_fill_wait_seconds')


@dataclass(frozen=True)
class InferenceConfig:
    primary_quantity: float = 200.
    primary_risk_bps: float = 0.
    primary_fee: float = 0.
    primary_metric: str = 'executed_shortfall_bps'
    metrics: tuple = ('executed_shortfall_bps', 'walking_bps', 'timing_bps',
                      'spread_bps', 'fees_bps')
    test_metrics: tuple = ('executed_shortfall_bps', 'walking_bps')
    cvar_levels: tuple = (.90, .95, .99)
    minimum_exploratory_dates: int = 5
    minimum_tail_equivalent_cases: float = 5.
    exact_signflip_cluster_bound: int = 20
    bootstrap_replicates: int = 2000
    seed: int = 20261114
    confidence: float = .95

    def validate(self):
        for field in ('primary_quantity', 'primary_risk_bps', 'primary_fee',
                      'minimum_tail_equivalent_cases'):
            value = getattr(self, field)
            if isinstance(value, (bool, str)) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise DataError('Use finite nonnegative inference settings')
        if self.primary_quantity <= 0 or self.minimum_tail_equivalent_cases <= 0:
            raise DataError('Quantity and tail-resolution threshold must be positive')
        if (type(self.metrics) is not tuple or not self.metrics
                or len(set(self.metrics)) != len(self.metrics)
                or self.primary_metric not in self.metrics):
            raise DataError('Declare distinct metrics including the primary shortfall')
        if (type(self.test_metrics) is not tuple or not self.test_metrics
                or len(set(self.test_metrics)) != len(self.test_metrics)
                or self.primary_metric not in self.test_metrics
                or not set(self.test_metrics).issubset(self.metrics)):
            raise DataError('Formal diagnostic endpoints must be declared within the reported metrics')
        if (type(self.cvar_levels) is not tuple or not self.cvar_levels
                or any(isinstance(a, bool) or not isinstance(a, (int, float))
                       or not 0 < a < 1 for a in self.cvar_levels)
                or len(set(self.cvar_levels)) != len(self.cvar_levels)):
            raise DataError('Declare distinct CVaR levels strictly between zero and one')
        if (type(self.minimum_exploratory_dates) is not int or self.minimum_exploratory_dates < 5
                or type(self.exact_signflip_cluster_bound) is not int
                or not 1 <= self.exact_signflip_cluster_bound <= 20
                or type(self.bootstrap_replicates) is not int
                or not 100 <= self.bootstrap_replicates <= 20000
                or type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1
                or isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float))
                or not .5 < self.confidence < 1):
            raise DataError('Invalid bounded cluster inference configuration')
        return self


def _finite(values, name):
    try:
        original = np.asarray(values, dtype=object)
        if original.ndim != 1 or any(isinstance(value, (bool, np.bool_)) for value in original):
            raise ValueError
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise DataError(name + ' must be finite numeric values') from None
    if result.ndim != 1 or not np.isfinite(result).all():
        raise DataError(name + ' must be a finite numeric vector')
    return result


def _integer(value):
    if isinstance(value, (bool, float, np.floating)):
        raise DataError('Information clocks must retain exact integer or decimal-string microseconds')
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) and re.fullmatch(r'[0-9]+', value):
        return int(value)
    raise DataError('Information clocks must retain exact integer or decimal-string microseconds')


def _boolean(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if type(value) is str and value.lower() in ('true', 'false'):
        return value.lower() == 'true'
    raise DataError('Completion flags must be explicit booleans')


def empirical_cvar(values, alpha=.95, weights=None, dates=None):
    """Weighted empirical upper-tail ES with fractional boundary mass.

    A positive outcome is a cost/loss; negative shortfalls remain gains.  At a
    tied cutoff, fractional tail mass is distributed proportionally over all
    equal values so tail counts do not depend on row order.  VaR is the smallest
    observed loss whose weighted CDF reaches alpha.
    """
    x = _finite(values, 'Tail losses')
    if not len(x) or isinstance(alpha, bool) or not isinstance(alpha, (float, int)) or not 0 < alpha < 1:
        raise DataError('CVaR requires observations and a probability strictly between zero and one')
    w = np.ones(len(x), dtype=float) if weights is None else _finite(weights, 'Tail weights')
    if len(w) != len(x) or np.any(w < 0) or not w.sum() > 0:
        raise DataError('Tail weights must match losses and have positive mass')
    w = w / w.sum()
    keep = w > 0
    x, w = x[keep], w[keep]
    group = np.repeat('unknown_date', len(keep)) if dates is None else np.asarray(dates, dtype=str)
    if group.ndim != 1 or len(group) != len(keep):
        raise DataError('Tail date labels must align with observations')
    group = group[keep]
    order = np.argsort(x, kind='stable')
    sorted_x, sorted_w = x[order], w[order]
    cdf = np.cumsum(sorted_w)
    cutoff = min(int(np.searchsorted(cdf + 1e-14, alpha, side='left')), len(x) - 1)
    var = float(sorted_x[cutoff])
    mass = 1. - float(alpha)
    allocation = np.where(x > var, w, 0.)
    remaining = mass - float(allocation.sum())
    tied = x == var
    if remaining < -1e-10 or remaining > float(w[tied].sum()) + 1e-10:
        raise DataError('Empirical tail cutoff cannot allocate its declared probability')
    allocation[tied] = w[tied] * max(0., remaining) / float(w[tied].sum())
    # Floating arithmetic can leave a few ulps at the quantile boundary.
    if not np.isclose(allocation.sum(), mass, rtol=0., atol=1e-10):
        raise DataError('Empirical tail mass did not reconcile')
    tail = allocation > 0
    normalized_tail = allocation / mass
    date_mass = pd.DataFrame(dict(day=group, w=allocation)).groupby('day', sort=True).w.sum()
    date_mass = date_mass[date_mass > 0]
    raw_date_mass = pd.DataFrame(dict(day=group, w=w)).groupby('day', sort=True).w.sum()
    return dict(alpha=float(alpha), observations=len(x), source_dates=len(set(group)),
        var=float(var), cvar=float(np.dot(allocation, x) / mass), tail_probability=mass,
        empirical_mean=float(np.dot(w, x)), effective_cases=float(1 / np.dot(w, w)),
        median=float(sorted_x[min(int(np.searchsorted(cdf+1e-14, .5, side='left')), len(x)-1)]),
        median_convention='smallest observed loss whose weighted CDF reaches one half',
        unweighted_median=float(np.median(x)), minimum=float(np.min(x)), maximum=float(np.max(x)),
        effective_dates=float(1 / np.dot(raw_date_mass, raw_date_mass)),
        equivalent_equal_weight_tail_cases=float(len(x) * mass),
        kish_equivalent_tail_cases=float(mass / np.dot(w, w)),
        tail_observed_cases=int(tail.sum()), tail_observed_dates=len(date_mass),
        tail_effective_cases=float(1 / np.dot(normalized_tail, normalized_tail)),
        tail_effective_dates=float(1 / np.dot(date_mass / mass, date_mass / mass)),
        tail_allocation_rule='upper probability mass with proportional fractional allocation of cutoff ties',
        inference_scope='empirical scenario distribution, not identified causal market impact')


def date_balanced_weights(dates):
    labels = np.asarray(dates, dtype=str)
    if labels.ndim != 1 or not len(labels):
        raise DataError('Date weights require nonempty labels')
    unique, counts = np.unique(labels, return_counts=True)
    sizes = dict(zip(unique, counts))
    return np.asarray([1. / (len(unique) * sizes[day]) for day in labels])


def information_components(cases, *, id_column='case_id'):
    """Connect inclusive actual history-through-deadline intervals per date.

    No session/episode grouping is allowed: two captures with overlapping
    information cannot become independent just because their identifiers differ.
    Native monotonic clocks are not compared across source clock contexts.
    """
    needed = {id_column, 'day', 'feature_start_us', 'start_us', 'deadline_us'}
    if not isinstance(cases, pd.DataFrame) or not needed.issubset(cases):
        raise DataError('Full information components require actual source interval metadata')
    if cases[id_column].duplicated().any():
        raise DataError('A market case cannot have duplicate information windows')
    rows = []
    for day, group in cases.groupby('day', sort=True):
        prepared = []
        for item in group.to_dict('records'):
            beginning = _integer(item['feature_start_us'])
            decision = _integer(item['start_us'])
            end = _integer(item['deadline_us'])
            if not beginning <= decision < end:
                raise DataError('A full information interval must preserve history, start and future deadline')
            prepared.append((beginning, end, str(item[id_column])))
        count = -1
        right = None
        for beginning, end, identity in sorted(prepared):
            if right is None or beginning > right:
                count += 1
                right = end
            else:
                right = max(right, end)
            rows.append(dict(case_id=identity, day=str(day),
                information_start_us=str(beginning), information_end_us=str(end),
                information_component=f'{day}:component:{count + 1}'))
    return pd.DataFrame(rows, columns=['case_id', 'day', 'information_start_us',
                                      'information_end_us', 'information_component'])


def exact_cluster_signflip(differences, clusters, weights=None, max_clusters=20):
    """Two-sided, whole-cluster sign flips under a symmetry/exchangeability null.

    This is not a randomized trading experiment.  The numeric p is conditional
    on cluster independence and sign symmetry, assumptions not established by a
    descriptive replay.  Small cluster counts do not become stronger evidence
    because every permutation can be enumerated.
    """
    x = _finite(differences, 'Paired differences')
    c = np.asarray(clusters, dtype=str)
    if not len(x) or c.ndim != 1 or len(c) != len(x) or type(max_clusters) is not int or not 1 <= max_clusters <= 20:
        raise DataError('Paired sign flips require aligned clusters and a bounded enumeration')
    w = np.ones(len(x)) if weights is None else _finite(weights, 'Paired weights')
    if len(w) != len(x) or np.any(w < 0) or not w.sum() > 0:
        raise DataError('Paired weights must be nonnegative aligned positive mass')
    w = w / w.sum()
    contributions = pd.DataFrame(dict(cluster=c, contribution=x*w)).groupby('cluster', sort=True).contribution.sum().to_numpy()
    k = len(contributions)
    nz = int(np.count_nonzero(np.abs(contributions) > 1e-15))
    observed = float(np.dot(w, x))
    result = dict(observed_mean_delta=observed, clusters=k, nonzero_clusters=nz,
        paired_cases=len(x), smallest_possible_two_sided_p_bound=min(1., 2.**(1-nz)) if nz else 1.,
        null='joint sign symmetry of independent cluster contributions about zero',
        effect_sign='negative delta means lower model cost than its reference')
    if k > max_clusters:
        return dict(result, conditional_p_value=np.nan, enumerated_permutations=0,
                    test_status='not_computed_exact_cluster_bound')
    total = 1 << k
    exceed = 0
    # Bounded blocks avoid a 2**20 by 20 matrix allocation.
    mask = (1 << np.arange(k, dtype=np.uint64))[None, :]
    tolerance = 1e-12 * max(1., abs(observed), float(np.abs(contributions).sum()))
    for start in range(0, total, 16384):
        bits = (np.arange(start, min(start+16384, total), dtype=np.uint64)[:, None] & mask) != 0
        values = np.sum(np.where(bits, contributions[None, :], -contributions[None, :]), axis=1)
        exceed += int(np.count_nonzero(np.abs(values) >= abs(observed) - tolerance))
    return dict(result, conditional_p_value=float(exceed / total),
                enumerated_permutations=total, test_status='exact_conditional_sign_flip')


def holm_adjust(pvalues):
    """Holm adjustment retaining the full prespecified family size.

    Missing tests remain missing, but count toward the declared family rather
    than making the remaining multiplicity correction less conservative.
    """
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or np.any(np.isfinite(values) & ((values < 0) | (values > 1))) or np.isinf(values).any():
        raise DataError('Holm inputs must be probabilities or unavailable NaNs')
    out = np.full(len(values), np.nan)
    order = sorted(np.flatnonzero(np.isfinite(values)), key=lambda i: (values[i], i))
    previous = 0.
    for rank, index in enumerate(order):
        previous = max(previous, (len(values)-rank)*values[index])
        out[index] = min(1., previous)
    return out


def date_cluster_bootstrap_ci(differences, dates, config=None):
    cfg = (config or InferenceConfig()).validate()
    x = _finite(differences, 'Bootstrap paired differences')
    day = np.asarray(dates, dtype=str)
    if len(x) != len(day) or not len(x):
        raise DataError('Bootstrap date labels must align')
    means = pd.DataFrame(dict(day=day, delta=x)).groupby('day', sort=True).delta.mean().to_numpy()
    if len(means) < cfg.minimum_exploratory_dates:
        return dict(ci_low=np.nan, ci_high=np.nan, confidence=cfg.confidence,
                    ci_status='unavailable_insufficient_independent_dates')
    rng = np.random.default_rng(cfg.seed)
    estimate = means[rng.integers(0, len(means), size=(cfg.bootstrap_replicates, len(means)))].mean(axis=1)
    low, high = np.quantile(estimate, [(1-cfg.confidence)/2, (1+cfg.confidence)/2])
    return dict(ci_low=float(low), ci_high=float(high), confidence=cfg.confidence,
                ci_status='exploratory_date_cluster_percentile_bootstrap_not_confirmation')


def waiting_exposure_from_fills(outcome, fills):
    """Integrate target residual and acquired holdings on exact native clocks.

    This function measures only the intended target's acquisition.  Existing
    external portfolio positions, option Greeks and IV paths are not observed.
    """
    needed = {'start_ns', 'deadline_ns', 'target_quantity', 'executed_quantity', 'remaining_quantity'}
    if not needed.issubset(outcome):
        raise DataError('Waiting exposure requires exact native program clocks and quantities')
    start, end = _integer(outcome['start_ns']), _integer(outcome['deadline_ns'])
    quantity, executed, residual = _finite([outcome['target_quantity'], outcome['executed_quantity'], outcome['remaining_quantity']], 'Waiting quantities')
    if end <= start or quantity <= 0 or min(executed, residual) < 0 or not np.isclose(executed+residual, quantity):
        raise DataError('Waiting exposure requires a valid fixed-target obligation')
    if not isinstance(fills, pd.DataFrame) or not {'fill_ns', 'filled_quantity'}.issubset(fills):
        raise DataError('Waiting exposure requires actual delayed proxy fill records')
    events = {}
    for row in fills.to_dict('records'):
        when = _integer(row['fill_ns'])
        amount = _finite([row['filled_quantity']], 'Fill quantity')[0]
        if not start <= when <= end or amount < 0:
            raise DataError('A delayed fill crosses its declared native program interval')
        if amount > 0:
            events[when] = events.get(when, 0.) + amount
    if not np.isclose(sum(events.values()), executed, rtol=1e-10, atol=1e-8):
        raise DataError('Delayed fill quantity does not reconcile with the outcome')
    remaining = quantity
    previous = start
    area = squared = held_area = weighted_delay = 0.
    delays = []
    for when, amount in sorted(events.items()):
        dt = (when-previous)/1e9
        area += remaining*dt
        squared += remaining*remaining*dt
        held_area += (quantity-remaining)*dt
        remaining -= amount
        if remaining < -1e-8:
            raise DataError('Proxy fills exceed the fixed target')
        delay = (when-start)/1e9
        weighted_delay += amount*delay
        delays.append(delay)
        previous = when
    dt = (end-previous)/1e9
    area += remaining*dt
    squared += remaining*remaining*dt
    held_area += (quantity-remaining)*dt
    duration = (end-start)/1e9
    if not np.isclose(area+held_area, quantity*duration, rtol=1e-10, atol=1e-8):
        raise DataError('Residual and acquired holdings exposures fail the target identity')
    complete = residual == 0
    return dict(unfilled_quantity_seconds=float(area),
        unfilled_squared_quantity_seconds=float(squared), held_quantity_seconds=float(held_area),
        target_wait_area_seconds=float(area/quantity),
        fill_weighted_wait_seconds=float(weighted_delay/executed) if executed > 0 else np.nan,
        completion_time_seconds=float(max(delays)) if complete and delays else np.nan,
        first_fill_wait_seconds=float(min(delays)) if delays else np.nan,
        max_fill_wait_seconds=float(max(delays)) if delays else np.nan,
        waiting_clock='exact_native_nanoseconds_within_one_qualified_program',
        held_scope='newly_acquired_target_only_existing_portfolio_positions_not_observed')


def option_greek_waiting_scenario(*, delta, gamma, vega_per_vol_point,
        theta_per_calendar_day, spot_move, implied_vol_move_points, waiting_seconds):
    """User-specified frozen-Greek approximation, never fitted to SPY depth.

    Vega is cash per ONE volatility percentage point (20% to 21% is +1).
    Theta is cash per calendar day, with its supplied sign preserved.  This
    scenario excludes vanna/volga, changing Greeks, skew, jumps and financing.
    """
    inputs = _finite([delta, gamma, vega_per_vol_point, theta_per_calendar_day,
                      spot_move, implied_vol_move_points, waiting_seconds], 'Greek scenario inputs')
    if waiting_seconds < 0:
        raise DataError('Waiting seconds cannot be negative')
    d, g, v, theta, ds, div, seconds = inputs
    pieces = dict(delta_pnl=float(d*ds), gamma_pnl=float(.5*g*ds*ds),
                  vega_pnl=float(v*div), theta_pnl=float(theta*seconds/86400.))
    return dict(**pieces, approximate_pnl=float(sum(pieces.values())),
        waiting_seconds=float(seconds), theta_calendar_days=float(seconds/86400.),
        vega_unit='cash_per_one_volatility_percentage_point',
        theta_unit='cash_per_calendar_day',
        status='hypothetical_user_supplied_greeks_not_estimated_from_SPY_BATS',
        observed_option_or_iv_data=False,
        omitted='changing Greeks, vanna/volga, volatility skew, jumps, financing and portfolio paths')


def _prepare_programs(programs, program_cohort=None):
    required = {*SCENARIO, *CASE, 'partition', 'policy', 'day', 'completed',
                'target_quantity', 'executed_quantity', 'remaining_quantity',
                'feature_start_us', 'start_us', 'deadline_us'}
    if not isinstance(programs, pd.DataFrame):
        raise DataError('Purchasing inference requires saved program outcomes')
    data = programs.copy()
    if program_cohort is not None and not data.empty:
        join = [c for c in (*CASE, 'target_quantity', 'partition') if c in program_cohort]
        extras = [c for c in ('feature_start_us', 'start_us', 'deadline_us', 'start_ns', 'deadline_ns') if c not in data and c in program_cohort]
        if extras:
            if program_cohort.duplicated(join).any():
                raise DataError('Program window metadata must have unique identities')
            data = data.merge(program_cohort[join+extras], on=join, how='left', validate='many_to_one')
    if data.empty:
        return data
    if not required.issubset(data):
        raise DataError('Program outcomes lack matching target/scenario or actual information intervals')
    if data[list(required)].isna().any().any():
        raise DataError('Program outcome identity and obligation cannot be missing')
    for col in SCENARIO:
        data[col] = _finite(data[col], col)
    if (data.target_quantity <= 0).any() or (data[list(SCENARIO)[1:]] < 0).any().any():
        raise DataError('Target must be positive; fee/risk scenarios cannot be negative')
    for col in CASE:
        data[col] = data[col].astype(str)
    if any(data[col].str.contains('|', regex=False).any() for col in CASE):
        raise DataError('Case identifiers cannot contain the identity separator')
    data['case_id'] = data.fold_id + '|' + data.program_id
    data['completed'] = data.completed.map(_boolean)
    if data.duplicated([*SCENARIO, 'partition', 'case_id', 'policy']).any():
        raise DataError('A policy duplicated a target/scenario market case')
    for col in ('executed_quantity', 'remaining_quantity'):
        data[col] = _finite(data[col], col)
    if ((data.executed_quantity < 0) | (data.remaining_quantity < 0)).any():
        raise DataError('Executed/residual obligations cannot be negative')
    if not np.allclose(data.executed_quantity+data.remaining_quantity, data.target_quantity, rtol=1e-10, atol=1e-8):
        raise DataError('Executed plus residual target obligation fails')
    if not np.array_equal(data.completed, data.remaining_quantity.eq(0)):
        raise DataError('A completed outcome must have exactly zero residual quantity')
    return data


def _waiting_tables(group, ids, fills, scenario):
    waiting = group.copy()
    if fills is not None and {'start_ns', 'deadline_ns'}.issubset(waiting):
        for index, outcome in waiting.iterrows():
            mask = np.ones(len(fills), dtype=bool)
            for col in (*SCENARIO, *CASE, 'policy'):
                if col not in fills:
                    raise DataError('Waiting fill records lack the exact scenario/case identity')
                mask &= fills[col].astype(str).eq(str(outcome[col])).to_numpy()
            value = waiting_exposure_from_fills(outcome.to_dict(), fills.loc[mask])
            for name in WAITING_FIELDS:
                if name in waiting and pd.notna(outcome[name]) and not np.isclose(float(outcome[name]), value[name], rtol=1e-9, atol=1e-8, equal_nan=True):
                    raise DataError('Saved waiting exposure differs from exact native fill integration')
                waiting.loc[index, name] = value[name]
    cases, summary = [], []
    for _, row in waiting.iterrows():
        item = dict(scenario, case_id=row.case_id, day=row.day, policy=row.policy,
            completed=bool(row.completed), in_common_completed_cohort=row.case_id in ids,
            residual_quantity=float(row.remaining_quantity),
            timing_bps=float(row['timing_bps']) if 'timing_bps' in row else np.nan,
            exposure_scope='new target residual and newly acquired holdings; existing portfolio/options not observed')
        for field in WAITING_FIELDS:
            item[field] = float(row[field]) if field in row and pd.notna(row[field]) else np.nan
        cases.append(item)
    for policy, rows in waiting.groupby('policy', sort=True):
        for cohort, chosen in [('all_eligible_cases', rows),
                               ('all_policy_common_completed', rows[rows.case_id.isin(ids)])]:
            if not len(chosen):
                continue
            record = dict(scenario, policy=policy, waiting_cohort=cohort,
                          cases=len(chosen), source_dates=chosen.day.nunique())
            for name in WAITING_FIELDS:
                if name in chosen:
                    values = pd.to_numeric(chosen[name], errors='coerce')
                    valid = pd.DataFrame(dict(day=chosen.day, value=values)).dropna()
                    record['mean_'+name] = float(valid.groupby('day').value.mean().mean()) if len(valid) else np.nan
                    record['observed_'+name] = len(valid)
            summary.append(record)
    return cases, summary


def analyze_purchasing_risk(programs, program_cohort=None, fills=None, contrasts=None,
                           config=None, policies=POLICIES):
    """Return reproducible TEST-only common-completion, cost and tail tables.

    ``fills`` may be omitted when the engine has saved its exact native-clock
    waiting fields.  TRAIN/validation outcomes remain engine diagnostics; they
    cannot be relabeled as out-of-sample cost or risk evidence here.
    """
    cfg = (config or InferenceConfig()).validate()
    pairs = tuple(DEFAULT_CONTRASTS if contrasts is None else contrasts)
    policy_names = tuple(policies)
    if (len(set(policy_names)) != len(policy_names) or 'twap' not in policy_names
            or len(policy_names) < 2 or len(policy_names) > 20
            or len(set(pairs)) != len(pairs)
            or any(len(pair) != 2 or pair[0] == pair[1] or not set(pair).issubset(policy_names) for pair in pairs)):
        raise DataError('Declare distinct policies and prespecified directed contrasts')
    data = _prepare_programs(programs, program_cohort)
    names = ('completion', 'common_completed_cases', 'information_components',
             'paired_case_differences', 'hypothesis_tests', 'exploratory_all_pairs',
             'cvar', 'paired_cvar_differences', 'waiting_summary', 'waiting_cases',
             'all_case_deadline_marked_losses')
    if data.empty:
        return dict(tables={name: pd.DataFrame() for name in names},
                    parameters=dict(version=VERSION, config=asdict(cfg), status='no_program_outcomes'))
    data = data[data.partition.eq('development_holdout')].copy()
    missing_metrics = set(cfg.metrics)-set(data)
    if missing_metrics:
        raise DataError('Prespecified acquisition outcome metric is unavailable: '+','.join(sorted(missing_metrics)))
    outputs = {name: [] for name in names}
    for scenario_key, group in data.groupby(list(SCENARIO), sort=True):
        scenario = dict(zip(SCENARIO, scenario_key))
        if set(group.policy) != set(policy_names):
            raise DataError('Every scenario must retain every declared policy outcome')
        cases = group[['case_id', 'day', 'feature_start_us', 'start_us', 'deadline_us']].drop_duplicates()
        if cases.case_id.duplicated().any():
            raise DataError('Compared policies do not share identical actual market windows')
        if cases.duplicated(['day', 'feature_start_us', 'start_us', 'deadline_us']).any():
            raise DataError('One physical TEST window was repeated under another fold/case identity')
        counts = group.groupby('case_id').policy.nunique()
        if not counts.eq(len(policy_names)).all():
            raise DataError('A market window is missing declared policy outcomes')
        for col in ('target_quantity', 'arrival_midpoint', 'terminal_midpoint', 'research_cash_budget'):
            if col in group and group.groupby('case_id')[col].nunique(dropna=False).gt(1).any():
                raise DataError('Paired policies changed the target, reference price or budget')
        completion = group.groupby('case_id').completed.all()
        ids = set(completion[completion].index)
        common = group[group.case_id.isin(ids)].copy()
        components = information_components(cases)
        component_map = components.set_index('case_id').information_component
        # Build components using ALL eligible cases before common-completion
        # selection. An incomplete bridging window cannot manufacture independence.
        for policy, rows in group.groupby('policy', sort=True):
            outputs['completion'].append(dict(scenario, policy=policy, programs=len(rows),
                completed_programs=int(rows.completed.sum()), completion_rate=float(rows.completed.mean()),
                residual_quantity=float(rows.remaining_quantity.sum()),
                common_completed_cases=len(ids), common_completed_dates=common.day.nunique(),
                all_test_dates=rows.day.nunique()))
        for row in cases.to_dict('records'):
            outputs['common_completed_cases'].append(dict(scenario, **row,
                all_policies_completed=row['case_id'] in ids))
        for row in components.to_dict('records'):
            outputs['information_components'].append(dict(scenario, **row,
                in_common_completed_cohort=row['case_id'] in ids))
        waiting_cases, waiting_summary = _waiting_tables(group, ids, fills, scenario)
        outputs['waiting_cases'].extend(waiting_cases)
        outputs['waiting_summary'].extend(waiting_summary)
        for row in group.to_dict('records'):
            outputs['all_case_deadline_marked_losses'].append(dict(scenario,
                case_id=row['case_id'], day=row['day'], policy=row['policy'], completed=row['completed'],
                executed_quantity=row['executed_quantity'], remaining_quantity=row['remaining_quantity'],
                executed_shortfall_bps=row.get('executed_shortfall_bps', np.nan),
                unfinished_mark_bps=row.get('unfinished_mark_bps', np.nan),
                marked_shortfall_bps=row.get('marked_shortfall_bps', np.nan),
                in_common_completed_cohort=row['case_id'] in ids,
                scope='all eligible cases, residual marked at deadline; an opportunity mark is not a completed purchase or fill'))
        if not ids:
            for model, reference in pairs:
                outputs['hypothesis_tests'].append(dict(scenario, model=model, reference_policy=reference,
                    metric=cfg.primary_metric, clustering='TEST_date', paired_cases=0,
                    source_dates=0, conditional_p_value=np.nan, evidence_status='unavailable_no_all_policy_completed_targets'))
            continue
        for metric in cfg.metrics:
            common[metric] = _finite(common[metric], metric)
            tail_scores = {}
            for policy, rows in common.groupby('policy', sort=True):
                rows = rows.sort_values('case_id')
                for weighting in ('equal_case', 'equal_date'):
                    weights = None if weighting == 'equal_case' else date_balanced_weights(rows.day)
                    for alpha in cfg.cvar_levels:
                        value = empirical_cvar(rows[metric], alpha, weights, rows.day)
                        value.update(scenario, policy=policy, metric=metric, weighting=weighting,
                            common_completed_cases=len(rows),
                            tail_status='descriptive_sparse_tail' if value['kish_equivalent_tail_cases'] < cfg.minimum_tail_equivalent_cases or value['source_dates'] < cfg.minimum_exploratory_dates else 'descriptive_empirical_tail_not_confirmation',
                            cvar_ci_low=np.nan, cvar_ci_high=np.nan,
                            cvar_ci_status='unavailable_insufficient_independent_dates' if value['source_dates'] < cfg.minimum_exploratory_dates else 'not_estimated_no_tail_bootstrap_claim')
                        outputs['cvar'].append(value)
                        tail_scores[(policy, weighting, alpha)] = value
            for model, reference in pairs:
                for weighting in ('equal_case', 'equal_date'):
                    for alpha in cfg.cvar_levels:
                        a, b = tail_scores[(model, weighting, alpha)], tail_scores[(reference, weighting, alpha)]
                        outputs['paired_cvar_differences'].append(dict(scenario, model=model,
                            reference_policy=reference, metric=metric, weighting=weighting, alpha=alpha,
                            common_completed_cases=len(ids), source_dates=common.day.nunique(),
                            delta_cvar=float(a['cvar']-b['cvar']), delta_var=float(a['var']-b['var']),
                            delta_cvar_scope='difference of two CVaRs on identical completed market cases; not CVaR of paired differences',
                            confidence_interval_status='unavailable_insufficient_independent_dates' if common.day.nunique() < cfg.minimum_exploratory_dates else 'not_estimated_no_tail_bootstrap_claim'))
            if metric not in cfg.test_metrics:
                continue
            for family_name, family_pairs in [('prespecified', pairs),
                    ('exploratory_all_pairs', tuple(itertools.combinations(policy_names, 2)))]:
                records = []
                for model, reference in family_pairs:
                    a = common[common.policy.eq(model)].set_index('case_id').sort_index()
                    b = common[common.policy.eq(reference)].set_index('case_id').reindex(a.index)
                    if set(a.index) != set(b.index) or not a.day.eq(b.day).all():
                        raise DataError('Paired inference lost exact same-case alignment')
                    differences = a[metric].to_numpy()-b[metric].to_numpy()
                    weights = date_balanced_weights(a.day)
                    if family_name == 'prespecified':
                        for identity, day, delta in zip(a.index, a.day, differences):
                            outputs['paired_case_differences'].append(dict(scenario, model=model,
                                reference_policy=reference, metric=metric, case_id=identity, day=day,
                                delta=float(delta), information_component=component_map.loc[identity]))
                    for clustering, labels in [('TEST_date', a.day.to_numpy()),
                            ('connected_full_information_window_conditional', component_map.reindex(a.index).to_numpy())]:
                        test = exact_cluster_signflip(differences, labels, weights,
                                                     cfg.exact_signflip_cluster_bound)
                        dates = a.day.nunique()
                        status = ('insufficient_independent_dates' if dates < cfg.minimum_exploratory_dates
                                  else 'exploratory_development_dates_not_confirmation')
                        interval = (date_cluster_bootstrap_ci(differences, a.day, cfg) if clustering == 'TEST_date'
                                    else dict(ci_low=np.nan, ci_high=np.nan, confidence=cfg.confidence,
                                              ci_status='not_a_date_generalization_interval'))
                        primary = (metric == cfg.primary_metric and scenario['target_quantity'] == cfg.primary_quantity
                                   and scenario['risk_bps'] == cfg.primary_risk_bps
                                   and scenario['fee_per_child'] == cfg.primary_fee
                                   and clustering == 'TEST_date' and family_name == 'prespecified')
                        records.append(dict(scenario, model=model, reference_policy=reference,
                            metric=metric, clustering=clustering, source_dates=dates,
                            contrast_family=family_name, primary_inference_family=primary,
                            **test, **interval, evidence_status=status,
                            no_causal_market_impact_identified=True))
                table = pd.DataFrame(records)
                for clustering in table.clustering.unique():
                    mask = table.clustering.eq(clustering)
                    table.loc[mask, 'holm_adjusted_conditional_p'] = holm_adjust(table.loc[mask, 'conditional_p_value'])
                    table.loc[mask, 'multiplicity_family_size'] = int(mask.sum())
                output = 'hypothesis_tests' if family_name == 'prespecified' else 'exploratory_all_pairs'
                outputs[output].extend(table.to_dict('records'))
    return dict(tables={name: pd.DataFrame(rows) for name, rows in outputs.items()},
        parameters=dict(version=VERSION, config=asdict(cfg), policies=list(policy_names),
            prespecified_contrasts=[list(pair) for pair in pairs],
            primary_outcome='arrival-midpoint displayed-quote acquisition shortfall, not causal impact',
            inference='date-level paired sign flips primary; connected full-information conditional sensitivity',
            p_value_assumptions='independent clusters and joint sign symmetry under the null; unverified by replay',
            multiplicity='Holm separately per scenario, outcome metric, contrast family and clustering; primary family explicitly flagged',
            tail_scope='identical all-policy-completed target cases only; no pooling targets, fees, risk scenarios or policies as market samples',
            waiting_scope='new target residual and newly acquired holdings only; no observed external portfolio Greeks',
            source_fields_modified=False, model_fits=0, broker_contacted=False))
