"""Date inference with separate all-started, marked and completed cohorts.

Partial executed legs never enter a fulfilled-purchase cost distribution.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import re
import numpy as np
import pandas as pd
from .python_data import DataError
from .purchasing_inference import (POLICIES, DEFAULT_CONTRASTS, empirical_cvar,
    date_balanced_weights, holm_adjust, information_components)
from .timestamp_purchasing_inference import exact_cluster_signflip

VERSION = 'daily-gap-all-started-date-inference-v1'
SCENARIO = ('track', 'target_quantity', 'risk_bps', 'fee_per_child')
ALL_METRICS = ('completed_target', 'completion_fraction', 'residual_fraction',
    'target_wait_area_seconds', 'remaining_squared_seconds', 'held_exposure_seconds')
COST_COHORTS = {'common_observed_deadline_mark': 'marked_shortfall_bps',
    'conditional_all_policy_completed': 'executed_shortfall_bps'}
MODEL_POLICIES = frozenset(p for p in POLICIES if p.startswith(('power_', 'flex_')))


@dataclass(frozen=True)
class GapInferenceConfig:
    cvar_levels: tuple = (.90, .95, .99)
    primary_quantity: float = 200.
    primary_risk_bps: float = 0.
    primary_fee: float = 0.
    minimum_dates: int = 5
    minimum_tail_cases: float = 5.
    bootstrap_replicates: int = 5000
    bootstrap_seed: int = 20261111
    confidence: float = .95
    enable_bootstrap: bool = True
    exact_date_bound: int = 20

    def validate(self):
        for name in ('primary_quantity', 'primary_risk_bps', 'primary_fee', 'minimum_tail_cases'):
            value = getattr(self, name)
            if isinstance(value, (bool, str)) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise DataError('Finite nonnegative inference settings required')
        if self.primary_quantity <= 0 or self.minimum_tail_cases <= 0:
            raise DataError('Quantity and tail support must be positive')
        if (type(self.cvar_levels) is not tuple or not self.cvar_levels or
                len(set(self.cvar_levels)) != len(self.cvar_levels) or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x < 1 for x in self.cvar_levels)):
            raise DataError('Invalid CVaR probabilities')
        if (type(self.minimum_dates) is not int or self.minimum_dates < 5 or
                type(self.bootstrap_replicates) is not int or not 100 <= self.bootstrap_replicates <= 20000 or
                type(self.bootstrap_seed) is not int or not 0 <= self.bootstrap_seed <= 2**32-1 or
                type(self.enable_bootstrap) is not bool or type(self.exact_date_bound) is not int or
                not 1 <= self.exact_date_bound <= 20 or isinstance(self.confidence, bool) or
                not isinstance(self.confidence, (int, float)) or not .5 < self.confidence < 1):
            raise DataError('Invalid bounded date-inference configuration')
        return self


def _finite(values, label):
    a = np.asarray(values, dtype=object)
    if a.ndim != 1 or any(isinstance(v, (bool, np.bool_)) for v in a):
        raise DataError(label+' must be finite numeric observations')
    try:
        result = a.astype(float)
    except (ValueError, TypeError):
        raise DataError(label+' must be finite numeric observations') from None
    if not np.isfinite(result).all():
        raise DataError(label+' must be finite numeric observations')
    return result


def _integer(value):
    if isinstance(value, (bool, float, np.floating)) or not re.fullmatch(r'0|[1-9][0-9]{0,21}', str(value)):
        raise DataError('Original counters must remain exact canonical integers')
    return int(value)


def _flags(values, label):
    if not values.map(lambda v: isinstance(v, (bool, np.bool_))).all():
        raise DataError(label+' requires explicit booleans')
    return values.astype(bool)


def _date_mean(values, dates):
    return float(pd.DataFrame(dict(value=values, day=dates)).groupby('day', sort=True).value.mean().mean())


def _primary(scenario, cfg):
    return (scenario['target_quantity'] == cfg.primary_quantity and
        scenario['risk_bps'] == cfg.primary_risk_bps and scenario['fee_per_child'] == cfg.primary_fee)


def _prepare(outcomes, policies):
    required = set(SCENARIO) | {'day', 'program_id', 'policy', 'completed', 'executed_quantity',
        'remaining_quantity', 'start_us', 'deadline_us', 'start_ns', 'deadline_ns', 'arrival_midpoint',
        'qualified_terminal_quote_available', 'terminal_midpoint', 'terminal_mark_grid_id',
        'terminal_mark_us', 'terminal_mark_ns', 'research_principal', 'research_fees',
        'executed_shortfall_bps', 'marked_shortfall_bps', 'unfilled_quantity_seconds',
        'unfilled_squared_quantity_seconds', 'held_quantity_seconds', 'model_eligible_decisions',
        'model_active_decisions', 'model_available_decisions', 'feature_available_decisions',
        'fallback_decisions', 'total_decisions', 'cancellation_count',
        'case_model_eligible', 'case_model_eligible_snapshots', 'case_feature_qualified_snapshots',
        'case_causal_model_available_snapshots', 'component_history_start_us', 'component_end_us'}
    if not isinstance(outcomes, pd.DataFrame) or not outcomes.columns.is_unique or not required.issubset(outcomes):
        raise DataError('Complete all-started outcomes and explicit mark/model evidence required')
    if len(outcomes) > 2_000_000:
        raise DataError('Analyze bounded scenario batches')
    d = outcomes.copy(deep=True)
    if d.empty:
        return d
    for col in ('track', 'day', 'program_id', 'policy'):
        if not d[col].map(lambda x: type(x) is str and bool(x)).all():
            raise DataError('Outcome identities must remain nonempty strings')
    if not set(d.policy).issubset(policies):
        raise DataError('Unknown policy')
    if not set(d.track).issubset({'strict_history', 'discrete_snapshot'}):
        raise DataError('Unknown declared research track')
    d['completed'] = _flags(d.completed, 'Completion')
    d['qualified_terminal_quote_available'] = _flags(d.qualified_terminal_quote_available, 'Deadline availability')
    d['case_model_eligible'] = _flags(d.case_model_eligible, 'Independent case model eligibility')
    numeric = ('target_quantity', 'risk_bps', 'fee_per_child', 'executed_quantity', 'remaining_quantity',
        'arrival_midpoint', 'research_principal', 'research_fees', 'executed_shortfall_bps',
        'unfilled_quantity_seconds', 'unfilled_squared_quantity_seconds', 'held_quantity_seconds')
    for col in numeric:
        d[col] = _finite(d[col], col)
    for col in ('marked_shortfall_bps', 'terminal_midpoint'):
        try:
            d[col] = pd.to_numeric(d[col], errors='raise')
        except (ValueError, TypeError):
            raise DataError('Optional mark values must be numeric or unavailable') from None
    if ((d.target_quantity <= 0).any() or (d.arrival_midpoint <= 0).any() or
            (d[['risk_bps', 'fee_per_child', 'executed_quantity', 'remaining_quantity', 'research_fees']] < 0).any().any()):
        raise DataError('Invalid fixed purchase obligation')
    if not np.allclose(d.executed_quantity+d.remaining_quantity, d.target_quantity, rtol=1e-10, atol=1e-8):
        raise DataError('Quantities do not reconcile')
    if not np.array_equal(d.completed, d.remaining_quantity.eq(0)):
        raise DataError('Completion must mean zero remaining quantity')
    if d.duplicated([*SCENARIO, 'day', 'program_id', 'policy']).any():
        raise DataError('Repeated policy outcome')
    for col in ('model_eligible_decisions', 'model_active_decisions', 'model_available_decisions',
            'feature_available_decisions', 'fallback_decisions', 'total_decisions', 'cancellation_count',
            'case_model_eligible_snapshots', 'case_feature_qualified_snapshots', 'case_causal_model_available_snapshots'):
        d[col] = d[col].map(_integer)
    if ((d.model_active_decisions > d.model_eligible_decisions).any() or
            (d.model_eligible_decisions > d.total_decisions).any() or
            (d.fallback_decisions > d.total_decisions).any()):
        raise DataError('Model/fallback counters contradict decisions')
    if (not np.array_equal(d.case_model_eligible, d.case_model_eligible_snapshots.gt(0)) or
            (d.case_model_eligible_snapshots > d.case_feature_qualified_snapshots).any() or
            (d.case_model_eligible_snapshots > d.case_causal_model_available_snapshots).any()):
        raise DataError('Independent case eligibility must reconcile to joint potential snapshots')
    for col in ('case_model_eligible', 'case_model_eligible_snapshots',
            'case_feature_qualified_snapshots', 'case_causal_model_available_snapshots',
            'component_history_start_us', 'component_end_us'):
        if d.groupby([*SCENARIO, 'day', 'program_id'])[col].nunique(dropna=False).gt(1).any():
            raise DataError('All policies must share outcome-independent case eligibility and footprint')
    for col in ('expected_price_change_bps', 'learned_price_models'):
        if col in d and not pd.to_numeric(d[col], errors='coerce').eq(0).all():
            raise DataError('Frozen zero directional forecast required')
    footprints = []
    for row in d.to_dict('records'):
        start, end = _integer(row['start_ns']), _integer(row['deadline_ns'])
        wall, nominal = _integer(row['start_us']), _integer(row['deadline_us'])
        if end-start != 10_000_000_000 or nominal-wall != 10_000_000:
            raise DataError('Original fixed native10s deadline required')
        beginning = _integer(row['component_history_start_us'])
        ending = _integer(row['component_end_us'])
        if beginning < 0 or beginning > wall-10_000_000 or ending < nominal:
            raise DataError('Invalid information footprint')
        footprints.append((str(beginning), str(ending)))
        q, m0 = row['target_quantity'], row['arrival_midpoint']
        shortfall = 10000*(row['research_principal']+row['research_fees']-row['executed_quantity']*m0)/(q*m0)
        if not np.isclose(shortfall, row['executed_shortfall_bps'], rtol=1e-8, atol=1e-7):
            raise DataError('Fixed-target executed cash shortfall does not reconcile')
        if row['qualified_terminal_quote_available']:
            terminal = _finite([row['terminal_midpoint']], 'Terminal midpoint')[0]
            if (terminal <= 0 or type(row['terminal_mark_grid_id']) is not str or
                    not row['terminal_mark_grid_id'] or _integer(row['terminal_mark_ns']) != end):
                raise DataError('Mark requires actual qualified exact-native-deadline quote')
            if not wall <= _integer(row['terminal_mark_us']) <= ending:
                raise DataError('Terminal receipt outside information footprint')
            marked = shortfall+10000*row['remaining_quantity']*(terminal-m0)/(q*m0)
            if not np.isfinite(row['marked_shortfall_bps']) or not np.isclose(marked, row['marked_shortfall_bps'], rtol=1e-8, atol=1e-7):
                raise DataError('Opportunity mark must retain unresolved target')
        elif not pd.isna(row['marked_shortfall_bps']):
            raise DataError('Missing quote must remain unmarked, even for completed targets')
        area, squared, held = (row[n] for n in ('unfilled_quantity_seconds', 'unfilled_squared_quantity_seconds', 'held_quantity_seconds'))
        if (min(area, squared, held) < -1e-8 or area > 10*q+1e-7 or squared > 10*q*q+1e-7 or
                not np.isclose(area+held, 10*q, rtol=1e-10, atol=1e-7)):
            raise DataError('Waiting areas must include unresolved target through deadline')
    d['inference_component_start_us'] = [x[0] for x in footprints]
    d['inference_component_end_us'] = [x[1] for x in footprints]
    d['completed_target'] = d.completed.astype(float)
    d['completion_fraction'] = d.executed_quantity/d.target_quantity
    d['residual_fraction'] = d.remaining_quantity/d.target_quantity
    d['target_wait_area_seconds'] = d.unfilled_quantity_seconds/d.target_quantity
    d['remaining_squared_seconds'] = d.unfilled_squared_quantity_seconds/d.target_quantity**2
    d['held_exposure_seconds'] = d.held_quantity_seconds/d.target_quantity
    d['case_id'] = [str(day)+'|'+str(pid) for day, pid in zip(d.day, d.program_id)]
    sets = [set(rows.case_id) for _, rows in d.groupby(list(SCENARIO), sort=True)]
    if any(value != sets[0] for value in sets):
        raise DataError('Tracks and scenarios must retain identical started case identities')
    for col in ('start_us', 'deadline_us', 'start_ns', 'deadline_ns', 'arrival_midpoint',
            'qualified_terminal_quote_available', 'terminal_midpoint', 'terminal_mark_grid_id',
            'terminal_mark_ns', 'terminal_mark_us'):
        if d.groupby('case_id')[col].nunique(dropna=False).gt(1).any():
            raise DataError('Tracks or scenarios changed the shared market opportunity')
    physical = d.drop_duplicates('case_id')
    if physical.duplicated(['day', 'start_us', 'start_ns', 'deadline_ns']).any():
        raise DataError('One physical obligation was duplicated under another case identity')
    return d


def _model_support(a, b, model, reference):
    eligible = a.case_model_eligible.to_numpy(bool) & b.case_model_eligible.to_numpy(bool)
    active = np.zeros(len(a), bool)
    for name, rows in ((model, a), (reference, b)):
        if name in MODEL_POLICIES:
            active |= rows.model_active_decisions.to_numpy() > 0
    return eligible, active


def _bootstrap_cvar(values, inverse, multiplicity, counts, alpha):
    order = np.argsort(-values, kind='stable')
    values, labels = values[order], inverse[order]
    result = np.empty(len(multiplicity)); mass = 1-float(alpha); D = len(counts)
    for first in range(0, len(multiplicity), 128):
        weights = multiplicity[first:first+128, labels]/(D*counts[labels])
        before = np.cumsum(weights, axis=1)-weights
        allocation = np.minimum(weights, np.maximum(0., mass-before))
        result[first:first+128] = (allocation*values).sum(axis=1)/mass
    return result


def paired_date_bootstrap(a, b, dates, model_eligible, *, config=None, alpha=None, tail_support=None):
    """Paired date resampling; fallback dates cannot manufacture model support."""
    cfg = (config or GapInferenceConfig()).validate()
    a, b = _finite(a, 'Bootstrap losses'), _finite(b, 'Bootstrap losses')
    day, eligible = np.asarray(dates, dtype=str), np.asarray(model_eligible)
    if (not len(a) or len(a) != len(b) or day.ndim != 1 or len(day) != len(a) or
            eligible.ndim != 1 or len(eligible) != len(a) or eligible.dtype != bool):
        raise DataError('Aligned losses, dates and boolean eligibility required')
    unique, inverse, counts = np.unique(day, return_inverse=True, return_counts=True)
    model_dates = len(set(day[eligible]))
    base = dict(ci_low=np.nan, ci_high=np.nan, confidence=cfg.confidence,
        bootstrap_replicates=0, bootstrap_seed=cfg.bootstrap_seed,
        source_dates=len(unique), model_eligible_dates=model_dates)
    if not cfg.enable_bootstrap:
        return dict(base, ci_status='not_requested')
    if len(unique) < cfg.minimum_dates or model_dates < cfg.minimum_dates:
        return dict(base, ci_status='unavailable_insufficient_dates_or_model_eligible_dates')
    if alpha is not None:
        if alpha not in cfg.cvar_levels or not tail_support or len(tail_support) != 2:
            raise DataError('Tail intervals need declared alpha and both tail-support records')
        if any(value['tail_observed_dates'] < cfg.minimum_dates or
                value['tail_effective_cases'] < cfg.minimum_tail_cases or
                value['kish_equivalent_tail_cases'] < cfg.minimum_tail_cases for value in tail_support):
            return dict(base, ci_status='unavailable_sparse_observed_tail_support')
    draws = np.random.default_rng(cfg.bootstrap_seed).integers(0, len(unique), size=(cfg.bootstrap_replicates, len(unique)))
    if alpha is None:
        means = np.array([np.mean((a-b)[inverse == i]) for i in range(len(unique))])
        sample = means[draws].mean(axis=1)
    else:
        multiplicity = np.column_stack([(draws == i).sum(axis=1) for i in range(len(unique))])
        sample = (_bootstrap_cvar(a, inverse, multiplicity, counts, alpha)-
                  _bootstrap_cvar(b, inverse, multiplicity, counts, alpha))
    low, high = np.quantile(sample, [(1-cfg.confidence)/2, (1+cfg.confidence)/2])
    return dict(base, ci_low=float(low), ci_high=float(high), bootstrap_replicates=cfg.bootstrap_replicates,
        ci_status='exploratory_paired_date_percentile_bootstrap_not_confirmation',
        bootstrap_estimand='difference_of_policy_CVaRs_not_CVaR_of_paired_differences' if alpha is not None else 'equal_date_mean_paired_difference')


def analyze_daily_gap_purchasing(outcomes, *, config=None, policies=POLICIES, contrasts=DEFAULT_CONTRASTS):
    """Analyze one or many scenario batches, without pooling distinct runs.

    Call separately for the main sampled cohort and all-candidate sensitivity.
    A caller may concatenate the returned tables from disjoint scenario batches.
    """
    cfg = (config or GapInferenceConfig()).validate()
    names, pairs = tuple(policies), tuple(contrasts)
    if (len(names) != 9 or set(names) != set(POLICIES) or len(set(pairs)) != len(pairs) or
            set(pairs) != set(DEFAULT_CONTRASTS) or
            any(len(x) != 2 or x[0] == x[1] or not set(x).issubset(names) for x in pairs)):
        raise DataError('Retain all nine policies and distinct directed contrasts')
    data = _prepare(outcomes, names)
    outputs = {name: [] for name in ('policy_summary', 'daily_policy_summary', 'case_coverage',
        'information_components', 'model_coverage', 'paired_case_differences',
        'daily_paired_effects', 'hypothesis_tests', 'cvar', 'daily_cvar',
        'paired_cvar_differences', 'comparison_guard')}
    if data.empty:
        return dict(tables={**{name: pd.DataFrame() for name in outputs}, 'all_started_cases': data},
            parameters=dict(version=VERSION, config=asdict(cfg), status='no_outcomes'))
    for key, group in data.groupby(list(SCENARIO), sort=True):
        scenario = dict(zip(SCENARIO, key)); date_count = group.day.nunique()
        if set(group.policy) != set(names) or not group.groupby('case_id').policy.nunique().eq(len(names)).all():
            raise DataError('Every started obligation must retain every policy, including failures')
        for field in ('day', 'start_us', 'deadline_us', 'start_ns', 'deadline_ns', 'arrival_midpoint',
                'qualified_terminal_quote_available', 'terminal_midpoint', 'terminal_mark_grid_id',
                'terminal_mark_ns', 'terminal_mark_us'):
            if group.groupby('case_id')[field].nunique(dropna=False).gt(1).any():
                raise DataError('Policies changed shared source-window or deadline-mark evidence')
        cases = []
        for case, rows in group.groupby('case_id', sort=True):
            first = rows.iloc[0]
            item = dict(scenario, case_id=case, day=first.day, program_id=first.program_id,
                all_policies_completed=bool(rows.completed.all()),
                common_qualified_deadline_mark=bool(rows.qualified_terminal_quote_available.all()),
                feature_start_us=str(min(map(int, rows.inference_component_start_us))), start_us=first.start_us,
                deadline_us=str(max(map(int, rows.inference_component_end_us))), nominal_deadline_us=first.deadline_us)
            cases.append(item); outputs['case_coverage'].append(item)
        case_table = pd.DataFrame(cases)
        for row in information_components(case_table).to_dict('records'):
            outputs['information_components'].append(dict(scenario, **row,
                scope='overlap_diagnostic_only_no_component_permutations'))
        ids = {'all_started': set(case_table.case_id),
            'common_observed_deadline_mark': set(case_table.loc[case_table.common_qualified_deadline_mark, 'case_id']),
            'conditional_all_policy_completed': set(case_table.loc[case_table.all_policies_completed, 'case_id'])}
        by_policy = {policy: rows.set_index('case_id', drop=False).sort_index()
            for policy, rows in group.groupby('policy', sort=True)}
        for policy, rows in by_policy.items():
            summary = dict(scenario, policy=policy, programs=len(rows), all_started_dates=date_count,
                completed_programs=int(rows.completed.sum()), raw_completed_target_rate=float(rows.completed.mean()),
                common_completed_cases=len(ids['conditional_all_policy_completed']),
                common_marked_cases=len(ids['common_observed_deadline_mark']),
                model_eligible_dates=rows.loc[rows.case_model_eligible, 'day'].nunique(),
                model_active_dates=rows.loc[rows.model_active_decisions.gt(0), 'day'].nunique())
            for metric in ALL_METRICS:
                summary['mean_'+metric] = _date_mean(rows[metric], rows.day)
            outputs['policy_summary'].append(summary)
            for day, one in rows.groupby('day', sort=True):
                daily = dict(summary, day=day, programs=len(one), completed_programs=int(one.completed.sum()),
                    raw_completed_target_rate=float(one.completed.mean()))
                for metric in ALL_METRICS:
                    daily['mean_'+metric] = float(one[metric].mean())
                for cohort, metric in COST_COHORTS.items():
                    selected = one[one.case_id.isin(ids[cohort])]
                    daily[cohort+'_cases'] = len(selected)
                    daily[cohort+'_mean_bps'] = float(selected[metric].mean()) if len(selected) else np.nan
                outputs['daily_policy_summary'].append(daily)
                outputs['model_coverage'].append(dict(scenario, day=day, policy=policy, programs=len(one),
                    model_eligible_cases=int(one.case_model_eligible.sum()),
                    case_model_eligible_snapshots=int(one.case_model_eligible_snapshots.sum()),
                    case_feature_qualified_snapshots=int(one.case_feature_qualified_snapshots.sum()),
                    case_causal_model_available_snapshots=int(one.case_causal_model_available_snapshots.sum()),
                    model_active_cases=int(one.model_active_decisions.gt(0).sum()),
                    model_eligible_decisions=int(one.model_eligible_decisions.sum()),
                    model_active_decisions=int(one.model_active_decisions.sum()),
                    model_available_decisions=int(one.model_available_decisions.sum()),
                    feature_available_decisions=int(one.feature_available_decisions.sum()),
                    fallback_decisions=int(one.fallback_decisions.sum()), total_decisions=int(one.total_decisions.sum()),
                    cancellation_count=int(one.cancellation_count.sum()),
                    model_active_fraction=float(one.model_active_decisions.sum()/one.total_decisions.sum()) if one.total_decisions.sum() else np.nan))
        cohort_metrics = {'all_started': ALL_METRICS,
            **{name: (metric,) for name, metric in COST_COHORTS.items()}}
        for cohort, metrics in cohort_metrics.items():
            selected_ids = ids[cohort]
            for metric in metrics:
                tails = {}
                if cohort in COST_COHORTS:
                    for policy, rows in by_policy.items():
                        selected = rows[rows.case_id.isin(selected_ids)]
                        for weighting in ('equal_date', 'equal_case'):
                            for alpha in cfg.cvar_levels:
                                info = dict(scenario, policy=policy, cohort=cohort, metric=metric,
                                    weighting=weighting, alpha=alpha, common_cases=len(selected),
                                    all_started_cases=len(case_table), all_started_dates=date_count,
                                    model_eligible_dates=selected.loc[selected.case_model_eligible, 'day'].nunique(),
                                    model_active_dates=selected.loc[selected.model_active_decisions.gt(0), 'day'].nunique())
                                if len(selected):
                                    weights = date_balanced_weights(selected.day) if weighting == 'equal_date' else None
                                    value = empirical_cvar(selected[metric], alpha, weights, selected.day)
                                    info.update(value, tail_status='descriptive_sparse_tail' if
                                        value['source_dates'] < cfg.minimum_dates or value['tail_observed_dates'] < cfg.minimum_dates or
                                        value['tail_effective_cases'] < cfg.minimum_tail_cases else 'descriptive_empirical_tail_not_confirmation')
                                    tails[(policy, weighting, alpha)] = value
                                else:
                                    info.update(observations=0, source_dates=0, var=np.nan, cvar=np.nan,
                                        empirical_mean=np.nan, tail_probability=1-alpha,
                                        tail_observed_cases=0, tail_observed_dates=0,
                                        tail_effective_cases=np.nan, tail_effective_dates=np.nan,
                                        effective_cases=0., effective_dates=0., kish_equivalent_tail_cases=0.,
                                        tail_status='unavailable_no_common_cases')
                                outputs['cvar'].append(info)
                        for day in sorted(group.day.unique()):
                            one = selected[selected.day.eq(day)]
                            for alpha in cfg.cvar_levels:
                                info = dict(scenario, day=day, policy=policy, cohort=cohort, metric=metric,
                                    alpha=alpha, observations=len(one), source_dates=int(bool(len(one))))
                                if len(one):
                                    info.update(empirical_cvar(one[metric], alpha, dates=one.day),
                                        tail_status='descriptive_one_date_sparse_tail_no_interval')
                                else:
                                    info.update(var=np.nan, cvar=np.nan, empirical_mean=np.nan,
                                        tail_status='unavailable_no_common_cases')
                                outputs['daily_cvar'].append(info)
                tests = []
                for model, reference in pairs:
                    a = by_policy[model].loc[lambda x: x.case_id.isin(selected_ids)]
                    b = by_policy[reference].reindex(a.index)
                    item = dict(scenario, cohort=cohort, metric=metric, model=model, reference_policy=reference,
                        contrast_family='prespecified_14', multiplicity_family_size=len(pairs),
                        all_started_cases=len(case_table), all_started_dates=date_count,
                        source_dates=a.day.nunique(), paired_cases=len(a), clustering='TEST_date',
                        effect_preference='positive_completion_difference_is_better' if metric in ('completed_target', 'completion_fraction')
                            else 'descriptive_exposure_tradeoff' if metric == 'held_exposure_seconds' else 'negative_difference_is_lower',
                        ci_low=np.nan, ci_high=np.nan, ci_status='not_primary_scenario', primary_scenario=_primary(scenario, cfg))
                    if len(a):
                        x, y = _finite(a[metric], metric), _finite(b[metric], metric)
                        delta = x-y
                        eligible, active = _model_support(a, b, model, reference)
                        item.update(exact_cluster_signflip(delta, a.day, date_balanced_weights(a.day), cfg.exact_date_bound),
                            model_eligible_dates=len(set(a.day[eligible])), model_active_dates=len(set(a.day[active])),
                            evidence_status='exploratory_development_dates_not_untouched_confirmation')
                        item['effect_sign'] = item['effect_preference']
                        if _primary(scenario, cfg):
                            item.update(paired_date_bootstrap(x, y, a.day, eligible, config=cfg))
                        for i, case in enumerate(a.index):
                            outputs['paired_case_differences'].append(dict(scenario, cohort=cohort, metric=metric,
                                model=model, reference_policy=reference, case_id=case, day=a.day.iloc[i],
                                delta=float(delta[i]), model_eligible=bool(eligible[i]), model_active=bool(active[i])))
                    else:
                        item.update(observed_mean_delta=np.nan, conditional_p_value=np.nan, clusters=0,
                            nonzero_clusters=0, enumerated_permutations=0, model_eligible_dates=0,
                            model_active_dates=0, evidence_status='unavailable_no_common_cases', ci_status='unavailable_no_common_cases')
                    tests.append(item)
                    for day in sorted(group.day.unique()):
                        aa = a[a.day.eq(day)]; bb = b.reindex(aa.index)
                        outputs['daily_paired_effects'].append(dict(scenario, day=day, cohort=cohort, metric=metric,
                            model=model, reference_policy=reference, paired_cases=len(aa),
                            mean_delta=float((aa[metric]-bb[metric]).mean()) if len(aa) else np.nan))
                    if cohort in COST_COHORTS:
                        for weighting in ('equal_date', 'equal_case'):
                            for alpha in cfg.cvar_levels:
                                ta, tb = tails.get((model, weighting, alpha)), tails.get((reference, weighting, alpha))
                                tail = dict(scenario, cohort=cohort, metric=metric, model=model,
                                    reference_policy=reference, weighting=weighting, alpha=alpha, common_cases=len(a),
                                    source_dates=a.day.nunique(), delta_cvar=ta['cvar']-tb['cvar'] if ta and tb else np.nan,
                                    delta_var=ta['var']-tb['var'] if ta and tb else np.nan, ci_low=np.nan, ci_high=np.nan,
                                    ci_status='not_primary_equal_date_scenario',
                                    estimand='difference_of_policy_CVaRs_not_CVaR_of_paired_differences')
                                if len(a) and weighting == 'equal_date' and _primary(scenario, cfg):
                                    tail.update(paired_date_bootstrap(a[metric], b[metric], a.day,
                                        _model_support(a, b, model, reference)[0], config=cfg,
                                        alpha=alpha, tail_support=[ta, tb]))
                                outputs['paired_cvar_differences'].append(tail)
                for item, adjusted in zip(tests, holm_adjust([x['conditional_p_value'] for x in tests])):
                    item['holm_adjusted_conditional_p'] = float(adjusted)
                    outputs['hypothesis_tests'].append(item)
        for model, reference in pairs:
            a = by_policy[model]; b = by_policy[reference].reindex(a.index)
            dc = _date_mean(a.completion_fraction-b.completion_fraction, a.day)
            dr = _date_mean(a.residual_fraction-b.residual_fraction, a.day)
            dt = _date_mean(a.completed_target-b.completed_target, a.day)
            outputs['comparison_guard'].append(dict(scenario, model=model, reference_policy=reference,
                completion_fraction_delta=dc, residual_fraction_delta=dr, completed_target_rate_delta=dt,
                no_worse_completion_and_residual=bool(dc >= -1e-12 and dr <= 1e-12 and dt >= -1e-12),
                acquisition_cost_winner_selected=False,
                interpretation='Completion/residual and comparable-target cost must be considered jointly; buying less is not an acquisition saving.'))
    return dict(tables={**{name: pd.DataFrame(rows) for name, rows in outputs.items()}, 'all_started_cases': data},
        parameters=dict(version=VERSION, config=asdict(cfg), policies=list(names), contrasts=[list(x) for x in pairs],
            primary_inferential_unit='New_York_date',
            effect_scope='Delayed displayed-quote proxy; not verified fills or identified causal own impact',
            missing_marks_imputed=False, executed_partial_legs_ranked_as_completed=False,
            bootstrap_support='At least5source and jointly model-eligible dates; CVaR additionally requires5observed tail dates and adequate fractional tail cases',
            information_components='Diagnostic only; no component permutation tests', same_cohort_target_scenario_validation=True))
