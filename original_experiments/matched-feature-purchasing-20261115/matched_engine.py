"""Exact common-completion reanalysis of sealed purchasing outcomes.

This module only reads saved outcomes. It does not fit, replay, interpolate,
contact a broker or change the parent experiment's quality rules.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

NEW = Path(__file__).resolve().parent
PROTOCOL_SHA256 = 'fa9c18b63fdaccd947a3fa0321a949c88e11356580f944b0e51bb795c876d2d4'
PARENT_READER = NEW / 'load_minute_study.py'
PARENT_READER_SHA256 = '828d27743952116fa7ec2e343f2903f4b4ed94a5a49fe0871c7b826c36dbc464'
RESEARCH = Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[2]))/'research/liquidity_aware_hedging'
sys.dont_write_bytecode = True
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))
from orderbook.minute_inference import MinuteInferenceConfig, paired_date_bootstrap
from orderbook.purchasing_inference import empirical_cvar, date_balanced_weights, holm_adjust
from orderbook.timestamp_purchasing_inference import exact_cluster_signflip


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if sha256(NEW / 'protocol.json') != PROTOCOL_SHA256:
    raise ValueError('Frozen common-cohort protocol changed')
PROTOCOL = json.loads((NEW / 'protocol.json').read_text())
if sha256(PARENT_READER) != PARENT_READER_SHA256:
    raise ValueError('Audited parent exact-quantity reader changed')
_spec = importlib.util.spec_from_file_location('_matched_parent_reader', PARENT_READER)
_reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reader)
verify_exact_identities = _reader.verify_exact_identities

QUANTITIES = tuple(PROTOCOL['quantities'])
DEADLINES = tuple(PROTOCOL['deadlines_seconds'])
MODES = tuple(PROTOCOL['operational_modes'])
TRACKS = tuple(PROTOCOL['tracks'])
LEARNED = tuple(PROTOCOL['policies'])
FASTEST = PROTOCOL['reference_policy']
POLICIES = (FASTEST, 'twap', 'current_book_persistence', *LEARNED)
CONTRASTS = tuple((p['model'], p['reference']) for p in PROTOCOL['contrasts'])
COMPONENTS = tuple(PROTOCOL['components'])
BASE = ['operational_mode', 'track', 'target_quantity', 'risk_bps', 'fee_per_child']
SCENARIO = BASE + ['deadline_seconds']
COHORT = ['cohort_kind', 'cohort_family', *SCENARIO]
IDENTITY = ['case_id', 'day', 'program_id', 'start_grid_id', 'start_ns', 'start_us',
            'initial_session_id', 'session_id', 'run_id', 'epoch', 'arrival_midpoint']


def _nonempty_text(series, label):
    if series.isna().any() or not series.map(lambda x: isinstance(x, str) and bool(x)).all():
        raise ValueError(label + ' requires original nonempty text')


def _validate(outcomes, *, starts=53, dates=8, quantities=QUANTITIES,
              modes=MODES, tracks=TRACKS):
    """Production defaults are frozen; smaller contracts only support fixtures."""
    d = outcomes.copy(deep=True)
    required = set(SCENARIO + IDENTITY + ['policy', 'completed', 'case_model_eligible',
        'model_active_decisions', 'model_eligible_decisions', 'fallback_decisions',
        'total_decisions', 'executed_shortfall_bps', 'research_principal',
        'research_fees', 'executed_quantity', 'remaining_quantity',
        'unfilled_quantity_seconds', 'held_quantity_seconds',
        'unfilled_squared_quantity_seconds', *COMPONENTS])
    missing = required - set(d)
    if missing:
        raise ValueError('Missing original outcome fields: ' + ','.join(sorted(missing)))
    if d.empty or d[SCENARIO + ['case_id', 'policy']].isna().any().any():
        raise ValueError('The complete supplied original outcome grid is required')
    if set(d.target_quantity) != set(quantities) or set(d.operational_mode) != set(modes) or set(d.track) != set(tracks):
        raise ValueError('Keep every frozen quantity, operational mode and feature track')
    if set(d.deadline_seconds) != set(DEADLINES) or set(d.policy) != set(POLICIES):
        raise ValueError('All original four deadlines and nine policies are required')
    if not d.risk_bps.eq(0).all() or not d.fee_per_child.eq(0).all():
        raise ValueError('Retain zero risk penalty and child fees')
    for field in IDENTITY[:-2]:
        _nonempty_text(d[field], field)
    if not d.day.str.fullmatch(r'\d{4}-\d{2}-\d{2}').all():
        raise ValueError('Original ISO source dates required')
    if not d.case_id.eq(d.day + '|' + d.program_id).all():
        raise ValueError('Case identity must retain day and original program identity')
    if d.duplicated(SCENARIO + ['case_id', 'policy']).any():
        raise ValueError('Duplicated policy/deadline/case row')
    if not d.case_model_eligible.map(lambda v: isinstance(v, (bool, np.bool_))).all():
        raise ValueError('Model eligibility must remain an explicit boolean')
    for field in ['model_active_decisions', 'model_eligible_decisions', 'fallback_decisions', 'total_decisions']:
        values = pd.to_numeric(d[field], errors='raise').to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError('Original finite nonnegative model-use counters required')
    if (d.model_active_decisions > d.total_decisions).any() or (d.fallback_decisions > d.total_decisions).any():
        raise ValueError('Model-use counter exceeds actual decisions')
    m0 = d.arrival_midpoint.to_numpy(float)
    if not np.isfinite(m0).all() or (m0 <= 0).any():
        raise ValueError('Original finite positive arrival midpoints required')
    exact = verify_exact_identities(d)
    for q, text in zip(d.target_quantity, d.target_quantity_exact):
        if Fraction(str(q)) != Fraction(text):
            raise ValueError('Scenario quantity differs from its original exact target')
    canonical = set(d.case_id)
    if len(canonical) != starts or d.day.nunique() != dates:
        raise ValueError('Original start/date population changed')
    expected_groups = len(quantities) * len(modes) * len(tracks) * len(DEADLINES)
    groups = list(d.groupby(SCENARIO, sort=True, observed=True))
    if len(groups) != expected_groups:
        raise ValueError('Missing complete scenario group')
    for _, group in groups:
        if len(group) != starts * len(POLICIES) or set(group.case_id) != canonical:
            raise ValueError('A scenario lost or added original started obligations')
        if not group.groupby('case_id').policy.nunique().eq(len(POLICIES)).all():
            raise ValueError('Every started obligation requires all nine original policies')
    for field in IDENTITY[1:]:
        if d.groupby('case_id', observed=True)[field].nunique(dropna=False).gt(1).any():
            raise ValueError('Shared source/start identity changed: ' + field)
    physical = d.drop_duplicates('case_id')
    if physical.duplicated(['day', 'start_ns', 'start_us']).any():
        raise ValueError('One source obligation was duplicated under another case ID')
    d['exact_completed'] = d.remaining_quantity_exact.map(lambda x: Fraction(x) == 0)
    if not d.exact_completed.eq(d.completed).all():
        raise ValueError('Only exact residual zero can mark completion')
    return d, exact


def _families(kind):
    return ('joint',) if kind.startswith('joint') else ('power', 'flex')


def _members(family):
    return (FASTEST, *LEARNED) if family == 'joint' else (FASTEST, *(p for p in LEARNED if p.startswith(family + '_')))


def _choose(group, members, T, all4):
    required_T = DEADLINES if all4 else (T,)
    rows = group[group.policy.isin(members) & group.deadline_seconds.isin(required_T)]
    if rows.duplicated(['case_id', 'policy', 'deadline_seconds']).any():
        raise ValueError('Duplicate rows cannot satisfy common completion')
    counts = rows.groupby('case_id').size()
    if not counts.eq(len(members) * len(required_T)).all() or set(counts.index) != set(group.case_id):
        raise ValueError('Every required cohort member and deadline must be supplied')
    complete = rows.groupby('case_id').exact_completed.all()
    return set(complete.index[complete]), required_T


def _fingerprint(rows):
    records = []
    for row in rows.drop_duplicates('case_id').sort_values('case_id')[IDENTITY].to_dict('records'):
        records.append({k: str(v) for k, v in row.items()})
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _equal_date(values, days):
    if not len(values):
        return np.nan
    return float(pd.DataFrame({'value': np.asarray(values, dtype=float), 'day': np.asarray(days, dtype=str)}).groupby('day', sort=True).value.mean().mean())


def _finite_matched(rows):
    if rows.empty:
        return
    names = ['executed_shortfall_bps', 'research_principal', 'research_fees', 'arrival_midpoint', *COMPONENTS]
    for name in names:
        if not np.isfinite(pd.to_numeric(rows[name], errors='raise').to_numpy(float)).all():
            raise ValueError('Matched completed observations must retain finite ' + name)
    if not rows.exact_completed.all():
        raise ValueError('Incomplete purchase entered a matched full-target cost cohort')
    expected = 10000 * (rows.research_principal + rows.research_fees - rows.executed_quantity * rows.arrival_midpoint) / (rows.target_quantity * rows.arrival_midpoint)
    if not np.allclose(expected, rows.executed_shortfall_bps, rtol=1e-8, atol=1e-7):
        raise ValueError('Saved matched cost does not reconcile to original fixed-target cash')
    if not np.allclose(rows[list(COMPONENTS)].sum(axis=1), rows.executed_shortfall_bps, rtol=1e-10, atol=1e-10):
        raise ValueError('Matched timing/liquidity components do not reconcile to total cost')


def _support(a, b):
    if list(a.case_id) != list(b.case_id) or list(a.day) != list(b.day):
        raise ValueError('Contrast changed its common case or day order')
    both = a.case_model_eligible.to_numpy(bool) & b.case_model_eligible.to_numpy(bool)
    active_a, active_b = a.model_active_decisions.gt(0), b.model_active_decisions.gt(0)
    days = a.day.to_numpy(str)
    def ndate(flag):
        return len(set(days[np.asarray(flag, dtype=bool)]))
    return both, dict(model_arm_eligible_dates=ndate(a.case_model_eligible),
        reference_arm_eligible_dates=ndate(b.case_model_eligible), both_arm_eligible_dates=ndate(both),
        model_active_dates=ndate(active_a), reference_active_dates=ndate(active_b),
        both_arm_active_dates=ndate(active_a & active_b), both_arm_active_cases=int((active_a & active_b).sum()))


def _empty_ci(status):
    return dict(ci_low=np.nan, ci_high=np.nan, confidence=.95, bootstrap_replicates=0,
                bootstrap_seed=20261115, source_dates=0, model_eligible_dates=0, ci_status=status)


def _tail(values, days, alpha):
    if not len(values):
        return dict(alpha=alpha, observations=0, source_dates=0, var=np.nan, cvar=np.nan,
            empirical_mean=np.nan, effective_cases=0., effective_dates=0.,
            tail_observed_cases=0, tail_observed_dates=0, tail_effective_cases=0.,
            tail_effective_dates=0., kish_equivalent_tail_cases=0.)
    return empirical_cvar(values, alpha, date_balanced_weights(days), days)


def _analyze_validated(d):
    """Pure aggregation after validation; separately callable by fixture tests."""
    outputs = {k: [] for k in ['membership', 'member_completion_evidence', 'cohort_summary',
        'retention_by_day', 'matched_case_outcomes', 'policy_summary', 'daily_policy_summary',
        'paired_case_contrasts', 'daily_contrasts', 'contrast_summary', 'cvar',
        'paired_cvar_differences', 'all_started_policy_summary', 'all_started_daily_summary']}
    # Retain every original started obligation, including incomplete purchases.
    for key, rows in d.groupby(SCENARIO + ['policy'], sort=True, observed=True):
        common = dict(zip(SCENARIO + ['policy'], key))
        daily = []
        for day, g in rows.groupby('day', sort=True):
            x = dict(common, day=day, started_cases=len(g), completed_cases=int(g.exact_completed.sum()),
                completion_rate=float(g.exact_completed.mean()), residual_fraction=float((g.remaining_quantity / g.target_quantity).mean()),
                unfilled_seconds=float((g.unfilled_quantity_seconds / g.target_quantity).mean()),
                held_seconds=float((g.held_quantity_seconds / g.target_quantity).mean()),
                model_eligible_cases=int(g.case_model_eligible.sum()), model_active_cases=int(g.model_active_decisions.gt(0).sum()),
                fallback_decisions=int(g.fallback_decisions.sum()), total_decisions=int(g.total_decisions.sum()))
            outputs['all_started_daily_summary'].append(x); daily.append(x)
        outputs['all_started_policy_summary'].append(dict(common, started_cases=len(rows),
            source_dates=rows.day.nunique(), completed_cases=int(rows.exact_completed.sum()),
            equal_date_completion_rate=float(np.mean([x['completion_rate'] for x in daily])),
            equal_date_residual_fraction=float(np.mean([x['residual_fraction'] for x in daily])),
            equal_date_unfilled_seconds=float(np.mean([x['unfilled_seconds'] for x in daily])),
            equal_date_held_seconds=float(np.mean([x['held_seconds'] for x in daily]))))
    for base_key, group in d.groupby(BASE, sort=True, observed=True):
        base = dict(zip(BASE, base_key))
        source = group.drop_duplicates('case_id').sort_values('case_id')
        for kind in PROTOCOL['cohorts']:
            for family in _families(kind):
                members = _members(family)
                contrasts = [(a, b) for a, b in CONTRASTS if a in members and b in members]
                for T in DEADLINES:
                    ids, required_T = _choose(group, members, T, kind.endswith('all4'))
                    common = dict(cohort_kind=kind, cohort_family=family, **base, deadline_seconds=T)
                    current = group[group.deadline_seconds.eq(T)]
                    chosen = current[current.policy.isin(members) & current.case_id.isin(ids)].sort_values(['policy', 'case_id'])
                    _finite_matched(chosen)
                    fingerprint = _fingerprint(chosen)
                    chosen_cases = chosen.drop_duplicates('case_id')
                    outputs['cohort_summary'].append(dict(common, members_json=json.dumps(members),
                        required_deadlines_json=json.dumps(required_T), all_started_cases=len(source),
                        all_started_dates=source.day.nunique(), matched_cases=len(ids), matched_dates=chosen.day.nunique(),
                        cohort_sha256=fingerprint, status='matched_completed' if ids else 'unavailable_empty_completed_intersection'))
                    for day, originals in source.groupby('day', sort=True):
                        keep = set(originals.case_id) & ids
                        outputs['retention_by_day'].append(dict(common, day=day, all_started_cases=len(originals),
                            matched_cases=len(keep), excluded_cases=len(originals)-len(keep), retention_fraction=len(keep)/len(originals),
                            cohort_sha256=fingerprint))
                    required = group[group.policy.isin(members) & group.deadline_seconds.isin(required_T)]
                    for case, original in source.set_index('case_id', drop=False).iterrows():
                        evidence = required[required.case_id.eq(case)]
                        incomplete = evidence[~evidence.exact_completed]
                        reasons = [{'policy': r.policy, 'deadline_seconds': int(r.deadline_seconds),
                            'remaining_quantity_exact': r.remaining_quantity_exact,
                            'halted': bool(getattr(r, 'halted', False)), 'halt_reason': str(getattr(r, 'halt_reason', ''))}
                            for r in incomplete.itertuples()]
                        outputs['membership'].append(dict(common, **{k: original[k] for k in IDENTITY},
                            included=case in ids, cohort_sha256=fingerprint,
                            exclusion_reason='included_exact_completed_all_members' if case in ids else 'one_or_more_required_purchases_incomplete',
                            incomplete_member_deadlines_json=json.dumps(reasons, sort_keys=True)))
                        for policy in members:
                            row = current[current.case_id.eq(case) & current.policy.eq(policy)].iloc[0]
                            bad_T = list(evidence[evidence.policy.eq(policy) & ~evidence.exact_completed].deadline_seconds.astype(int))
                            outputs['member_completion_evidence'].append(dict(common, case_id=case, day=row.day,
                                policy=policy, included=case in ids, exact_completed=bool(row.exact_completed),
                                remaining_quantity_exact=row.remaining_quantity_exact, executed_quantity_exact=row.executed_quantity_exact,
                                target_quantity_exact=row.target_quantity_exact, start_ns=row.start_ns, start_us=row.start_us,
                                start_grid_id=row.start_grid_id, initial_session_id=row.initial_session_id,
                                required_incomplete_deadlines_json=json.dumps(bad_T)))
                    for row in chosen.to_dict('records'):
                        outputs['matched_case_outcomes'].append(dict(common, **{k: row[k] for k in [*IDENTITY,
                            'policy', 'target_quantity_exact', 'executed_quantity_exact', 'remaining_quantity_exact',
                            'executed_shortfall_bps', *COMPONENTS, 'case_model_eligible', 'model_active_decisions',
                            'model_eligible_decisions', 'fallback_decisions', 'total_decisions']}, cohort_sha256=fingerprint))
                    by_policy = {p: chosen[chosen.policy.eq(p)].sort_values('case_id').reset_index(drop=True) for p in members}
                    all_six = current[current.policy.isin(LEARNED) & current.case_id.isin(ids)]
                    active_six = all_six.assign(active=all_six.model_active_decisions.gt(0)).groupby('case_id').active.all()
                    eligible_six = all_six.groupby('case_id').case_model_eligible.all()
                    six_active_ids = set(active_six.index[active_six]); six_eligible_ids = set(eligible_six.index[eligible_six])
                    six_active_dates = source.loc[source.case_id.isin(six_active_ids), 'day'].nunique()
                    six_eligible_dates = source.loc[source.case_id.isin(six_eligible_ids), 'day'].nunique()
                    tails = {}
                    for policy, rows in by_policy.items():
                        cost = _equal_date(rows.executed_shortfall_bps, rows.day)
                        ref = by_policy[FASTEST]
                        summary = dict(common, policy=policy, cohort_sha256=fingerprint, matched_cases=len(rows),
                            source_dates=rows.day.nunique(), equal_date_cost_bps=cost,
                            equal_date_fastest_cost_bps=_equal_date(ref.executed_shortfall_bps, ref.day),
                            equal_date_minus_fastest_bps=cost-_equal_date(ref.executed_shortfall_bps, ref.day),
                            model_eligible_cases=int(rows.case_model_eligible.sum()),
                            model_eligible_dates=rows.loc[rows.case_model_eligible, 'day'].nunique(),
                            model_active_cases=int(rows.model_active_decisions.gt(0).sum()),
                            model_active_dates=rows.loc[rows.model_active_decisions.gt(0), 'day'].nunique(),
                            model_active_decisions=int(rows.model_active_decisions.sum()),
                            model_eligible_decisions=int(rows.model_eligible_decisions.sum()),
                            fallback_decisions=int(rows.fallback_decisions.sum()), total_decisions=int(rows.total_decisions.sum()),
                            all_six_active_cases=len(six_active_ids), all_six_active_dates=six_active_dates,
                            all_six_eligible_cases=len(six_eligible_ids), all_six_eligible_dates=six_eligible_dates)
                        for component in COMPONENTS:
                            summary['equal_date_' + component] = _equal_date(rows[component], rows.day)
                        summary['equal_date_liquidity_bps'] = sum(summary['equal_date_' + c] for c in COMPONENTS[1:])
                        outputs['policy_summary'].append(summary)
                        for day, one in rows.groupby('day', sort=True):
                            outputs['daily_policy_summary'].append(dict(common, policy=policy, day=day,
                                matched_cases=len(one), mean_cost_bps=float(one.executed_shortfall_bps.mean()),
                                **{'mean_' + c: float(one[c].mean()) for c in COMPONENTS}, cohort_sha256=fingerprint))
                        for alpha in PROTOCOL['inference']['tail_levels']:
                            tail = _tail(rows.executed_shortfall_bps, rows.day, alpha); tails[(policy, alpha)] = tail
                            supported = tail['tail_observed_dates'] >= 5 and tail['tail_effective_cases'] >= 5 and tail['kish_equivalent_tail_cases'] >= 5
                            outputs['cvar'].append(dict(common, policy=policy, cohort_sha256=fingerprint, weighting='equal_date',
                                **tail, tail_status='unavailable_empty_completed_intersection' if rows.empty else
                                ('descriptive_empirical_tail_not_confirmation' if supported else 'descriptive_sparse_tail')))
                    for model, reference in contrasts:
                        a, b = by_policy[model], by_policy[reference]
                        both, support = _support(a, b)
                        common_pair = dict(common, model=model, reference_policy=reference, cohort_sha256=fingerprint,
                            matched_cases=len(a), matched_dates=a.day.nunique(), **support)
                        delta = a.executed_shortfall_bps.to_numpy(float) - b.executed_shortfall_bps.to_numpy(float)
                        for index, case in enumerate(a.case_id):
                            outputs['paired_case_contrasts'].append(dict(common_pair, case_id=case, day=a.day.iloc[index],
                                model_cost_bps=float(a.executed_shortfall_bps.iloc[index]), reference_cost_bps=float(b.executed_shortfall_bps.iloc[index]),
                                delta_bps=float(delta[index]), both_arm_eligible=bool(both[index]),
                                **{'delta_' + c: float(a[c].iloc[index]-b[c].iloc[index]) for c in COMPONENTS}))
                        daily = pd.DataFrame({'day': a.day, 'delta_bps': delta}).groupby('day', sort=True).delta_bps.agg(['mean', 'size'])
                        for day, row in daily.iterrows():
                            outputs['daily_contrasts'].append(dict(common_pair, day=day, mean_delta_bps=float(row['mean']), paired_cases=int(row['size'])))
                        cfg = replace(MinuteInferenceConfig(), enable_bootstrap=bool(base['target_quantity'] == 200))
                        if len(a):
                            test = exact_cluster_signflip(daily['mean'].to_numpy(float), daily.index.to_numpy(str))
                            interval = paired_date_bootstrap(a.executed_shortfall_bps, b.executed_shortfall_bps, a.day, both, config=cfg)
                        else:
                            test = dict(observed_mean_delta=np.nan, conditional_p_value=np.nan, test_status='unavailable_empty_completed_intersection', clusters=0, enumerated_permutations=0)
                            interval = _empty_ci('unavailable_empty_completed_intersection')
                        record = dict(common_pair, metric='executed_shortfall_bps',
                            **test, **interval, model_equal_date_cost_bps=_equal_date(a.executed_shortfall_bps, a.day),
                            reference_equal_date_cost_bps=_equal_date(b.executed_shortfall_bps, b.day),
                            equal_date_delta_bps=_equal_date(delta, a.day), holm_family_size=24)
                        record['effect_sign'] = 'negative favors model over reference'
                        for component in COMPONENTS:
                            record['equal_date_delta_' + component] = _equal_date(a[component].to_numpy(float)-b[component].to_numpy(float), a.day)
                        record['equal_date_delta_liquidity_bps'] = sum(record['equal_date_delta_' + c] for c in COMPONENTS[1:])
                        outputs['contrast_summary'].append(record)
                        for alpha in PROTOCOL['inference']['tail_levels']:
                            ta, tb = tails[(model, alpha)], tails[(reference, alpha)]
                            if len(a):
                                ci = paired_date_bootstrap(a.executed_shortfall_bps, b.executed_shortfall_bps, a.day, both,
                                    config=cfg, alpha=alpha, tail_support=[ta, tb])
                            else:
                                ci = _empty_ci('unavailable_empty_completed_intersection')
                            outputs['paired_cvar_differences'].append(dict(common_pair, alpha=alpha, weighting='equal_date',
                                model_cvar=ta['cvar'], reference_cvar=tb['cvar'], delta_cvar=ta['cvar']-tb['cvar'],
                                estimand='difference_of_policy_CVaRs_not_CVaR_of_paired_differences',
                                **{side + '_' + key: value for side, tail in [('model', ta), ('reference', tb)] for key, value in tail.items() if key.startswith('tail_') or key == 'kish_equivalent_tail_cases'},
                                **ci))
    tables = {k: pd.DataFrame(v) for k, v in outputs.items()}
    contrasts = tables['contrast_summary']
    for _, rows in contrasts.groupby(['cohort_kind', *BASE], sort=True, observed=True):
        if len(rows) != 24 or rows.duplicated(['model', 'reference_policy', 'deadline_seconds']).any():
            raise ValueError('Every frozen 24-slot six-contrast/four-deadline family must remain present')
        contrasts.loc[rows.index, 'holm_adjusted_p'] = holm_adjust(rows.conditional_p_value.to_numpy(float))
    # Verify the same ordered cohort fingerprints are reused within ALL4.
    for _, rows in tables['cohort_summary'].query("cohort_kind in ['joint_all4','family_all4']").groupby(['cohort_kind', 'cohort_family', *BASE], sort=True):
        if len(rows) != 4 or rows.cohort_sha256.nunique() != 1 or rows.matched_cases.nunique() != 1 or rows.matched_dates.nunique() != 1:
            raise ValueError('ALL4 changed its matched purchases or dates across deadlines')
    return tables


def analyze(outcomes):
    """Return DataFrames for every frozen common-cohort comparison.

    Production validation requires all 38,160 rows, original 53 starts/eight
    dates, nine policies/four deadlines/five sizes/two modes/two tracks.
    Cohort selection uses exact completed purchases only; no finite-cost,
    terminal-price, activation, fallback or favorable-result row filtering.
    """
    d, exact = _validate(outcomes)
    tables = _analyze_validated(d)
    tables['validation'] = pd.DataFrame([dict(status='passed_complete_original_source_and_common_cohort_guards',
        protocol_sha256=PROTOCOL_SHA256, source_rows=len(d), source_starts=d.case_id.nunique(),
        source_dates=d.day.nunique(), quantity_count=d.target_quantity.nunique(),
        parent_reader_sha256=PARENT_READER_SHA256, **exact)])
    return tables
