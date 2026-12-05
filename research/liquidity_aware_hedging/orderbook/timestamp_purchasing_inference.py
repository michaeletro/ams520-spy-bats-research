"""Timestamp walk-forward inference with exact, bounded cluster sign flips.

The original one-day inference implementation remains unchanged. This module
retains its cost pairing, CVaR and waiting accounting and replaces exhaustive
null-matrix enumeration with an exact meet-in-the-middle count. Date clusters
remain the primary inferential unit; within-date components are conditional.
"""
from __future__ import annotations

from dataclasses import asdict
import itertools
import math
import numpy as np
import pandas as pd

from .python_data import DataError
from .purchasing_inference import (
    InferenceConfig, POLICIES, DEFAULT_CONTRASTS, SCENARIO, CASE, WAITING_FIELDS,
    _finite, _prepare_programs, empirical_cvar, date_balanced_weights,
    information_components, holm_adjust, date_cluster_bootstrap_ci,
    waiting_exposure_from_fills, option_greek_waiting_scenario)

VERSION = 'timestamp-walkforward-purchasing-paired-risk-v1'


def _signed_half_sums(values):
    """All signed assignments of a half, without the full null matrix."""
    sums = np.zeros(1, dtype=float)
    for value in values:
        sums = np.concatenate((sums-value, sums+value))
    return sums


def exact_cluster_signflip(differences, clusters, weights=None, max_clusters=20):
    """Count the complete two-sided sign-flip null exactly by split sums.

    Conditional assumptions, weighting, float boundary tolerance and original
    cluster count match the earlier enumerator. Zero contributions may be
    factored out of the computation but not out of the reported null count.
    This uses no random draws, asymptotic approximation or test-outcome tuning.
    """
    x = _finite(differences, 'Paired differences')
    c = np.asarray(clusters, dtype=str)
    if (not len(x) or c.ndim != 1 or len(c) != len(x)
            or type(max_clusters) is not int or not 1 <= max_clusters <= 20):
        raise DataError('Paired sign flips require aligned clusters and a bounded enumeration')
    w = np.ones(len(x)) if weights is None else _finite(weights, 'Paired weights')
    if len(w) != len(x) or np.any(w < 0) or not w.sum() > 0 or not math.isfinite(float(w.sum())):
        raise DataError('Paired weights must be finite nonnegative aligned positive mass')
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
                    test_status='not_computed_exact_cluster_bound',
                    enumeration_algorithm='meet_in_the_middle_exact_full_null_count')
    tolerance = 1e-12 * max(1., abs(observed), float(np.abs(contributions).sum()))
    threshold = abs(observed)-tolerance
    total = 1 << k
    if threshold <= 0:
        exceed = total
        assignments = 0
    else:
        # Only exact zeros are removed; tiny nonzero effects remain part of
        # the same floating-threshold null as the exhaustive algorithm.
        values = contributions[contributions != 0]
        zero_count = k-len(values)
        middle = len(values)//2
        left = _signed_half_sums(values[:middle])
        right = np.sort(_signed_half_sums(values[middle:]))
        above = len(right)-np.searchsorted(right, threshold-left, side='left')
        below = np.searchsorted(right, -threshold-left, side='right')
        exceed = int(np.sum(above+below, dtype=np.int64)) * (1 << zero_count)
        assignments = len(left)+len(right)
    if not 0 <= exceed <= total:
        raise DataError('Exact split-null count exceeded its complete probability space')
    return dict(result, conditional_p_value=float(exceed/total),
        enumerated_permutations=total, test_status='exact_conditional_sign_flip',
        enumeration_algorithm='meet_in_the_middle_exact_full_null_count',
        explicitly_constructed_half_assignments=assignments,
        exceedance_assignments=exceed, floating_boundary_tolerance=tolerance)


def _waiting_tables(group, ids, fills, scenario):
    """Same exact fill integration, indexed once per scenario rather than row."""
    waiting = group.copy()
    if fills is not None and {'start_ns', 'deadline_ns'}.issubset(waiting):
        for col in (*SCENARIO, *CASE, 'policy'):
            if col not in fills:
                raise DataError('Waiting fill records lack the exact scenario/case identity')
        selected = fills
        for col in SCENARIO:
            selected = selected[selected[col].astype(str).eq(str(scenario[col]))]
        indexed = {tuple(str(v) for v in key): rows for key, rows in
                   selected.groupby([*CASE, 'policy'], sort=False, dropna=False)}
        empty = selected.iloc[:0]
        for index, outcome in waiting.iterrows():
            key = tuple(str(outcome[col]) for col in (*CASE, 'policy'))
            value = waiting_exposure_from_fills(outcome.to_dict(), indexed.get(key, empty))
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


def _analyze_common_risk(programs, program_cohort=None, fills=None, contrasts=None,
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


def analyze_timestamp_purchasing_risk(programs, program_cohort=None, fills=None,
        contrasts=None, config=None, policies=POLICIES):
    """Score unique timestamp-fold TEST outcomes, with auditable per-day tables."""
    cfg = (config or InferenceConfig()).validate()
    result = _analyze_common_risk(programs, program_cohort, fills, contrasts, cfg, policies)
    data = _prepare_programs(programs, program_cohort)
    data = data[data.partition.eq('development_holdout')].copy()
    common = result['tables']['common_completed_cases']
    summaries, tails = [], []
    if len(data) and len(common):
        inclusion = common[[*SCENARIO, 'case_id', 'all_policies_completed']]
        if inclusion.duplicated([*SCENARIO, 'case_id']).any():
            raise DataError('Timestamp common-cohort identities were duplicated')
        data = data.merge(inclusion, on=[*SCENARIO, 'case_id'], how='left', validate='many_to_one')
        if data.all_policies_completed.isna().any():
            raise DataError('A timestamp TEST outcome has no common-cohort membership')
        for key, group in data.groupby([*SCENARIO, 'day', 'policy'], sort=True):
            record = dict(zip([*SCENARIO, 'day', 'policy'], key))
            chosen = group[group.all_policies_completed]
            summary = dict(record, programs=len(group), completed_programs=int(group.completed.sum()),
                common_completed_cases=len(chosen),
                scope='same all-policy-completed TEST cases within one date; no within-date independence claim')
            for metric in cfg.metrics:
                summary['mean_'+metric] = float(chosen[metric].mean()) if len(chosen) else np.nan
            for field in WAITING_FIELDS:
                if field in chosen:
                    summary['mean_'+field] = float(chosen[field].mean()) if len(chosen) else np.nan
            summaries.append(summary)
            for metric in cfg.metrics:
                if not len(chosen):
                    continue
                for alpha in cfg.cvar_levels:
                    value = empirical_cvar(chosen[metric], alpha, dates=chosen.day)
                    value.update(record, metric=metric, weighting='within_date_equal_case',
                        common_completed_cases=len(chosen), tail_status='descriptive_one_date_tail',
                        cvar_ci_status='unavailable_single_date')
                    tails.append(value)
    paired = result['tables']['paired_case_differences']
    daily_effects = []
    if len(paired):
        keys = [*SCENARIO, 'model', 'reference_policy', 'metric', 'day']
        for key, group in paired.groupby(keys, sort=True):
            daily_effects.append(dict(zip(keys, key), paired_cases=len(group),
                information_components=group.information_component.nunique(),
                mean_delta=float(group.delta.mean()), median_delta=float(group.delta.median()),
                minimum_delta=float(group.delta.min()), maximum_delta=float(group.delta.max()),
                scope='paired effects within a date; not an independent-date test'))
    result['tables'].update(daily_policy_summary=pd.DataFrame(summaries),
        daily_cvar=pd.DataFrame(tails), daily_paired_effects=pd.DataFrame(daily_effects))
    result['parameters'].update(timestamp_walkforward=True,
        evaluation_unit='unique TEST window, scored once after earlier-label timestamp purging',
        exact_inference_engine='meet-in-the-middle complete sign-flip null count; no Monte Carlo',
        per_day_reporting='all same-completion per-date means, tails and paired effects retained',
        three_date_limit='three TEST dates give a minimum two-sided date sign-flip p of 0.25; no date bootstrap below five dates')
    return result


# The compatibility entry point is this module's function; the earlier module
# and its global inference functions are never patched or mutated.
analyze_purchasing_risk = analyze_timestamp_purchasing_risk
