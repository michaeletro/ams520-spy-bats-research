"""Reproduce report-level SPY/BATS comparisons from verified aggregate tables."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KAPPA = 10_000
TARGETS = (500_000, 750_000, 1_000_000, 1_250_000)
NEW_TARGETS = tuple(target for target in TARGETS if target != 1_000_000)
DEADLINES = (5, 10, 15, 30)
POLICIES = {
    'fastest_feasible': 'Fastest feasible',
    'twap': 'Time paced',
    'power_no_slopes': 'Power · base',
    'power_slopes': 'Power · levels',
    'power_slope_changes': 'Power · levels + changes',
    'flex_no_slopes': 'Monotone · base',
    'flex_slopes': 'Monotone · levels',
    'flex_slope_changes': 'Monotone · levels + changes',
    'current_book_persistence': 'Current-book persistence',
}
COLORS = dict(zip(POLICIES, (
    '#172f45', '#6c7681', '#be7d55', '#d75b2c', '#94380e',
    '#73a2aa', '#127d88', '#004c61', '#6781b1',
)))

DATASETS = {
    'static': 'static_cost_rmse.csv',
    'unit_completion': 'fixed_unit_completion.csv',
    'unit_risk': 'fixed_unit_marked_risk.csv',
    'unit_paired': 'fixed_unit_paired_cost.csv',
    'unit_path': 'fixed_unit_pacing_path.csv',
    'dollar': 'matched_dollar_completion_risk.csv',
    'dollar_support': 'matched_dollar_support.csv',
    'dollar_omission': 'matched_dollar_date_omission.csv',
    'dollar_mark_sensitivity': 'matched_dollar_alternative_mark.csv',
    'pressure_grid': 'assumed_pressure_grid.csv',
    'pressure_crossings': 'assumed_pressure_crossings.csv',
    'quote': 'quote_proxy_response.csv',
    'quote_pacing': 'quote_proxy_pacing_example.csv',
    'inventory_replay': 'inventory_fee_replay_60s.csv',
    'fee_stress': 'fixed_fill_fee_sensitivity_30m.csv',
    'tail_attribution': 'execution_tail_attribution_30m.csv',
}


def load_tables(data_dir):
    """Verify the frozen aggregate manifest and return labeled DataFrames."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    tables = {}
    for key, name in DATASETS.items():
        path = data_dir / name
        entry = manifest['tables'][name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Aggregate checksum mismatch: {name}')
        with path.open(newline='', encoding='utf-8') as handle:
            headers = next(csv.reader(handle))
            if {'program_id', 'session_id', 'account_id', 'capture_id'} & set(headers):
                raise ValueError(f'Aggregate CSV exposes row identifiers: {name}')
        frame = pd.read_csv(path)
        if len(frame) != entry['rows']:
            raise ValueError(f'Aggregate row count mismatch: {name}')
        tables[key] = frame
    return tables, manifest


def static_results(static):
    """Recalculate equal-date paired error under the same five held-out dates."""
    before = 'without_slopes_rmse_bp'
    after = 'with_slopes_rmse_bp'
    saved = static[static.date.eq('equal_date_pooled')].set_index('family')
    dates = static[static.date.ne('equal_date_pooled')]
    pooled = dates.assign(base_mse=dates[before] ** 2, with_mse=dates[after] ** 2).groupby('family')
    result = pooled.agg(dates=('date', 'nunique'), rmse_before=('base_mse', 'mean'),
                        rmse_after=('with_mse', 'mean'))
    for key in ('rmse_before', 'rmse_after'):
        result[key] = np.sqrt(result[key])
    result['reduction_pct'] = 100 * (1 - result.rmse_after / result.rmse_before)
    if not np.allclose(result.reduction_pct, saved.relative_rmse_reduction_pct.reindex(result.index)):
        raise ValueError('Recreated static RMSE changed')
    return result


def matched_dollars(dollar):
    """Select the same deadline-marked 35 starts across the four supported targets."""
    matched = dollar[dollar.panel.eq('through_1250k_shared')].copy()
    expected = len(TARGETS) * len(DEADLINES) * (len(POLICIES) - 1)
    if (len(matched) != expected
        or matched.duplicated(['target_usd','deadline_min','policy']).any()
        or not matched.n_starts.eq(35).all()
        or not matched.n_dates.eq(5).all()
        or not matched.cohort_starts.eq(47).all()
        or matched.cvar95_bp.isna().any()):
        raise ValueError('Matched cohort or dimensions changed')
    if not np.allclose(matched.cvar95_bp / KAPPA * matched.target_usd, matched.cvar95_usd):
        raise ValueError('Dollar conversion from arrival bp changed')
    matched['matched_completion_rate'] = matched.completed_on_same_marked_starts / matched.n_starts
    return matched


def matched_rankings(matched):
    """Show winners in the twelve new target/deadline scenarios and any ties."""
    rows = []
    for (target, deadline), group in matched[matched.target_usd.isin(NEW_TARGETS)].groupby(
        ['target_usd', 'deadline_min'],
    ):
        fastest = group[group.policy.eq('fastest_feasible')].iloc[0]
        lowest_risk = group.cvar95_bp.min()
        winners = group.policy[np.isclose(group.cvar95_bp, lowest_risk, rtol=0, atol=1e-10)]
        rows.append({
            'target_usd': target,
            'deadline_min': deadline,
            'fastest_led_completion': fastest.completed_on_same_marked_starts == group.completed_on_same_marked_starts.max(),
            'fastest_led_cvar': 'fastest_feasible' in set(winners),
            'lowest_cvar': ', '.join(winners.map(POLICIES)),
            'fastest_completed': fastest.completed_on_same_marked_starts,
            'fastest_cvar_bp': fastest.cvar95_bp,
            'lowest_cvar_bp': lowest_risk,
        })
    return pd.DataFrame(rows)


def validate_evidence(tables):
    """Return checks of the report claims on the archived aggregates."""
    fit = static_results(tables['static'])
    matched = matched_dollars(tables['dollar'])
    ranks = matched_rankings(matched)
    high = tables['dollar'].query("target_usd == 5_000_000 and panel == 'own_eligible'")
    omission = tables['dollar_omission']
    footnote = tables['quote_pacing'].iloc[0]
    unit = tables['unit_completion'].query("operational_mode == 'segment_resume_same_run_epoch'")
    unit_fast = unit.query("deadline_seconds == 1800 and policy == 'fastest_feasible'").iloc[0]
    stress = tables['pressure_grid']
    crossings = tables['pressure_crossings'].query("depth == 'top3' and half_life_s == 30").set_index('policy')
    cross_checks = []
    for policy in ('power_slope_changes', 'twap'):
        path = stress[stress.policy.eq(policy)].sort_values('coefficient_bp')
        root = crossings.loc[policy,'cvar_first_cheaper_coefficient']
        earlier = path[path.coefficient_bp < root].iloc[-1]
        later = path[path.coefficient_bp > root].iloc[0]
        cross_checks.append(earlier.cvar_delta_bp > 0 > later.cvar_delta_bp)
    return {
        'Static costs improve in both families over five dates':
            bool(fit.dates.eq(5).all() and np.allclose(fit.reduction_pct, [13.983820770329181, 8.300901780467129])),
        'Fastest leads 12 of 12 completions and 11 of 12 tail comparisons':
            bool(len(ranks) == 12 and ranks.fastest_led_completion.all() and ranks.fastest_led_cvar.sum() == 11),
        'Exception changes sign after omitting October 16 or October 20':
            set(omission.loc[omission.delta_slopes_minus_fastest_bp.gt(0),'excluded_date']) == {'2026-10-16','2026-10-20'},
        '$5M has 2 eligible starts, zero completions and unavailable tail risk':
            bool(len(high) == 32 and high.cohort_starts.eq(2).all() and high.completed.eq(0).all()
                 and high.n_starts.eq(0).all() and high.cvar95_bp.isna().all()),
        'Fixed-unit fastest completed 51 of 53 at 30 minutes':
            bool(unit_fast.completed_count == 51 and unit_fast.start_count == 53),
        'Fixed-unit 24 Holm-adjusted paired results are 1':
            bool(len(tables['unit_paired']) == 24 and tables['unit_paired'].holm_adjusted_p.eq(1).all()),
        'Pressure grid brackets both break-evens on 39 starts across six dates':
            bool(all(cross_checks) and stress.starts.eq(39).all() and stress.dates.eq(6).all()
                 and stress.cash_valid_entire_cohort.all()),
        'Strict quote response crosses zero in each interval and raises held-out MSE':
            bool(tables['quote'].approximate_ci_low.lt(0).all() and tables['quote'].approximate_ci_high.gt(0).all()
                 and tables['quote'].mean_test_mse_delta.gt(0).all()),
        'Strict proxy replay stays costlier on the same 21 completions':
            bool(footnote.covered_pair_count == 21 and footnote.scale_1_mean_delta_bp > 0),
    }
