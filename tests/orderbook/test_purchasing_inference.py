"""Mathematical and data-integrity tests; no synthetic result is market evidence."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'research/liquidity_aware_hedging'))
from orderbook.purchasing_inference import (POLICIES, DEFAULT_CONTRASTS, InferenceConfig,
    empirical_cvar, date_balanced_weights, information_components,
    exact_cluster_signflip, holm_adjust, date_cluster_bootstrap_ci,
    waiting_exposure_from_fills, option_greek_waiting_scenario, analyze_purchasing_risk)
from orderbook.python_data import DataError


def program_fixture(days=1, cases_per_day=6):
    records = []
    for day_index in range(days):
        day = (pd.Timestamp('2026-10-20')+pd.Timedelta(days=day_index)).strftime('%Y-%m-%d')
        midnight = pd.Timestamp(day+'T14:00:00Z').value//1000
        for case in range(cases_per_day):
            start = midnight+case*30_000_000
            for policy_index, policy in enumerate(POLICIES):
                cost = 1.+case/10+day_index+policy_index/100
                records.append(dict(target_quantity=200., risk_bps=0., fee_per_child=0.,
                    fold_id='1', program_id=f'{day_index}:{case}', day=day,
                    partition='development_holdout', policy=policy,
                    session_id=f'session:{day_index}:{case}', completed=True,
                    executed_quantity=200., remaining_quantity=0.,
                    feature_start_us=str(start-10_000_000), start_us=str(start),
                    deadline_us=str(start+10_000_000), arrival_midpoint=100.,
                    terminal_midpoint=101., research_cash_budget=20200.,
                    executed_shortfall_bps=cost, walking_bps=policy_index/100,
                    timing_bps=cost-.1, spread_bps=.1, fees_bps=0.,
                    unfilled_quantity_seconds=1000., unfilled_squared_quantity_seconds=150000.,
                    held_quantity_seconds=1000., target_wait_area_seconds=5.,
                    fill_weighted_wait_seconds=5., completion_time_seconds=10.,
                    first_fill_wait_seconds=1., max_fill_wait_seconds=10.))
    return pd.DataFrame(records)


class EmpiricalTailTests(unittest.TestCase):
    def test_fractional_tail_is_integral_not_mean_above_rounded_quantile(self):
        result = empirical_cvar([1., 2., 10.], alpha=.5)
        self.assertAlmostEqual(result['var'], 2.)
        self.assertAlmostEqual(result['cvar'], (10./3+2./6)/.5)
        self.assertEqual(result['tail_observed_cases'], 2)
        self.assertAlmostEqual(result['equivalent_equal_weight_tail_cases'], 1.5)

    def test_six_case_95_and_99_percent_tails_are_same_worst_case(self):
        for alpha in (.95, .99):
            result = empirical_cvar([-.4, 0., .1, .2, .3, .9], alpha, dates=['a']*6)
            self.assertAlmostEqual(result['cvar'], .9)
            self.assertEqual(result['tail_effective_cases'], 1.)
            self.assertEqual(result['source_dates'], 1)
            self.assertEqual(result['tail_observed_dates'], 1)

    def test_weighted_ties_and_zero_weights_do_not_depend_on_row_order(self):
        values = np.array([1000., 1., 2., 2., 9.])
        weights = np.array([0., .2, .2, .2, .4])
        dates = np.array(['unused', 'a', 'a', 'b', 'b'])
        result = empirical_cvar(values, .5, weights, dates)
        reverse = empirical_cvar(values[::-1], .5, weights[::-1], dates[::-1])
        self.assertAlmostEqual(result['cvar'], 7.6)
        self.assertEqual(result['var'], 2.)
        for field in ('cvar', 'var', 'tail_effective_cases', 'tail_effective_dates'):
            self.assertAlmostEqual(result[field], reverse[field])
        self.assertEqual(result['observations'], 4)
        self.assertEqual(result['source_dates'], 2)

    def test_quantile_at_exact_probability_boundary_and_negative_losses(self):
        result = empirical_cvar(np.arange(1., 11.), .9)
        self.assertEqual(result['var'], 9.)
        self.assertAlmostEqual(result['cvar'], 10.)
        gain = empirical_cvar([-3., -2., -1.], .95)
        self.assertEqual(gain['cvar'], -1.)

    def test_equal_date_weights_are_not_equal_row_weights(self):
        dates = ['a', 'a', 'a', 'b']
        weights = date_balanced_weights(dates)
        np.testing.assert_allclose(weights, [1/6, 1/6, 1/6, .5])
        raw = empirical_cvar([0, 0, 0, 10], .5)
        balanced = empirical_cvar([0, 0, 0, 10], .5, weights, dates)
        self.assertAlmostEqual(raw['cvar'], 5.)
        self.assertAlmostEqual(balanced['cvar'], 10.)

    def test_invalid_tail_inputs_do_not_become_zero_risk(self):
        for values, alpha, weights in [([], .95, None), ([1, np.nan], .95, None),
                ([1, 2], 1., None), ([1, 2], .95, [-1, 2]),
                ([1, 2], .95, [0, 0]), ([True], .95, None)]:
            with self.subTest(values=values), self.assertRaises(DataError):
                empirical_cvar(values, alpha, weights)


class ClusterInferenceTests(unittest.TestCase):
    def test_inclusive_connected_history_components_cross_capture_boundaries(self):
        cases = pd.DataFrame([
            dict(case_id='a', day='d', feature_start_us='0', start_us='10', deadline_us='20', session_id='one'),
            dict(case_id='b', day='d', feature_start_us='20', start_us='25', deadline_us='35', session_id='two'),
            dict(case_id='c', day='d', feature_start_us='34', start_us='40', deadline_us='50', session_id='three'),
            dict(case_id='d', day='d', feature_start_us='51', start_us='60', deadline_us='70', session_id='one'),
            dict(case_id='e', day='next', feature_start_us='0', start_us='10', deadline_us='20', session_id='one')])
        components = information_components(cases).set_index('case_id').information_component
        self.assertEqual(components['a'], components['b'])
        self.assertEqual(components['b'], components['c'])
        self.assertNotEqual(components['c'], components['d'])
        self.assertNotEqual(components['a'], components['e'])
        with self.assertRaises(DataError):
            information_components(cases.assign(feature_start_us=0.))

    def test_exact_signflip_futility_with_one_day_and_six_components(self):
        dates = exact_cluster_signflip([-1.]*6, ['one_day']*6)
        components = exact_cluster_signflip([-1.]*6, [f'c{i}' for i in range(6)])
        self.assertEqual(dates['conditional_p_value'], 1.)
        self.assertEqual(dates['smallest_possible_two_sided_p_bound'], 1.)
        self.assertEqual(components['conditional_p_value'], 2/64)
        self.assertEqual(components['enumerated_permutations'], 64)
        self.assertEqual(components['smallest_possible_two_sided_p_bound'], 2/64)
        self.assertGreater(14*components['conditional_p_value'], .05)

    def test_weighted_cluster_contributions_preserve_estimand_and_zero_effect(self):
        result = exact_cluster_signflip([1., 3., -2.], ['a', 'a', 'b'], [.25, .25, .5])
        self.assertEqual(result['observed_mean_delta'], 0.)
        self.assertEqual(result['conditional_p_value'], 1.)
        zero = exact_cluster_signflip([0., 0.], ['a', 'b'])
        self.assertEqual(zero['conditional_p_value'], 1.)
        self.assertEqual(zero['smallest_possible_two_sided_p_bound'], 1.)
        bounded = exact_cluster_signflip(np.ones(21), [str(i) for i in range(21)])
        self.assertTrue(np.isnan(bounded['conditional_p_value']))
        self.assertEqual(bounded['test_status'], 'not_computed_exact_cluster_bound')

    def test_holm_full_declared_family_and_order(self):
        np.testing.assert_allclose(holm_adjust([.01, .04, .03]), [.03, .06, .06])
        result = holm_adjust([.01, np.nan, .03])
        self.assertEqual(result[0], .03)
        self.assertTrue(np.isnan(result[1]))
        self.assertEqual(result[2], .06)
        with self.assertRaises(DataError):
            holm_adjust([1.2])

    def test_date_ci_unavailable_on_one_day_and_reproducible_above_threshold(self):
        cfg = replace(InferenceConfig(), bootstrap_replicates=100)
        unavailable = date_cluster_bootstrap_ci([1, 2, 3], ['a']*3, cfg)
        self.assertTrue(np.isnan(unavailable['ci_low']))
        a = date_cluster_bootstrap_ci([1, 2, 3, 4, 5], list('abcde'), cfg)
        b = date_cluster_bootstrap_ci([1, 2, 3, 4, 5], list('abcde'), cfg)
        self.assertEqual(a, b)
        self.assertLessEqual(a['ci_low'], 3.)
        self.assertGreaterEqual(a['ci_high'], 3.)


class WaitingAndGreekTests(unittest.TestCase):
    def test_exact_native_waiting_integrals_separate_residual_and_held(self):
        start = 2**53+12345
        outcome = dict(start_ns=str(start), deadline_ns=str(start+10_000_000_000),
                       target_quantity=10., executed_quantity=10., remaining_quantity=0.)
        fills = pd.DataFrame([dict(fill_ns=str(start+2_000_000_000), filled_quantity=4.),
                              dict(fill_ns=str(start+8_000_000_000), filled_quantity=6.)])
        value = waiting_exposure_from_fills(outcome, fills)
        self.assertEqual(value['unfilled_quantity_seconds'], 56.)
        self.assertEqual(value['unfilled_squared_quantity_seconds'], 416.)
        self.assertEqual(value['held_quantity_seconds'], 44.)
        self.assertAlmostEqual(value['fill_weighted_wait_seconds'], 5.6)
        self.assertEqual(value['completion_time_seconds'], 8.)
        # An unfinished target retains opportunity exposure through the deadline.
        partial = dict(outcome, executed_quantity=4., remaining_quantity=6.)
        value = waiting_exposure_from_fills(partial, fills.iloc[:1])
        self.assertEqual(value['unfilled_quantity_seconds'], 68.)
        self.assertTrue(np.isnan(value['completion_time_seconds']))

    def test_fills_cannot_cross_deadline_or_fail_obligation_reconciliation(self):
        outcome = dict(start_ns='100', deadline_ns='200', target_quantity=10.,
                       executed_quantity=10., remaining_quantity=0.)
        for when, quantity in [('201', 10.), ('150', 9.)]:
            with self.assertRaises(DataError):
                waiting_exposure_from_fills(outcome, pd.DataFrame([dict(fill_ns=when, filled_quantity=quantity)]))

    def test_greek_scenario_uses_vol_points_and_calendar_days_not_observed_estimates(self):
        value = option_greek_waiting_scenario(delta=2., gamma=.4, vega_per_vol_point=100.,
            theta_per_calendar_day=-24., spot_move=3., implied_vol_move_points=1., waiting_seconds=3600.)
        self.assertEqual(value['vega_pnl'], 100.)
        self.assertEqual(value['theta_pnl'], -1.)
        self.assertAlmostEqual(value['approximate_pnl'], 106.8)
        self.assertFalse(value['observed_option_or_iv_data'])
        with self.assertRaises(DataError):
            option_greek_waiting_scenario(delta=0., gamma=0., vega_per_vol_point=0.,
                theta_per_calendar_day=0., spot_move=0., implied_vol_move_points=0., waiting_seconds=-1.)


class EndToEndInferenceTests(unittest.TestCase):
    def test_same_completed_cases_and_no_one_day_inference_claim(self):
        result = analyze_purchasing_risk(program_fixture())
        tables = result['tables']
        primary = tables['hypothesis_tests'][tables['hypothesis_tests'].primary_inference_family]
        self.assertEqual(len(primary), 14)
        self.assertTrue(primary.clusters.eq(1).all())
        self.assertTrue(primary.paired_cases.eq(6).all())
        self.assertTrue(primary.conditional_p_value.eq(1.).all())
        self.assertTrue(primary.holm_adjusted_conditional_p.eq(1.).all())
        self.assertTrue(primary.evidence_status.eq('insufficient_independent_dates').all())
        self.assertTrue(primary.ci_low.isna().all())
        self.assertEqual(len(DEFAULT_CONTRASTS), 14)
        self.assertEqual(tables['exploratory_all_pairs'].query("metric == 'executed_shortfall_bps' and clustering == 'TEST_date'").shape[0], 36)
        tails = tables['cvar'].query("metric == 'executed_shortfall_bps' and alpha == .95")
        self.assertTrue(tails.common_completed_cases.eq(6).all())
        self.assertTrue(tails.tail_status.eq('descriptive_sparse_tail').all())
        self.assertEqual(set(tables['hypothesis_tests'].metric),
                         {'executed_shortfall_bps', 'walking_bps'})
        self.assertIn('spread_bps', set(tables['cvar'].metric))
        self.assertEqual(len(tables['all_case_deadline_marked_losses']), 54)

    def test_one_incomplete_policy_removes_case_from_every_cost_comparison_only(self):
        data = program_fixture()
        mask = data.program_id.eq('0:1') & data.policy.eq('power_slopes')
        data.loc[mask, ['completed', 'executed_quantity', 'remaining_quantity']] = [False, 190., 10.]
        result = analyze_purchasing_risk(data)['tables']
        self.assertTrue(result['cvar'].common_completed_cases.eq(5).all())
        self.assertTrue(result['completion'].programs.eq(6).all())
        self.assertTrue(result['hypothesis_tests'].paired_cases.eq(5).all())
        incomplete = result['completion'][result['completion'].policy.eq('power_slopes')].iloc[0]
        self.assertEqual(incomplete.completed_programs, 5)
        self.assertEqual(incomplete.residual_quantity, 10.)

    def test_source_identity_and_target_mismatches_are_rejected(self):
        data = program_fixture()
        changed = data.copy();changed.loc[0, 'arrival_midpoint'] += 1
        with self.assertRaises(DataError):analyze_purchasing_risk(changed)

    def test_no_common_completed_cohort_preserves_waiting_and_residual_outcomes(self):
        data = program_fixture(cases_per_day=2)
        mask = data.policy.eq('power_slopes')
        data.loc[mask, ['completed', 'executed_quantity', 'remaining_quantity']] = [False, 190., 10.]
        result = analyze_purchasing_risk(data)['tables']
        self.assertTrue(result['cvar'].empty)
        self.assertEqual(len(result['waiting_cases']), len(data))
        self.assertEqual(len(result['all_case_deadline_marked_losses']), len(data))
        self.assertTrue(result['completion'].common_completed_cases.eq(0).all())
        changed = data.copy();changed.loc[0, 'feature_start_us'] = str(int(changed.loc[0, 'feature_start_us'])-1)
        with self.assertRaises(DataError):analyze_purchasing_risk(changed)
        changed = pd.concat([data, data.iloc[:1]], ignore_index=True)
        with self.assertRaises(DataError):analyze_purchasing_risk(changed)
        changed = data[data.policy.ne('flex_slopes')]
        with self.assertRaises(DataError):analyze_purchasing_risk(changed)

    def test_targets_and_scenarios_are_not_pooled_as_independent_samples(self):
        data = program_fixture(cases_per_day=2)
        alternate = data.copy();alternate['fee_per_child'] = .01
        result = analyze_purchasing_risk(pd.concat([data, alternate], ignore_index=True))['tables']
        self.assertEqual(result['cvar'].fee_per_child.nunique(), 2)
        self.assertTrue(result['cvar'].common_completed_cases.eq(2).all())
        self.assertTrue(result['hypothesis_tests'].source_dates.eq(1).all())


if __name__ == '__main__':
    unittest.main()
