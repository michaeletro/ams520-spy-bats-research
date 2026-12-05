"""Synthetic arithmetic and inference fixtures; no market findings or orders."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'research/liquidity_aware_hedging'))
from orderbook.daily_gap_inference import (GapInferenceConfig, analyze_daily_gap_purchasing,
    paired_date_bootstrap, _bootstrap_cvar, POLICIES, DEFAULT_CONTRASTS)
from orderbook.purchasing_inference import empirical_cvar
from orderbook.python_data import DataError


def fixture(days=8, counts=None, quantity=200., eligible_dates=3):
    rows = []
    for day in range(days):
        date = (pd.Timestamp('2026-10-07')+pd.Timedelta(days=day)).strftime('%Y-%m-%d')
        count = counts[day] if counts else 2
        for case in range(count):
            wall = pd.Timestamp(date+'T14:00:00Z').value//1000+case*30_000_000
            start = 2**53+day*10**14+case*30_000_000_000
            for policy in POLICIES:
                cost = (-.2+day*.1+case*.01)
                if policy == 'flex_slopes':
                    cost += (-.3 if day == 0 else .1)
                principal = quantity*100*(1+cost/10000)
                learned = policy.startswith(('power_', 'flex_'))
                eligible = learned and day < eligible_dates
                rows.append(dict(track='strict_history', target_quantity=quantity, risk_bps=0., fee_per_child=0.,
                    program_id=str(case), day=date, policy=policy, completed=True,
                    executed_quantity=quantity, remaining_quantity=0., start_us=str(wall),
                    deadline_us=str(wall+10_000_000), start_ns=str(start), deadline_ns=str(start+10_000_000_000),
                    information_start_us=str(wall), information_end_us=str(wall+10_000_000),
                    component_history_start_us=str(wall-10_000_000), component_end_us=str(wall+10_000_000),
                    case_model_eligible=day<eligible_dates, case_model_eligible_snapshots=2 if day<eligible_dates else 0,
                    case_feature_qualified_snapshots=5, case_causal_model_available_snapshots=5 if day<eligible_dates else 0,
                    arrival_midpoint=100., qualified_terminal_quote_available=True, terminal_midpoint=100.02,
                    terminal_mark_grid_id='q:'+str(start+10_000_000_000), terminal_mark_us=str(wall+10_000_000),
                    terminal_mark_ns=str(start+10_000_000_000), research_principal=principal, research_fees=0.,
                    executed_shortfall_bps=cost, marked_shortfall_bps=cost,
                    unfilled_quantity_seconds=quantity*5, unfilled_squared_quantity_seconds=quantity**2*5,
                    held_quantity_seconds=quantity*5, model_eligible_decisions=2 if eligible else 0,
                    model_active_decisions=2 if eligible else 0, model_available_decisions=2 if eligible else 0,
                    feature_available_decisions=2 if eligible else 0, fallback_decisions=0 if eligible or not learned else 5,
                    total_decisions=5, cancellation_count=0, expected_price_change_bps=0., learned_price_models=0))
    return pd.DataFrame(rows)


def set_fraction(data, mask, fraction):
    """One synthetic fill at5s; exact residual/held areas include the other5s."""
    for i in data.index[mask]:
        q = data.loc[i, 'target_quantity']; filled = q*fraction; residual = q-filled
        cost = data.loc[i, 'executed_shortfall_bps']
        data.loc[i, ['completed', 'executed_quantity', 'remaining_quantity']] = [residual == 0, filled, residual]
        data.loc[i, 'research_principal'] = filled*100*(1+cost/10000)
        data.loc[i, 'executed_shortfall_bps'] = cost*fraction
        data.loc[i, 'marked_shortfall_bps'] = cost*fraction+10000*residual*.02/(q*100)
        data.loc[i, 'unfilled_quantity_seconds'] = q*5+residual*5
        data.loc[i, 'unfilled_squared_quantity_seconds'] = q*q*5+residual*residual*5
        data.loc[i, 'held_quantity_seconds'] = filled*5


def analyze(data):
    return analyze_daily_gap_purchasing(data, config=GapInferenceConfig(enable_bootstrap=False))['tables']


class GapCohortTests(unittest.TestCase):
    def test_all_started_dates_survive_zero_completion_and_partial_cheap_legs(self):
        d = fixture(); mask = d.day.eq(sorted(d.day.unique())[2])
        set_fraction(d, mask, 0.)
        t = analyze(d)
        self.assertEqual(len(t['daily_policy_summary']), 8*9)
        day = t['daily_policy_summary'][t['daily_policy_summary'].day.eq(sorted(d.day.unique())[2])]
        self.assertTrue(day.completed_programs.eq(0).all())
        self.assertTrue(day.mean_residual_fraction.eq(1).all())
        self.assertTrue(day.mean_target_wait_area_seconds.eq(10).all())
        self.assertTrue(t['policy_summary'].programs.eq(16).all())
        self.assertTrue(t['policy_summary'].common_completed_cases.eq(14).all())
        self.assertEqual(set(t['cvar'].cohort), {'common_observed_deadline_mark', 'conditional_all_policy_completed'})
        self.assertFalse(t['comparison_guard'].acquisition_cost_winner_selected.any())
        self.assertEqual(len(t['hypothesis_tests']), 14*8)

    def test_one_incomplete_policy_excludes_case_for_every_completed_cost_policy(self):
        d = fixture(days=3)
        mask = d.day.eq(sorted(d.day.unique())[1]) & d.program_id.eq('0') & d.policy.eq('flex_slopes')
        set_fraction(d, mask, .5)
        t = analyze(d)
        conditional = t['cvar'][t['cvar'].cohort.eq('conditional_all_policy_completed')]
        self.assertTrue(conditional.common_cases.eq(5).all())
        marked = t['cvar'][t['cvar'].cohort.eq('common_observed_deadline_mark')]
        self.assertTrue(marked.common_cases.eq(6).all())
        guard = t['comparison_guard'].query("model == 'flex_slopes' and reference_policy == 'twap'").iloc[0]
        self.assertFalse(guard.no_worse_completion_and_residual)

    def test_missing_deadline_quote_stays_missing_even_if_all_targets_complete(self):
        d = fixture(days=2); mask = d.program_id.eq('0')
        d.loc[mask, 'qualified_terminal_quote_available'] = False
        d.loc[mask, ['terminal_midpoint', 'marked_shortfall_bps']] = np.nan
        d.loc[mask, ['terminal_mark_grid_id', 'terminal_mark_us', 'terminal_mark_ns']] = ''
        t = analyze(d)
        self.assertTrue(t['all_started_cases'].loc[mask, 'marked_shortfall_bps'].isna().all())
        self.assertTrue(t['cvar'].query("cohort == 'common_observed_deadline_mark'").common_cases.eq(2).all())
        self.assertTrue(t['cvar'].query("cohort == 'conditional_all_policy_completed'").common_cases.eq(4).all())
        d.loc[mask, 'marked_shortfall_bps'] = 0.
        with self.assertRaisesRegex(DataError, 'Missing quote'):
            analyze(d)

    def test_all_incomplete_has_unavailable_completed_cost_not_zero(self):
        d = fixture(days=2); set_fraction(d, d.policy.eq('flex_slopes'), 0.)
        t = analyze(d)
        unavailable = t['cvar'].query("cohort == 'conditional_all_policy_completed'")
        self.assertTrue(unavailable.cvar.isna().all())
        self.assertTrue(unavailable.observations.eq(0).all())
        daily = t['daily_paired_effects'].query("cohort == 'conditional_all_policy_completed'")
        self.assertEqual(set(daily.day), set(d.day))
        self.assertTrue(daily.mean_delta.isna().all())

    def test_equal_date_mean_and_all_14_contrasts_with_holm(self):
        d = fixture(days=3, counts=[1, 4, 2]); t = analyze(d)
        test = t['hypothesis_tests'].query("metric == 'executed_shortfall_bps' and model == 'flex_slopes' and reference_policy == 'twap'").iloc[0]
        self.assertAlmostEqual(test.observed_mean_delta, (-.3+.1+.1)/3)
        self.assertNotAlmostEqual(test.observed_mean_delta, (-.3+.1*4+.1*2)/7)
        self.assertEqual(test.clusters, 3)
        self.assertEqual(test.multiplicity_family_size, 14)
        self.assertEqual(test.enumerated_permutations, 8)
        for _, g in t['hypothesis_tests'].groupby(['cohort','metric']):
            self.assertEqual(len(g), len(DEFAULT_CONTRASTS))
            self.assertTrue(g.holm_adjusted_conditional_p.ge(g.conditional_p_value).all())

    def test_fallback_dates_do_not_become_model_eligible_dates(self):
        d = fixture(eligible_dates=3); t = analyze_daily_gap_purchasing(d)['tables']
        x = t['hypothesis_tests'].query("metric == 'completion_fraction' and model == 'power_slopes' and reference_policy == 'twap'").iloc[0]
        self.assertEqual(x.source_dates, 8); self.assertEqual(x.model_eligible_dates, 3)
        self.assertEqual(x.model_active_dates, 3); self.assertEqual(x.nonzero_clusters, 0)
        self.assertTrue(pd.isna(x.ci_low)); self.assertIn('insufficient', x.ci_status)
        self.assertEqual(len(t['model_coverage']), 8*9)

    def test_case_eligibility_is_independent_of_policy_actions(self):
        d=fixture(eligible_dates=5)
        d.loc[d.policy.str.startswith(('power_','flex_')), ['model_eligible_decisions','model_active_decisions']] = 0
        t=analyze_daily_gap_purchasing(d)['tables']
        x=t['hypothesis_tests'].query("metric == 'completion_fraction' and model == 'power_slopes' and reference_policy == 'twap'").iloc[0]
        self.assertEqual(x.model_eligible_dates,5)
        self.assertEqual(x.model_active_dates,0)
        self.assertTrue(np.isfinite(x.ci_low))
        before=d.information_start_us.copy()
        pd.testing.assert_series_equal(t['all_started_cases'].information_start_us,before)
        bad=d.copy();bad.loc[0,'case_model_eligible']=False
        with self.assertRaises(DataError):analyze(bad)

    def test_components_use_conservative_history_before_completion_filter(self):
        d = fixture(days=1)
        second = d.program_id.eq('1')
        for col in ['start_us','deadline_us','terminal_mark_us','information_end_us','component_history_start_us','component_end_us']:
            d.loc[second,col] = d.loc[second,col].map(lambda x:str(int(x)-15_000_000))
        # Native identity stays a10s obligation; overlapping source footprints are diagnostic.
        t = analyze(d)
        self.assertEqual(t['information_components'].information_component.nunique(), 1)
        self.assertTrue(t['information_components'].scope.str.contains('no_component').all())

    def test_common_case_validation_and_malformed_evidence_fail_closed(self):
        d = fixture(days=1)
        with self.assertRaises(DataError):analyze(d.iloc[1:])
        with self.assertRaises(DataError):analyze(pd.concat([d,d.iloc[:1]],ignore_index=True))
        for col,value in [('completed','True'),('start_ns',1.5),('model_eligible_decisions',-1),('marked_shortfall_bps',999.),('unfilled_quantity_seconds',0.)]:
            bad=d.copy();bad[col]=bad[col].astype(object);bad.loc[0,col]=value
            with self.subTest(col=col),self.assertRaises(DataError):analyze(bad)
        second=fixture(days=1,quantity=250.)
        with self.assertRaises(DataError):analyze(pd.concat([d,second[second.program_id.ne('0')]],ignore_index=True))

    def test_simulator_schema_and_missing_mark_integration(self):
        sys.path.insert(0, str(Path(__file__).parent))
        from test_daily_gap_purchasing import fixture as source_fixture, invalid
        from orderbook.daily_gap_purchasing import simulate_gap_program
        from orderbook.portfolio_acquisition import AcquisitionConfig
        rows=source_fixture();invalid(rows,10)
        outcomes=[simulate_gap_program(rows,p,AcquisitionConfig(quantity=200.))['outcome'] for p in POLICIES]
        for row in outcomes:
            row.update(case_model_eligible=False,case_model_eligible_snapshots=0,
                case_feature_qualified_snapshots=0,case_causal_model_available_snapshots=0,
                component_history_start_us=str(int(row['start_us'])-10_000_000),
                component_end_us=row['information_end_us'])
        t=analyze(pd.DataFrame(outcomes))
        self.assertEqual(len(t['all_started_cases']),9)
        self.assertFalse(t['case_coverage'].common_qualified_deadline_mark.any())
        self.assertTrue(t['cvar'].query("cohort == 'common_observed_deadline_mark'").cvar.isna().all())


class GapTailBootstrapTests(unittest.TestCase):
    def test_signed_fractional_tied_tail_keeps_gains_and_support(self):
        d = fixture(days=5, eligible_dates=5)
        # All targets complete; every policy receives a negative-cost distribution.
        d['research_principal'] = d.target_quantity*100*(1-.2/10000)
        d[['executed_shortfall_bps','marked_shortfall_bps']] = -.2
        t = analyze(d); tails=t['cvar']
        self.assertTrue(np.allclose(tails.cvar,-.2))
        self.assertTrue(tails.tail_observed_cases.eq(10).all())
        self.assertTrue(tails.tail_observed_dates.eq(5).all())

    def test_paired_mean_bootstrap_is_deterministic_and_date_balanced(self):
        dates=np.repeat(list('abcde'),[1,2,3,4,5]);a=np.repeat([1.,2.,3.,4.,5.],[1,2,3,4,5]);b=np.zeros(len(a));eligible=np.ones(len(a),bool)
        cfg=GapInferenceConfig(bootstrap_replicates=100)
        x=paired_date_bootstrap(a,b,dates,eligible,config=cfg)
        self.assertEqual(x,paired_date_bootstrap(a,b,dates,eligible,config=cfg))
        self.assertEqual(x['bootstrap_replicates'],100)
        self.assertLessEqual(x['ci_low'],3.);self.assertGreaterEqual(x['ci_high'],3.)
        eligible[:]=False;eligible[:6]=True
        withheld=paired_date_bootstrap(a,b,dates,eligible,config=cfg)
        self.assertTrue(np.isnan(withheld['ci_low']));self.assertEqual(withheld['model_eligible_dates'],3)

    def test_bootstrap_cvar_vectorization_matches_explicit_resampled_date_masses(self):
        x=np.array([-2.,1.,1.,3.,-1.,4.]);inverse=np.array([0,0,1,1,2,2]);counts=np.array([2,2,2]);multiplicity=np.array([[1,1,1],[3,0,0],[0,1,2]])
        for alpha in [.9,.95,.99]:
            actual=_bootstrap_cvar(x,inverse,multiplicity,counts,alpha)
            expected=[empirical_cvar(x,alpha,m[inverse]/(3*counts[inverse]))['cvar'] for m in multiplicity]
            np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_sparse_tail_interval_withheld_despite_eight_dates(self):
        dates=np.array(list('abcdefgh'));a=np.arange(8.);eligible=np.ones(8,bool)
        tails=[empirical_cvar(a,.95,dates=dates)]*2
        x=paired_date_bootstrap(a,a,dates,eligible,config=GapInferenceConfig(bootstrap_replicates=100),alpha=.95,tail_support=tails)
        self.assertTrue(np.isnan(x['ci_low']));self.assertIn('sparse',x['ci_status'])

    def test_invalid_bootstrap_and_config_inputs_rejected(self):
        for values in [[True,False],[1.,np.nan]]:
            with self.assertRaises(DataError):paired_date_bootstrap(values,[0.,0.],['a','b'],np.ones(2,bool))
        for kw in [dict(minimum_dates=3),dict(cvar_levels=(1.,)),dict(bootstrap_replicates=True),dict(enable_bootstrap='yes')]:
            with self.assertRaises(DataError):GapInferenceConfig(**kw).validate()


if __name__=='__main__':unittest.main()
