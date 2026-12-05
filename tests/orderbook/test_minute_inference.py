"""Synthetic software fixtures only; not minute-deadline market evidence."""
from pathlib import Path
import sys
import unittest
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(Path(__file__).parent)]
from test_long_deadline_inference_v2 import fixture as long_fixture,partial,missing
from orderbook import minute_inference as m
from orderbook.purchasing_inference import holm_adjust,empirical_cvar,date_balanced_weights
from orderbook.python_data import DataError


def fixture(days=3,counts=None,eligible_dates=3,modes=m.OPERATIONAL_MODES,deadlines=m.DEADLINES):
    d=long_fixture(deadlines=deadlines,days=days,counts=counts,eligible_dates=eligible_dates)
    for field in ('capture_boundaries_observed','pending_boundary_cancellations','captures_quarantined',
                  'qualified_capture_resumptions','suspension_observed_rows'):d[field]=0
    d['initial_session_id']='source-1';d['last_capture_session_id']='source-1';d['terminal_mark_session_id']='source-1'
    return pd.concat([d.assign(operational_mode=mode) for mode in modes],ignore_index=True)


def analyze(d,**kwargs):
    return m.analyze_minute_purchasing(d,config=m.MinuteInferenceConfig(enable_bootstrap=False,**kwargs))['tables']


class MinuteInferenceTests(unittest.TestCase):
    def test_modes_deadlines_all_started_and_primary_secondary_family_sizes(self):
        t=analyze(fixture())
        self.assertEqual(set(t['all_started_cases'].operational_mode),set(m.OPERATIONAL_MODES))
        self.assertEqual(set(t['policy_summary'].deadline_seconds),set(m.DEADLINES))
        self.assertTrue(t['policy_summary'].programs.eq(6).all())
        tests=t['joint_deadline_hypothesis_tests']
        group=[*m.BASE_SCENARIO,'cohort','metric','contrast_family']
        for _,g in tests.groupby(group):
            n=32 if g.iloc[0].contrast_family=='primary_fastest_8' else 24
            self.assertEqual(len(g),n)
            self.assertTrue(g.joint_multiplicity_family_size.eq(n).all())
            np.testing.assert_allclose(g.joint_deadline_holm_adjusted_p,holm_adjust(g.conditional_p_value),equal_nan=True)

    def test_primary_pairwise_samples_survive_an_unrelated_unfinished_policy(self):
        d=fixture();mask=d.policy.eq('flex_slopes')&d.program_id.eq('0')
        partial(d,mask,0.)
        t=analyze(d)
        pair=t['fastest_pairwise_cost_summary']
        within=pair[pair.cohort.eq('pairwise_fastest_completed')]
        self.assertTrue(within[within.model.eq('power_slopes')].paired_cases.eq(6).all())
        self.assertTrue(within[within.model.eq('flex_slopes')].paired_cases.eq(3).all())
        self.assertTrue(t['policy_summary'].common_completed_cases.eq(3).all())
        self.assertFalse(within.acquisition_cost_winner_selected.any())

    def test_pairwise_completion_requires_fastest_to_complete_too(self):
        d=fixture();partial(d,d.policy.eq('fastest_feasible')&d.program_id.eq('0'),.5)
        t=analyze(d)
        self.assertTrue(t['fastest_pairwise_cost_summary'].paired_cases.eq(3).all())
        self.assertTrue(t['policy_summary'].programs.eq(6).all())

    def test_all_four_pairwise_intersection_keeps_deadline_cost_population_fixed(self):
        d=fixture();partial(d,d.policy.eq('power_slopes')&d.deadline_seconds.eq(1800)&d.program_id.eq('0'),0.)
        t=analyze(d);p=t['fastest_pairwise_cost_summary'];p=p[p.model.eq('power_slopes')]
        self.assertEqual(set(p[p.cohort.eq('pairwise_fastest_completed')].paired_cases),{3,6})
        self.assertEqual(set(p[p.cohort.eq('pairwise_fastest_all_four_completed')].paired_cases),{3})

    def test_missing_marks_and_zero_completed_dates_stay_in_all_started_counts(self):
        d=fixture();mask=d.day.eq(sorted(d.day.unique())[1]);partial(d,mask,0.);missing(d,mask)
        d.loc[mask,'terminal_mark_session_id']=''
        t=analyze(d);day=t['daily_policy_summary'];day=day[day.day.eq(sorted(d.day.unique())[1])]
        self.assertTrue(day.programs.eq(2).all());self.assertTrue(day.completed_programs.eq(0).all())
        self.assertTrue(day.mean_residual_fraction.eq(1).all())
        self.assertTrue(t['policy_summary'].all_started_dates.eq(3).all())
        self.assertTrue(t['policy_summary'].common_marked_cases.eq(4).all())

    def test_mode_specific_terminal_observation_is_not_forced_to_match_other_mode(self):
        d=fixture();mask=d.operational_mode.eq('strict_stop');missing(d,mask);d.loc[mask,'terminal_mark_session_id']=''
        resume=d.operational_mode.eq('segment_resume_same_run_epoch')
        d.loc[resume,'qualified_capture_resumptions']=1;d.loc[resume,'capture_boundaries_observed']=1
        d.loc[resume,'last_capture_session_id']='source-2';d.loc[resume,'terminal_mark_session_id']='source-2'
        t=analyze(d)
        s=t['policy_summary'];self.assertTrue(s[s.operational_mode.eq('strict_stop')].common_marked_cases.eq(0).all())
        self.assertTrue(s[s.operational_mode.eq('segment_resume_same_run_epoch')].common_marked_cases.eq(6).all())

    def test_source_terminal_evidence_must_match_all_policies_within_mode(self):
        d=fixture();i=d.index[0];missing(d,d.index==i);d.loc[i,'terminal_mark_session_id']=''
        with self.assertRaises(DataError):analyze(d)

    def test_ten_second_legacy_or_other_deadline_and_precision_policy_rejected(self):
        for field,value in [('deadline_seconds',10),('deadline_seconds',120),('arithmetic_policy','legacy384_decimal'),
                            ('operational_mode','resume_anywhere')]:
            d=fixture();d.loc[d.index[0],field]=value
            with self.subTest(field=field,value=value),self.assertRaises(DataError):analyze(d)
        with self.assertRaises(DataError):m.MinuteInferenceConfig(primary_deadlines_seconds=(600,)).validate()
        with self.assertRaises(DataError):m.MinuteInferenceConfig(primary_deadlines_seconds=np.array(m.DEADLINES)).validate()

    def test_strict_stop_resume_counter_and_cross_capture_terminal_are_rejected(self):
        for field,value in [('qualified_capture_resumptions',1),('terminal_mark_session_id','another')]:
            d=fixture();d.loc[d.operational_mode.eq('strict_stop'),field]=value
            with self.subTest(field=field),self.assertRaises(DataError):analyze(d)

    def test_exact_quantity_and_area_guards_preserve_finite_underflow_residual(self):
        d=fixture();i=d.index[0]
        d.loc[i,'remaining_quantity_exact']='1e-400';d.loc[i,'remaining_quantity']=0.;d.loc[i,'completed']=False
        with self.assertRaises(DataError):analyze(d)
        d=fixture();d.loc[0,'held_quantity_seconds_exact']=str(Decimal(d.loc[0,'held_quantity_seconds_exact'])+Decimal('0.0001'))
        with self.assertRaises(DataError):analyze(d)

    def test_positive_exact_underflow_residual_is_retained_as_unfinished(self):
        d=fixture();i=d.index[0]
        with localcontext() as arithmetic:
            arithmetic.prec=1024
            Q=Decimal('200');R=Decimal('1e-400');X=Q-R;T=Decimal(int(d.loc[i,'deadline_seconds']))
            d.loc[i,['executed_quantity_exact','remaining_quantity_exact']]=[str(X),str(R)]
            d.loc[i,['executed_quantity','remaining_quantity','completed']]=[float(X),float(R),False]
            for exact,numeric,value in [('unfilled_quantity_seconds_exact','unfilled_quantity_seconds',(Q+R)*T/2),
                 ('held_quantity_seconds_exact','held_quantity_seconds',X*T/2),
                 ('unfilled_squared_quantity_seconds_exact','unfilled_squared_quantity_seconds',(Q*Q+R*R)*T/2)]:
                d.loc[i,exact]=str(value);d.loc[i,numeric]=float(value)
        t=analyze(d);row=t['all_started_cases'].iloc[0]
        self.assertFalse(row.completed);self.assertEqual(Decimal(row.remaining_quantity_exact),R)
        d.loc[i,'completed']=True
        with self.assertRaises(DataError):analyze(d)

    def test_equal_date_pairwise_means_and_cvar_are_not_equal_case(self):
        d=fixture(counts=[1,2,5]);t=analyze(d)
        p=t['fastest_pairwise_cost_summary'];p=p[p.model.eq('flex_slopes')&p.cohort.eq('pairwise_fastest_completed')]
        self.assertTrue(np.abs(p.model_equal_date_mean_bps-p.model_equal_case_mean_bps).gt(1e-5).all())
        c=t['fastest_pairwise_cvar'];c=c[c.model.eq('flex_slopes')&c.cohort.eq('pairwise_fastest_completed')&c.weighting.eq('equal_date')&c.alpha.eq(.95)]
        z=t['all_started_cases'];z=z[z.operational_mode.eq(m.OPERATIONAL_MODES[0])&z.deadline_seconds.eq(300)&z.policy.eq('flex_slopes')]
        expected=empirical_cvar(z.executed_shortfall_bps,.95,date_balanced_weights(z.day),z.day)['cvar']
        self.assertAlmostEqual(c.iloc[0].model_cvar,expected)

    def test_missing_deadline_grid_does_not_silently_reduce_joint_family(self):
        t=analyze(fixture(deadlines=(300,600,900)))
        self.assertTrue(t['joint_deadline_hypothesis_tests'].joint_deadline_holm_adjusted_p.isna().all())
        self.assertFalse(t['joint_deadline_hypothesis_tests'].complete_supplied_deadline_grid.any())
        self.assertNotIn('pairwise_fastest_all_four_completed',set(t['fastest_pairwise_cost_summary'].cohort))

    def test_unavailable_pairwise_tests_keep_all_thirty_two_slots(self):
        d=fixture();partial(d,d.policy.eq('flex_slopes'),0.)
        t=analyze(d);g=t['joint_deadline_hypothesis_tests'];g=g[g.operational_mode.eq('strict_stop')&g.cohort.eq('pairwise_fastest_completed')]
        self.assertEqual(len(g),32);self.assertEqual(int(g.conditional_p_value.isna().sum()),4)
        np.testing.assert_allclose(g.joint_deadline_holm_adjusted_p,holm_adjust(g.conditional_p_value),equal_nan=True)

    def test_bootstrap_resamples_dates_and_keeps_five_eligible_date_and_tail_guards(self):
        self.assertEqual(m.MinuteInferenceConfig().bootstrap_seed,20261115)
        dates=np.repeat([str(i) for i in range(8)],2);a=np.arange(16,dtype=float);b=np.zeros(16)
        cfg=m.MinuteInferenceConfig(bootstrap_replicates=100)
        support=np.zeros(16,bool);support[:8]=True
        unavailable=m.paired_date_bootstrap(a,b,dates,support,config=cfg)
        self.assertTrue(unavailable['ci_status'].startswith('unavailable'))
        eligible=np.ones(16,bool);ta=empirical_cvar(a,.99,dates=dates);tb=empirical_cvar(b,.99,dates=dates)
        sparse=m.paired_date_bootstrap(a,b,dates,eligible,config=cfg,alpha=.99,tail_support=[ta,tb])
        self.assertEqual(sparse['ci_status'],'unavailable_sparse_observed_tail_support')
        ready=m.paired_date_bootstrap(a,b,dates,eligible,config=cfg)
        self.assertEqual(ready['bootstrap_replicates'],100);self.assertEqual(ready['source_dates'],8)

    def test_no_duplicate_physical_start_or_changed_anchor_between_modes(self):
        d=fixture();d.loc[d.operational_mode.eq('segment_resume_same_run_epoch'),'start_us']=d.loc[d.operational_mode.eq('segment_resume_same_run_epoch'),'start_us'].map(lambda x:str(int(x)+1))
        with self.assertRaises(DataError):analyze(d)


if __name__=='__main__':unittest.main()
