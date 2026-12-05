"""Synthetic arithmetic/protocol fixtures only; never empirical purchasing evidence."""
from pathlib import Path
import sys
import unittest
import json
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
from fractions import Fraction
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/liquidity_aware_hedging'))
sys.path.insert(0,str(Path(__file__).parent))
from test_daily_gap_inference import fixture as ten_fixture
from orderbook.long_deadline_inference_v2 import (LongDeadlineInferenceConfig,
    analyze_long_deadline_purchasing, PLANNER_CONTRACT, POLICIES, DEFAULT_CONTRASTS)
from orderbook.daily_gap_inference import GapInferenceConfig,analyze_daily_gap_purchasing
from orderbook.purchasing_inference import holm_adjust
from orderbook.python_data import DataError


def fixture(deadlines=(10,30,60,120),days=3,counts=None,quantity=200.,eligible_dates=3):
    old=ten_fixture(days=days,counts=counts,quantity=quantity,eligible_dates=eligible_dates)
    parts=[]
    for T in deadlines:
        d=old.copy(deep=True);d['deadline_seconds']=T;d['forecast_seconds']=10;d['history_seconds']=10
        d['planner_contract']=PLANNER_CONTRACT;d['milestone_noop_decisions']=0;d['planner_infeasible_decisions']=0
        d['arithmetic_policy']='legacy384_decimal' if T==10 else 'finite_child384_division_guard1024'
        for col,start,scale in [('deadline_ns','start_ns',10**9),('terminal_mark_ns','start_ns',10**9),
                ('deadline_us','start_us',10**6),('terminal_mark_us','start_us',10**6),
                ('component_end_us','start_us',10**6),('information_end_us','start_us',10**6)]:
            d[col]=d[start].map(lambda x:str(int(x)+T*scale))
        d['terminal_mark_grid_id']=d.deadline_ns.map(lambda x:'q:'+x)
        d['unfilled_quantity_seconds']=quantity*T/2
        d['unfilled_squared_quantity_seconds']=quantity**2*T/2
        d['held_quantity_seconds']=quantity*T/2
        for exact,numeric in [('target_quantity_exact','target_quantity'),('executed_quantity_exact','executed_quantity'),
                ('remaining_quantity_exact','remaining_quantity'),('unfilled_quantity_seconds_exact','unfilled_quantity_seconds'),
                ('unfilled_squared_quantity_seconds_exact','unfilled_squared_quantity_seconds'),('held_quantity_seconds_exact','held_quantity_seconds')]:
            d[exact]=d[numeric].map(lambda x:str(Decimal(str(x))))
        parts.append(d)
    return pd.concat(parts,ignore_index=True)


def partial(d,mask,fraction):
    for i in d.index[mask]:
        Q=Decimal(d.loc[i,'target_quantity_exact']);T=Decimal(int(d.loc[i,'deadline_seconds']));filled=Q*Decimal(str(fraction));residual=Q-filled
        cost=d.loc[i,'executed_shortfall_bps'];d.loc[i,['completed','executed_quantity','remaining_quantity']]=[residual==0,float(filled),float(residual)]
        d.loc[i,['executed_quantity_exact','remaining_quantity_exact']]=[str(filled),str(residual)]
        d.loc[i,'research_principal']=float(filled)*100*(1+cost/10000)
        d.loc[i,'executed_shortfall_bps']=cost*fraction
        d.loc[i,'marked_shortfall_bps']=cost*fraction+10000*float(residual)*.02/(float(Q)*100)
        for exact,numeric,value in [('unfilled_quantity_seconds_exact','unfilled_quantity_seconds',(Q+residual)*T/2),
                ('unfilled_squared_quantity_seconds_exact','unfilled_squared_quantity_seconds',(Q*Q+residual*residual)*T/2),
                ('held_quantity_seconds_exact','held_quantity_seconds',filled*T/2)]:
            d.loc[i,exact]=str(value);d.loc[i,numeric]=float(value)


def missing(d,mask):
    d.loc[mask,'qualified_terminal_quote_available']=False
    d.loc[mask,['terminal_midpoint','marked_shortfall_bps']]=np.nan
    d.loc[mask,['terminal_mark_grid_id','terminal_mark_us','terminal_mark_ns']]=''


def analyze(d,**config):
    return analyze_long_deadline_purchasing(d,config=LongDeadlineInferenceConfig(enable_bootstrap=False,**config))['tables']


class LongDeadlineValidationTests(unittest.TestCase):
    def test_native120_exposure_is_not_rescaled_to10(self):
        d=fixture(deadlines=(120,),days=1);partial(d,d.index>=0,0.)
        t=analyze(d);self.assertTrue(t['policy_summary'].mean_target_wait_area_seconds.eq(120).all())
        self.assertTrue(t['policy_summary'].mean_remaining_squared_seconds.eq(120).all())
        self.assertTrue(t['all_started_cases'].start_ns.map(int).ge(2**53).all())
        self.assertTrue((t['all_started_cases'].deadline_ns.map(int)-t['all_started_cases'].start_ns.map(int)).eq(120*10**9).all())

    def test_wrong_duration_or_scaled_clock_fails_closed(self):
        d=fixture(deadlines=(120,),days=1)
        for col,value in [('deadline_ns',str(int(d.loc[0,'start_ns'])+10*10**9)),('deadline_us',str(int(d.loc[0,'start_us'])+10*10**6)),
                ('forecast_seconds',120),('history_seconds',120),('planner_contract','repeated_long_forecast'),('expected_price_change_bps',.01)]:
            bad=d.copy();bad[col]=bad[col].astype(object);bad.loc[0,col]=value
            with self.subTest(col=col),self.assertRaises(DataError):analyze(bad)

    def test_exact_quantity_and_QT_area_strings_required(self):
        d=fixture(deadlines=(60,),days=1)
        for col,value in [('held_quantity_seconds_exact','0'),('unfilled_squared_quantity_seconds_exact','NaN'),
                ('executed_quantity_exact','199'),('unfilled_quantity_seconds_exact',6000.)]:
            bad=d.copy();bad[col]=bad[col].astype(object);bad.loc[0,col]=value
            with self.subTest(col=col),self.assertRaises(DataError):analyze(bad)

    def test_exact_positive_residual_cannot_become_complete_by_float_underflow(self):
        d=fixture(deadlines=(60,),days=1);i=0
        with localcontext() as context:
            context.prec=2048;Q=Decimal(200);R=Decimal('1e-400');E=Q-R;T=Decimal(60)
            d.loc[i,['completed','executed_quantity','remaining_quantity']]=[False,float(E),float(R)]
            d.loc[i,['executed_quantity_exact','remaining_quantity_exact']]=[str(E),str(R)]
            for exact,numeric,value in [('unfilled_quantity_seconds_exact','unfilled_quantity_seconds',(Q+R)*T/2),
                    ('unfilled_squared_quantity_seconds_exact','unfilled_squared_quantity_seconds',(Q*Q+R*R)*T/2),
                    ('held_quantity_seconds_exact','held_quantity_seconds',E*T/2)]:
                d.loc[i,exact]=str(value);d.loc[i,numeric]=float(value)
        t=analyze(d);self.assertFalse(t['all_started_cases'].loc[i,'completed'])
        self.assertEqual(t['all_started_cases'].loc[i,'remaining_quantity'],0.)
        d.loc[i,'completed']=True
        with self.assertRaisesRegex(DataError,'exact zero'):analyze(d)

    def test_shared_start_identity_unchanged_across_deadlines(self):
        d=fixture(days=1);mask=d.deadline_seconds.eq(60)
        for col in ['start_us','deadline_us','terminal_mark_us','component_end_us','information_end_us']:
            d.loc[mask,col]=d.loc[mask,col].map(lambda x:str(int(x)+1))
        with self.assertRaisesRegex(DataError,'shared start'):analyze(d)

    def test_missing_mark_never_created_even_for_complete_target(self):
        d=fixture(days=2);mask=d.deadline_seconds.eq(30)&d.program_id.eq('0');missing(d,mask)
        t=analyze(d)
        self.assertTrue(t['all_started_cases'].loc[mask,'marked_shortfall_bps'].isna().all())
        d.loc[mask,'marked_shortfall_bps']=0.
        with self.assertRaises(DataError):analyze(d)

    def test_partial_risk_grid_is_valid_and_cross_comparison_unavailable(self):
        baseline=fixture(days=1);sensitivity=baseline[baseline.deadline_seconds.eq(60)].copy();sensitivity['risk_bps']=.1
        t=analyze(pd.concat([baseline,sensitivity],ignore_index=True))
        self.assertEqual(set(t['policy_summary'].risk_bps),{0.,.1})
        c=t['cross_deadline_coverage'].query('risk_bps==0.1')
        self.assertTrue(c.status.eq('unavailable_incomplete_supplied_deadline_grid').all())
        self.assertFalse(c.included_in_common_cohort.any())
        j=t['joint_deadline_hypothesis_tests'].query('risk_bps==0.1')
        self.assertTrue(j.joint_deadline_holm_adjusted_p.isna().all())
        self.assertFalse(j.complete_supplied_deadline_grid.any())

    def test_same_started_case_universe_required_even_for_partial_grid(self):
        d=fixture(days=1);d=d[~(d.deadline_seconds.eq(120)&d.program_id.eq('0'))]
        with self.assertRaisesRegex(DataError,'identical started'):analyze(d)

    def test_T10_matches_preserved_inference_without_clock_rewriting(self):
        d=fixture(deadlines=(10,),days=2)
        old=analyze_daily_gap_purchasing(d,config=GapInferenceConfig(enable_bootstrap=False))['tables'];new=analyze(d)
        for name,fields in [('policy_summary',['policy','completed_programs','mean_completion_fraction','mean_target_wait_area_seconds']),
                ('hypothesis_tests',['cohort','metric','model','reference_policy','observed_mean_delta','conditional_p_value','holm_adjusted_conditional_p']),
                ('cvar',['policy','cohort','weighting','alpha','cvar','var','empirical_mean'])]:
            pd.testing.assert_frame_equal(old[name][fields].reset_index(drop=True),new[name][fields].reset_index(drop=True))

    def test_actual_simulator_schema60_integration(self):
        from test_long_deadline_purchasing import fixture as source_fixture
        from orderbook.long_deadline_purchasing import LongDeadlineConfig,simulate_long_deadline_program
        outcomes=[simulate_long_deadline_program(source_fixture(61),p,
            LongDeadlineConfig(quantity=200.,deadline_seconds=60))['outcome'] for p in POLICIES]
        for row in outcomes:
            row.update(case_model_eligible=False,case_model_eligible_snapshots=0,
                case_feature_qualified_snapshots=0,case_causal_model_available_snapshots=0,
                component_history_start_us=str(int(row['start_us'])-10_000_000),component_end_us=row['information_end_us'])
        t=analyze(pd.DataFrame(outcomes))
        self.assertEqual(len(t['all_started_cases']),9)
        self.assertEqual(set(t['all_started_cases'].deadline_seconds),{60})
        self.assertTrue(t['policy_summary'].mean_target_wait_area_seconds.between(0,60).all())

    def test_actual120_simulator_repeating_pace_and_finite_bookkeeping(self):
        from test_long_deadline_purchasing import fixture as source_fixture
        from orderbook.long_deadline_purchasing import LongDeadlineConfig,simulate_long_deadline_program
        source=source_fixture(121)
        asks=[[str(Decimal('100.01')+Decimal('.01')*i),'25'] for i in range(10)]
        for row in source:row['ask_ladder_json']=json.dumps(asks)
        outcomes=[simulate_long_deadline_program(source,p,
            LongDeadlineConfig(quantity=250.,deadline_seconds=120))['outcome'] for p in POLICIES]
        for row in outcomes:
            row.update(case_model_eligible=False,case_model_eligible_snapshots=0,
                case_feature_qualified_snapshots=0,case_causal_model_available_snapshots=0,
                component_history_start_us=str(int(row['start_us'])-10_000_000),component_end_us=row['information_end_us'])
        t=analyze(pd.DataFrame(outcomes));self.assertEqual(len(t['all_started_cases']),9)
        self.assertTrue(t['all_started_cases'].completed.all())
        self.assertTrue(t['all_started_cases'].remaining_quantity_exact.map(Decimal).eq(0).all())


class LongDeadlineCrossCohortTests(unittest.TestCase):
    def test_ALL4_and_LONG3_completed_intersections_are_distinct(self):
        d=fixture(days=2);mask=d.deadline_seconds.eq(10)&d.program_id.eq('0')&d.policy.eq('flex_slopes');partial(d,mask,.5)
        t=analyze(d);c=t['cross_deadline_coverage']
        a=c[c.cohort.eq('cross_all_four_deadlines_ALL9_completed')]
        b=c[c.cohort.eq('cross_long_30_60_120_ALL9_completed')]
        self.assertEqual(a.included_in_common_cohort.sum(),2);self.assertEqual(b.included_in_common_cohort.sum(),4)
        tails=t['cvar'];self.assertTrue(tails[tails.cohort.eq('cross_all_four_deadlines_ALL9_completed')].common_cases.eq(2).all())
        self.assertTrue(tails[tails.cohort.eq('cross_long_30_60_120_ALL9_completed')].common_cases.eq(4).all())

    def test_actual_mark_intersection_does_not_remove_other_completed_costs(self):
        d=fixture(days=2);missing(d,d.deadline_seconds.eq(30)&d.program_id.eq('0'))
        t=analyze(d);c=t['cross_deadline_coverage']
        self.assertEqual(c.query("cohort=='cross_all_four_deadlines_common_terminal_mark'").included_in_common_cohort.sum(),2)
        self.assertEqual(c.query("cohort=='cross_all_four_deadlines_ALL9_completed'").included_in_common_cohort.sum(),4)

    def test_reference_only27_and18_families_not_all_pairs(self):
        d=fixture(days=3);t=analyze(d);c=t['cross_deadline_comparisons']
        for cohort,family,ref,alternatives in [('cross_all_four_deadlines_ALL9_completed',27,10,{30,60,120}),
                ('cross_long_30_60_120_ALL9_completed',18,30,{60,120}),('cross_all_four_deadlines_common_terminal_mark',27,10,{30,60,120})]:
            g=c[c.cohort.eq(cohort)];self.assertEqual(len(g),family)
            self.assertTrue(g.reference_deadline_seconds.eq(ref).all());self.assertEqual(set(g.deadline_seconds),alternatives)
            self.assertTrue(g.multiplicity_family_size.eq(family).all());self.assertTrue(g.ci_low.isna().all())
            np.testing.assert_allclose(g.holm_adjusted_conditional_p,holm_adjust(g.conditional_p_value))

    def test_cross_deadline_cost_effects_are_paired_by_date_on_same_cases(self):
        d=fixture(days=3,counts=[1,4,2]);shift=d.deadline_seconds*.001
        d['research_principal']+=d.target_quantity*100*shift/10000;d['executed_shortfall_bps']+=shift;d['marked_shortfall_bps']+=shift
        t=analyze(d);g=t['cross_deadline_comparisons'].query("cohort=='cross_all_four_deadlines_ALL9_completed' and policy=='twap' and deadline_seconds==60").iloc[0]
        self.assertAlmostEqual(g.observed_mean_delta,.05);self.assertEqual(g.paired_cases,7);self.assertEqual(g.source_dates,3)
        self.assertAlmostEqual(g.conditional_p_value,.25)
        pairs=t['cross_deadline_paired_case_differences'];self.assertTrue(pairs.case_id.notna().all())

    def test_joint42_holm_retains_complete_family_and_T10_is_separate(self):
        t=analyze(fixture(days=3));h=t['hypothesis_tests'];j=t['joint_deadline_hypothesis_tests']
        self.assertTrue(h[h.deadline_seconds.eq(10)].joint_deadline_holm_adjusted_p.isna().all())
        self.assertTrue(j.complete_supplied_deadline_grid.all());self.assertTrue(j.joint_multiplicity_family_size.eq(42).all())
        for _,g in j.groupby(['track','target_quantity','risk_bps','fee_per_child','cohort','metric']):
            self.assertEqual(len(g),42);np.testing.assert_allclose(g.joint_deadline_holm_adjusted_p,holm_adjust(g.conditional_p_value),equal_nan=True)

    def test_joint42_missing_tests_count_toward_declared_family(self):
        d=fixture(days=8);mask=d.policy.eq('power_slopes')
        d.loc[mask,'research_principal']+=d.loc[mask,'target_quantity']*100*.1/10000
        d.loc[mask,'executed_shortfall_bps']+=.1;d.loc[mask,'marked_shortfall_bps']+=.1
        missing(d,d.deadline_seconds.eq(120))
        t=analyze(d);j=t['joint_deadline_hypothesis_tests']
        g=j.query("cohort=='common_observed_deadline_mark' and metric=='marked_shortfall_bps'")
        self.assertEqual(len(g),42);self.assertEqual(g.conditional_p_value.notna().sum(),28)
        p=g.query("model=='power_slopes' and reference_policy=='power_no_slopes' and deadline_seconds==60").iloc[0]
        self.assertAlmostEqual(p.conditional_p_value,2/256)
        self.assertAlmostEqual(p.joint_deadline_holm_adjusted_p,42*2/256)

    def test_empty_completed_cross_cohort_is_unavailable_not_zero(self):
        d=fixture(days=2);partial(d,d.deadline_seconds.eq(10)&d.policy.eq('flex_slopes'),0.)
        t=analyze(d);c=t['cvar'].query("cohort=='cross_all_four_deadlines_ALL9_completed'")
        self.assertTrue(c.cvar.isna().all());self.assertTrue(c.common_cases.eq(0).all())
        j=t['joint_deadline_hypothesis_tests'].query("cohort=='cross_all_four_deadlines_ALL9_completed'")
        self.assertTrue(j.conditional_p_value.isna().all());self.assertTrue(j.joint_multiplicity_family_size.eq(42).all())
        daily=t['cross_deadline_daily_effects'].query("cohort=='cross_all_four_deadlines_ALL9_completed'")
        self.assertEqual(set(daily.day),set(d.day));self.assertTrue(daily.mean_delta.isna().all())

    def test_signed_tied_tails_preserved_across_deadline_cohorts(self):
        d=fixture(days=3);d['research_principal']=d.target_quantity*100*(1-.2/10000)
        d[['executed_shortfall_bps','marked_shortfall_bps']]=-.2
        t=analyze(d);self.assertTrue(np.allclose(t['cvar'].cvar,-.2))
        c=t['cross_deadline_cvar_differences'];self.assertTrue(np.allclose(c.delta_cvar,0.))

    def test_primary_bootstrap_onlyD60_and_model_eligible_support_retained(self):
        d=fixture(days=5,eligible_dates=5)
        t=analyze_long_deadline_purchasing(d,config=LongDeadlineInferenceConfig(bootstrap_replicates=100))['tables']
        h=t['hypothesis_tests'];self.assertTrue(h[h.deadline_seconds.ne(60)].ci_low.isna().all())
        primary=h.query("deadline_seconds==60 and cohort=='all_started'")
        self.assertTrue(primary.bootstrap_replicates.eq(100).all());self.assertTrue(primary.ci_low.notna().all())
        self.assertTrue(t['cross_deadline_comparisons'].ci_low.isna().all())
        sparse=fixture(deadlines=(60,),days=5,eligible_dates=3)
        s=analyze_long_deadline_purchasing(sparse,config=LongDeadlineInferenceConfig(bootstrap_replicates=100))['tables']['hypothesis_tests']
        self.assertTrue(s.ci_low.isna().all());self.assertTrue(s.model_eligible_dates.eq(3).all())

    def test_invalid_primary_deadline_config_rejected(self):
        for T in (True,0,121,60.):
            with self.subTest(T=T),self.assertRaises(DataError):LongDeadlineInferenceConfig(primary_deadline_seconds=T).validate()


class DeclaredPrecisionContractTests(unittest.TestCase):
    def represented_fixture(self,T=10):
        d=fixture(deadlines=(T,),days=1,quantity=150.);i=0
        with localcontext() as legacy:
            legacy.prec=384;legacy.rounding=ROUND_HALF_EVEN
            Q=Decimal(150);R=Decimal(10)/Decimal(7);represented=Q-R
        with localcontext() as exact:
            exact.prec=2048;true_X=Q-R
            X=represented if T==10 else true_X
            d.loc[i,['completed','executed_quantity','remaining_quantity']]=[False,float(X),float(R)]
            d.loc[i,['executed_quantity_exact','remaining_quantity_exact']]=[str(X),str(R)]
            cost=float(d.loc[i,'executed_shortfall_bps'])
            d.loc[i,'research_principal']=float(X)*100*(1+cost/10000)
            d.loc[i,'executed_shortfall_bps']=cost*float(X)/150
            d.loc[i,'marked_shortfall_bps']=cost*float(X)/150+10000*float(R)*.02/(150*100)
            for name,value in [('unfilled_quantity_seconds',(Q+R)*Decimal(T)/2),
                    ('unfilled_squared_quantity_seconds',(Q*Q+R*R)*Decimal(T)/2),
                    ('held_quantity_seconds',true_X*Decimal(T)/2)]:
                d.loc[i,name]=float(value);d.loc[i,name+'_exact']=str(value)
        return d,i

    def test_declared_legacy384_subtraction_accepts_its_actual_representation(self):
        from orderbook.long_deadline_inference import analyze_long_deadline_purchasing as old_analysis,LongDeadlineInferenceConfig as OldConfig
        d,i=self.represented_fixture()
        Q=Fraction(Decimal(d.loc[i,'target_quantity_exact']));X=Fraction(Decimal(d.loc[i,'executed_quantity_exact']));R=Fraction(Decimal(d.loc[i,'remaining_quantity_exact']))
        self.assertNotEqual(X+R,Q)
        with self.assertRaisesRegex(DataError,'quantity identity'):old_analysis(d,config=OldConfig(enable_bootstrap=False))
        t=analyze(d);self.assertFalse(t['all_started_cases'].loc[i,'completed'])
        self.assertEqual(t['all_started_cases'].loc[i,'executed_quantity_exact'],d.loc[i,'executed_quantity_exact'])
        self.assertEqual(t['all_started_cases'].loc[i,'remaining_quantity_exact'],d.loc[i,'remaining_quantity_exact'])

    def test_wrong_legacy_executed_value_by_one_ulp_is_rejected(self):
        d,i=self.represented_fixture()
        with localcontext() as legacy:
            legacy.prec=384;legacy.rounding=ROUND_HALF_EVEN
            bad=Decimal(d.loc[i,'executed_quantity_exact']).next_plus()
        d.loc[i,'executed_quantity_exact']=str(bad)
        with self.assertRaisesRegex(DataError,'arithmetic contract'):analyze(d)

    def test_long_deadline_requires_fraction_conservation_even_for_1e382_deficit(self):
        d,i=self.represented_fixture(60);analyze(d)
        with localcontext() as exact:
            exact.prec=2048;bad=Decimal(d.loc[i,'executed_quantity_exact'])-Decimal('1e-382')
        d.loc[i,'executed_quantity_exact']=str(bad)
        with self.assertRaisesRegex(DataError,'arithmetic contract'):analyze(d)

    def test_declared_arithmetic_policy_cannot_be_swapped_between_deadlines(self):
        for T,label in [(10,'finite_child384_division_guard1024'),(60,'legacy384_decimal')]:
            d=fixture(deadlines=(T,),days=1);d['arithmetic_policy']=label
            with self.subTest(T=T),self.assertRaisesRegex(DataError,'arithmetic policy'):analyze(d)


if __name__=='__main__':unittest.main()
