"""Synthetic software fixtures only; never empirical research evidence."""
import copy
from fractions import Fraction
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import matched_engine as engine


def fixture(cases=3, days=('2026-01-01', '2026-01-02'), quantities=(100,),
            modes=('strict_stop',), tracks=('discrete_snapshot',)):
    rows = []
    for q in quantities:
        for mode in modes:
            for track in tracks:
                for T in engine.DEADLINES:
                    for i in range(cases):
                        day = days[min(i, len(days)-1)]
                        pid = 'program-' + str(i)
                        start_us, start_ns = 1800000000000000 + i*2000000000, 1000000000000+i*2000000000000
                        for policy in engine.POLICIES:
                            # A deliberately unbalanced number of cases/date exercises date weighting.
                            base = float(i * 2)
                            effect = 0.0
                            if policy.endswith('_slopes') and not policy.endswith('_no_slopes'):
                                effect = [-1., 2., 4.][i % 3]
                            elif policy.endswith('_slope_changes'):
                                effect = 1.
                            cost = base + effect
                            rows.append(dict(operational_mode=mode, track=track, target_quantity=q,
                                risk_bps=0., fee_per_child=0., deadline_seconds=T, day=day, program_id=pid,
                                case_id=day+'|'+pid, policy=policy, start_grid_id='grid-'+str(i),
                                start_us=str(start_us), start_ns=str(start_ns), deadline_us=str(start_us+T*10**6),
                                deadline_ns=str(start_ns+T*10**9), initial_session_id='session-'+str(i),
                                session_id='session-'+str(i), run_id='run-'+str(i), epoch=1,
                                arrival_midpoint=100., target_quantity_exact=str(q), executed_quantity_exact=str(q),
                                remaining_quantity_exact='0', executed_quantity=float(q), remaining_quantity=0.,
                                unfilled_quantity_seconds_exact='0', held_quantity_seconds_exact=str(q*T),
                                unfilled_squared_quantity_seconds_exact='0', unfilled_quantity_seconds=0.,
                                held_quantity_seconds=float(q*T), unfilled_squared_quantity_seconds=0.,
                                completed=True, arithmetic_policy='finite_child384_division_guard1024',
                                forecast_seconds=10, history_seconds=10,
                                planner_contract='absolute_clock_milestone_bounded_MPC',
                                expected_price_change_bps=0, learned_price_models=0,
                                case_model_eligible=True, model_active_decisions=1 if policy in engine.LEARNED else 0,
                                model_eligible_decisions=1, fallback_decisions=0, total_decisions=2,
                                research_principal=q*100.+cost*q*100./10000., research_fees=0.,
                                executed_shortfall_bps=cost, timing_bps=cost, spread_bps=0.,
                                walking_bps=0., adverse_bps=0., fees_bps=0., halted=False, halt_reason=''))
    return pd.DataFrame(rows)


def validated(frame=None, cases=3, days=2, quantities=(100,), modes=('strict_stop',), tracks=('discrete_snapshot',)):
    if frame is None:
        frame = fixture(cases=cases, quantities=quantities, modes=modes, tracks=tracks)
    return engine._validate(frame, starts=cases, dates=days, quantities=quantities, modes=modes, tracks=tracks)[0]


def incomplete(d, mask, remaining='5'):
    d = d.copy()
    R = Fraction(remaining)
    for index in d.index[mask]:
        q, T = Fraction(d.at[index, 'target_quantity_exact']), int(d.at[index, 'deadline_seconds'])
        d.at[index, 'remaining_quantity_exact'] = remaining
        d.at[index, 'executed_quantity_exact'] = str(q-R)
        d.at[index, 'remaining_quantity'] = float(R)
        d.at[index, 'executed_quantity'] = float(q-R)
        d.at[index, 'completed'] = False
        d.at[index, 'unfilled_quantity_seconds_exact'] = str(R*T)
        d.at[index, 'held_quantity_seconds_exact'] = str((q-R)*T)
        d.at[index, 'unfilled_squared_quantity_seconds_exact'] = str(R*R*T)
        d.at[index, 'unfilled_quantity_seconds'] = float(R*T)
        d.at[index, 'held_quantity_seconds'] = float((q-R)*T)
        d.at[index, 'unfilled_squared_quantity_seconds'] = float(R*R*T)
    return d


class SourceValidation(unittest.TestCase):
    def test_exact_valid_fixture(self):
        d = validated()
        self.assertEqual(len(d), 3*9*4)
        self.assertTrue(d.exact_completed.all())

    def test_missing_member_fails(self):
        with self.assertRaisesRegex(ValueError, 'scenario lost|every started|scenario group'):
            validated(fixture().iloc[1:].copy())

    def test_duplicate_fails(self):
        d=fixture()
        with self.assertRaisesRegex(ValueError, 'Duplicated'):
            validated(pd.concat([d,d.iloc[[0]]],ignore_index=True))

    def test_missing_deadline_fails(self):
        d=fixture()
        with self.assertRaisesRegex(ValueError, 'four deadlines'):
            validated(d[d.deadline_seconds.ne(1800)])

    def test_original_clock_change_fails(self):
        d=fixture();d.loc[0,'start_ns']=str(int(d.loc[0,'start_ns'])+1)
        with self.assertRaises(ValueError):validated(d)

    def test_same_increment_wrong_shared_clock_fails(self):
        d=fixture()
        for k in ['start_ns','deadline_ns']:d.loc[0,k]=str(int(d.loc[0,k])+10**9)
        with self.assertRaisesRegex(ValueError,'Shared source/start identity'):validated(d)

    def test_changed_arrival_fails(self):
        d=fixture();d.loc[0,'arrival_midpoint']=100.01
        with self.assertRaisesRegex(ValueError,'arrival_midpoint'):validated(d)

    def test_changed_day_case_fails(self):
        d=fixture();d.loc[0,'day']='2026-01-03'
        with self.assertRaisesRegex(ValueError,'Case identity'):validated(d)

    def test_changed_source_capture_fails(self):
        d=fixture();d.loc[0,'initial_session_id']='other'
        with self.assertRaisesRegex(ValueError,'initial_session_id'):validated(d)

    def test_changed_exact_quantity_fails(self):
        d=fixture();d['target_quantity_exact']='99';d['executed_quantity_exact']='99'
        d['held_quantity_seconds_exact']=(99*d.deadline_seconds).map(str)
        with self.assertRaisesRegex(ValueError,'Scenario quantity'):validated(d)

    def test_null_exact_never_completes(self):
        d=fixture();d.loc[0,'remaining_quantity_exact']=pd.NA
        with self.assertRaises(ValueError):validated(d)

    def test_positive_tiny_exact_residual_is_incomplete(self):
        d=fixture();mask=d.index==0;d=incomplete(d,mask,'1e-400');v=validated(d)
        self.assertEqual(v.loc[0,'remaining_quantity'],0.)
        self.assertFalse(v.loc[0,'exact_completed'])

    def test_float_zero_cannot_overrule_exact_residual(self):
        d=incomplete(fixture(),fixture().index==0,'1e-400');d.loc[0,'completed']=True
        with self.assertRaises(ValueError):validated(d)

    def test_boolean_flags_required(self):
        d=fixture();d['completed']='True'
        with self.assertRaises(ValueError):validated(d)

    def test_public_API_refuses_partial_grid(self):
        with self.assertRaisesRegex(ValueError,'every frozen quantity'):engine.analyze(fixture())

    def test_full_frozen_grid_validates(self):
        days=tuple('2026-01-'+str(i).zfill(2) for i in range(1,9))
        d=fixture(cases=53,days=days,quantities=engine.QUANTITIES,modes=engine.MODES,tracks=engine.TRACKS)
        checked,proof=engine._validate(d)
        self.assertEqual(len(checked),38160)
        self.assertEqual(proof['rows'],38160)
        self.assertEqual(checked.case_id.nunique(),53)


class CohortMatching(unittest.TestCase):
    def test_all_member_all_deadline_selection(self):
        d=fixture();d=incomplete(d,d.policy.eq('flex_slopes')&d.deadline_seconds.eq(1800)&d.program_id.eq('program-0'))
        v=validated(d)
        all4,_=engine._choose(v,engine._members('joint'),300,True)
        current,_=engine._choose(v,engine._members('joint'),300,False)
        self.assertEqual(len(all4),2);self.assertEqual(len(current),3)
        self.assertNotIn('2026-01-01|program-0',all4)

    def test_family_membership_excludes_other_family(self):
        d=fixture();d=incomplete(d,d.policy.eq('flex_slopes'))
        v=validated(d)
        self.assertEqual(len(engine._choose(v,engine._members('power'),300,True)[0]),3)
        self.assertEqual(len(engine._choose(v,engine._members('joint'),300,True)[0]),0)

    def test_twap_current_not_silent_cohort_requirements(self):
        d=fixture();d=incomplete(d,d.policy.isin(['twap','current_book_persistence']))
        v=validated(d)
        self.assertEqual(len(engine._choose(v,engine._members('joint'),300,True)[0]),3)

    def test_no_terminal_mark_requirement(self):
        d=fixture();d['qualified_terminal_quote_available']=False;d['terminal_midpoint']=np.nan
        self.assertEqual(len(engine._choose(validated(d),engine._members('joint'),300,True)[0]),3)

    def test_missing_cell_does_not_satisfy_intersection(self):
        v=validated();v=v.iloc[1:]
        with self.assertRaisesRegex(ValueError,'Every required cohort member'):engine._choose(v,engine._members('joint'),300,True)

    def test_no_model_active_or_fallback_filter(self):
        d=fixture();d['model_active_decisions']=0;d['fallback_decisions']=2
        v=validated(d);ids,_=engine._choose(v,engine._members('joint'),300,True)
        self.assertEqual(len(ids),3)

    def test_ordered_cohort_fingerprint_ignores_cost_and_order(self):
        d=fixture();v=validated(d);a=engine._fingerprint(v)
        v=v.sample(frac=1,random_state=5);v['executed_shortfall_bps']=1000
        self.assertEqual(a,engine._fingerprint(v))


class Aggregation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Small non-primary quantity disables bootstrap; algorithm is identical.
        cls.tables=engine._analyze_validated(validated())

    def test_date_balanced_paired_difference(self):
        d=self.tables['contrast_summary'];r=d[d.cohort_kind.eq('joint_all4')&d.model.eq('power_slopes')&d.reference_policy.eq('power_no_slopes')].iloc[0]
        # One case on date1=-1; two cases on date2=(2+4)/2=3 => equal-date1.
        self.assertEqual(r.equal_date_delta_bps,1.)
        self.assertNotEqual(r.equal_date_delta_bps,(-1+2+4)/3)

    def test_every_24_holm_slot_retained(self):
        d=self.tables['contrast_summary']
        self.assertTrue(d.groupby(['cohort_kind',*engine.BASE]).size().eq(24).all())
        self.assertTrue(d.holm_family_size.eq(24).all())

    def test_components_reconcile_same_cases(self):
        d=self.tables['contrast_summary']
        self.assertTrue(np.allclose(d.equal_date_delta_bps,d[['equal_date_delta_'+c for c in engine.COMPONENTS]].sum(axis=1)))

    def test_identical_all4_fingerprints(self):
        d=self.tables['cohort_summary'];d=d[d.cohort_kind.str.endswith('all4')]
        self.assertTrue(d.groupby(['cohort_kind','cohort_family',*engine.BASE]).cohort_sha256.nunique().eq(1).all())

    def test_common_model_policy_counts(self):
        p=self.tables['policy_summary']
        self.assertTrue(p.groupby(engine.COHORT).matched_cases.nunique().eq(1).all())
        self.assertTrue(p.groupby(engine.COHORT).source_dates.nunique().eq(1).all())

    def test_all_started_failures_stay_in_diagnostics(self):
        d=fixture();d=incomplete(d,d.policy.eq('power_slopes')&d.program_id.eq('program-0'))
        t=engine._analyze_validated(validated(d));diag=t['all_started_policy_summary']
        row=diag[diag.policy.eq('power_slopes')].iloc[0]
        self.assertEqual(row.started_cases,3);self.assertEqual(row.completed_cases,2)
        self.assertEqual(row.source_dates,2)

    def test_zero_cohort_keeps_slots_and_nan(self):
        d=fixture();d=incomplete(d,d.policy.eq('power_slopes'))
        t=engine._analyze_validated(validated(d));s=t['contrast_summary'];s=s[s.cohort_kind.eq('joint_all4')]
        self.assertEqual(len(s),24);self.assertTrue(s.matched_cases.eq(0).all())
        self.assertTrue(s.equal_date_delta_bps.isna().all());self.assertTrue(s.conditional_p_value.isna().all())
        self.assertTrue(s.holm_adjusted_p.isna().all());self.assertTrue(s.ci_low.isna().all())

    def test_matched_nonfinite_cost_fails(self):
        d=validated();d.loc[0,'executed_shortfall_bps']=np.nan
        with self.assertRaisesRegex(ValueError,'finite'):engine._analyze_validated(d)

    def test_matched_component_mismatch_fails(self):
        d=validated();d.loc[0,'walking_bps']=1.
        with self.assertRaisesRegex(ValueError,'components'):engine._analyze_validated(d)

    def test_bootstrap_gate_and_primary_only(self):
        d=self.tables['contrast_summary']
        self.assertTrue(d.ci_status.eq('not_requested').all())
        self.assertTrue(d.bootstrap_replicates.eq(0).all())

    def test_tail_fractional_ties_and_sparse_status(self):
        a=engine._tail(np.array([1.,2.,2.]),np.array(['d1','d2','d2']),.95)
        self.assertEqual(a['cvar'],2.);self.assertEqual(a['tail_observed_cases'],2)
        self.assertEqual(a['tail_observed_dates'],1)

    def test_alignment_mismatch_fails(self):
        d=validated();g=d[d.policy.eq('power_slopes')&d.deadline_seconds.eq(300)].sort_values('case_id').reset_index(drop=True)
        with self.assertRaisesRegex(ValueError,'common case or day order'):engine._support(g,g.iloc[::-1])

    def test_original_bootstrap_mean_and_tail_gates(self):
        cfg=engine.MinuteInferenceConfig()
        a=np.arange(1.,6.);b=np.zeros(5);days=np.array(['d1','d2','d3','d4','d5']);eligible=np.ones(5,dtype=bool)
        result=engine.paired_date_bootstrap(a,b,days,eligible,config=cfg)
        self.assertEqual(result['bootstrap_replicates'],5000)
        self.assertTrue(np.isfinite(result['ci_low']) and np.isfinite(result['ci_high']))
        sparse=engine.paired_date_bootstrap(a,b,days,eligible,config=cfg,alpha=.95,
            tail_support=[engine._tail(a,days,.95),engine._tail(b,days,.95)])
        self.assertEqual(sparse['ci_status'],'unavailable_sparse_observed_tail_support')
        self.assertTrue(np.isnan(sparse['ci_low']))

    def test_original_both_arm_eligible_gate(self):
        a=np.arange(1.,6.);b=np.zeros(5);days=np.array(['d1','d2','d3','d4','d5'])
        result=engine.paired_date_bootstrap(a,b,days,np.array([True,True,True,True,False]),config=engine.MinuteInferenceConfig())
        self.assertEqual(result['ci_status'],'unavailable_insufficient_dates_or_model_eligible_dates')
        self.assertTrue(np.isnan(result['ci_low']))


if __name__=='__main__':
    unittest.main()
