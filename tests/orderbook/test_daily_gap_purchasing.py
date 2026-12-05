"""Deterministic synthetic software fixtures, never empirical price evidence."""
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.daily_gap_purchasing import (build_gap_program_cohort,simulate_gap_program,
    run_gap_program_batch,LEARNED,POLICIES,NS)
from orderbook.portfolio_acquisition import AcquisitionConfig,simulate_acquisition_program
from orderbook.python_data import DataError


def fixture(n=11,*,sid='1',start='2026-10-09T14:00:00Z',ns=2**53+1,best_size='10000'):
    stamp=pd.Timestamp(start);rows=[]
    asks=[[str(Decimal('100.01')+Decimal('.01')*i),best_size if i==0 else '1000'] for i in range(10)]
    bids=[[str(Decimal('99.99')-Decimal('.01')*i),'1000'] for i in range(10)]
    for i in range(n):
        rows.append(dict(source='ibkr_tws',symbol='SPY',venue='BATS',contract_id='756733',run_id='9',
            session_id=sid,epoch='1',generation='0',episode_id=sid+':episode1',
            grid_id=sid+':'+str(ns+i*NS),decision_ns=str(ns+i*NS),decision_us=str(stamp.value//1000+i*1_000_000),
            day=stamp.tz_convert('America/New_York').strftime('%Y-%m-%d'),
            valid=True,static_usable=True,snapshot_rth_eligible=True,quality='two_sided_unverified',
            clock_qualified=True,raw_watermarks_match=True,timing_eligible=True,midpoint=100.,
            ask_ladder_json=json.dumps(asks),bid_ladder_json=json.dumps(bids),
            strict_continuity_from_previous=i>0,source_continuous_from_previous_row=i>0,
            source_previous_grid_id=sid+':'+str(ns+(i-1)*NS) if i else ''))
    return rows


def invalid(rows,index):
    rows[index].update(valid=False,static_usable=False,snapshot_rth_eligible=False,
        quality='unordered_rows',ask_ladder_json='',bid_ladder_json='',strict_continuity_from_previous=False,
        source_continuous_from_previous_row=False)
    for i in range(index,len(rows)):rows[i]['generation']='1'
    if index+1<len(rows):
        rows[index+1]['strict_continuity_from_previous']=False
        rows[index+1]['source_continuous_from_previous_row']=False


def provider(row,*,track,quantity):
    now=int(row['decision_us']);u=np.linspace(0,1,21)
    return dict(available=True,model_available=True,feature_available=True,
        feature_start_us=str(now-10_000_000),availability_label_us=str(now-20_000_000),
        virtual_fit_finished_us=str(now-15_000_000),release_decision_us=str(now-14_000_000),release_id='fixture-release',u=u,
        arms={arm:{'powerE':np.zeros((10,21)),'flexE':np.zeros((10,21))}
              for arm in ('no_slopes','slopes','slope_changes')})


class DailyGapPurchasingTests(unittest.TestCase):
    def cfg(self,q=250.):return AcquisitionConfig(quantity=q)

    def test_no_gap_fastest_and_paced_reproduce_original_proxy(self):
        rows=fixture()
        for q in (100.,200.,250.):
            for policy in ('fastest_feasible','twap'):
                new=simulate_gap_program(rows,policy,self.cfg(q))
                old,_,_=simulate_acquisition_program(rows,policy,self.cfg(q),{})
                for field in ('executed_quantity','remaining_quantity','research_cash_spent','executed_shortfall_bps','timing_bps','spread_bps','walking_bps','fees_bps'):
                    self.assertAlmostEqual(new['outcome'][field],old[field],places=10)
                self.assertTrue(new['outcome']['completed'])
                self.assertTrue(new['outcome']['qualified_terminal_quote_available'])
                self.assertEqual(new['outcome']['cancellation_count'],0)

    def test_invalid_sample_cancels_pending_then_new_strict_edge_can_fill(self):
        rows=fixture();invalid(rows,1)
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertFalse(r['outcome']['completed'])
        self.assertEqual(r['outcome']['executed_quantity'],200.)
        self.assertTrue(all(f['fill_grid_id'] not in {rows[1]['grid_id'],rows[2]['grid_id']} for f in r['fills']))
        self.assertEqual(r['fills'][0]['decision_grid_id'],rows[2]['grid_id'])
        self.assertEqual(r['fills'][0]['fill_grid_id'],rows[3]['grid_id'])
        self.assertEqual(r['cancellations'][0]['reason'],'invalid_observed_snapshot')
        self.assertEqual(Decimal(r['outcome']['unfilled_quantity_seconds_exact']),Decimal(1800))
        self.assertEqual(r['outcome']['target_wait_area_seconds'],7.2)

    def test_generation_between_valid_samples_cancels_without_fill(self):
        rows=fixture()
        for row in rows[1:]:row['generation']='1'
        rows[1]['strict_continuity_from_previous']=False
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertEqual(r['cancellations'][0]['reason'],'native_quality_generation_changed')
        self.assertEqual(r['outcome']['executed_quantity'],225.)
        self.assertNotIn(rows[1]['grid_id'],[f['fill_grid_id'] for f in r['fills']])

    def test_capture_run_epoch_and_structural_failures_halt_new_orders(self):
        for field,value in [('session_id','2'),('run_id','10'),('epoch','2'),('quality','missing_row_position')]:
            rows=fixture();rows[2][field]=value
            if field=='session_id':rows[2]['decision_ns']='1'
            r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
            self.assertTrue(r['outcome']['halted']);self.assertEqual(r['outcome']['executed_quantity'],25.)
            self.assertEqual(len(r['decisions']),2);self.assertEqual(len(r['fills']),1)
            self.assertFalse(r['outcome']['terminal_mark_available'])

    def test_source_episode_change_cannot_be_hidden_by_true_derived_flags(self):
        rows=fixture()
        for row in rows[1:]:row['episode_id']='1:new-episode'
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertEqual(r['cancellations'][0]['reason'],'original_strict_episode_changed')
        self.assertEqual(r['outcome']['executed_quantity'],225.)

    def test_source_strict_edge_survives_global_other_capture_interleaving_flag(self):
        rows=fixture()
        for row in rows[1:]:row['strict_continuity_from_previous']=False
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertTrue(r['outcome']['completed'])
        self.assertEqual(len(r['fills']),10)
        for fill in r['fills']:
            self.assertEqual(int(fill['fill_ns'])-int(fill['decision_ns']),NS)

    def test_missing_latency_observation_never_fills_at_later_row(self):
        rows=fixture();rows.pop(1)
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertEqual(r['cancellations'][0]['reason'],'required_latency_observation_missing')
        self.assertNotEqual(r['fills'][0]['fill_grid_id'],rows[1]['grid_id'])
        self.assertEqual(r['outcome']['executed_quantity'],200.)

    def test_native_deadline_does_not_pause_or_fill_inside_gap(self):
        rows=fixture(n=2);rows[1]['decision_ns']=str(int(rows[0]['decision_ns'])+20*NS)
        rows[1]['decision_us']=str(int(rows[0]['decision_us'])+20_000_000)
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertEqual(r['outcome']['executed_quantity'],0.)
        self.assertEqual(r['outcome']['remaining_quantity'],250.)
        self.assertEqual(r['outcome']['unfilled_quantity_seconds_exact'],'2500.0')
        self.assertTrue(math.isnan(r['outcome']['marked_shortfall_bps']))
        self.assertEqual(len(r['fills']),0)

    def test_partial_tail_is_retained_with_missing_mark_and_unfinished_residual(self):
        rows=fixture(n=4)
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertEqual(r['outcome']['executed_quantity'],75.)
        self.assertEqual(r['outcome']['remaining_quantity'],175.)
        self.assertFalse(r['outcome']['qualified_terminal_quote_available'])
        self.assertTrue(math.isnan(r['outcome']['marked_shortfall_bps']))
        self.assertEqual(r['cancellations'][-1]['reason'],'required_latency_observation_missing_at_observed_tail')
        self.assertEqual(Decimal(r['outcome']['unfilled_quantity_seconds_exact'])+Decimal(r['outcome']['held_quantity_seconds_exact']),Decimal(2500))

    def test_persistent_depleted_price_and_cash_survive_quality_gap(self):
        rows=fixture(best_size='30');invalid(rows,2)
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg(100.))
        self.assertEqual(json.loads(r['fills'][0]['levels_used_json'])[0][1],'25.0')
        self.assertEqual(Decimal(json.loads(r['fills'][1]['levels_used_json'])[0][1]),Decimal(5))
        self.assertGreater(r['fills'][1]['walking_notional'],0)
        self.assertLessEqual(r['outcome']['research_cash_spent'],r['outcome']['research_cash_budget'])
        self.assertAlmostEqual(r['outcome']['research_cash_budget']-r['outcome']['research_cash_spent'],r['outcome']['final_cash'])

    def test_missing_exact_deadline_quote_is_not_carried_forward_even_if_completed(self):
        rows=fixture();invalid(rows,10)
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg(100.))
        self.assertTrue(r['outcome']['completed']);self.assertFalse(r['outcome']['terminal_mark_available'])
        self.assertTrue(math.isnan(r['outcome']['marked_shortfall_bps']))
        self.assertTrue(math.isfinite(r['outcome']['executed_shortfall_bps']))

    def test_observed_deadline_residual_mark_uses_original_opportunity_formula(self):
        rows=fixture();invalid(rows,1);rows[-1]['midpoint']=100.1
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        o=r['outcome'];self.assertEqual(o['remaining_quantity'],50.)
        self.assertTrue(o['terminal_mark_available'])
        self.assertAlmostEqual(o['unfinished_mark_bps'],50*.1/(250*100)*10000)
        self.assertAlmostEqual(o['marked_shortfall_bps'],o['executed_shortfall_bps']+o['unfinished_mark_bps'])

    def test_qualified_native_deadline_is_unchanged_by_wall_microsecond_quantization(self):
        rows=fixture()
        for i,row in enumerate(rows):row['decision_us']=str(int(row['decision_us'])+(3 if i==10 else 0))
        r=simulate_gap_program(rows,'fastest_feasible',self.cfg())
        self.assertTrue(r['outcome']['completed'])
        self.assertEqual(int(r['outcome']['terminal_mark_us'])-int(r['outcome']['nominal_wall_deadline_us']),3)
        self.assertEqual(r['fills'][-1]['fill_ns'],r['outcome']['deadline_ns'])
        for row in rows:row['clock_qualified']=False
        with self.assertRaises(DataError):simulate_gap_program(rows,'fastest_feasible',self.cfg())

    def test_all_six_unavailable_arms_use_identical_common_paced_fallback(self):
        rows=fixture();invalid(rows,1)
        def missing(row,**kwargs):return dict(available=False,model_available=False,feature_available=False,reason='no_released_model',evaluation_role='pre_model_warmup')
        baseline=simulate_gap_program(rows,'twap',self.cfg())
        for policy in LEARNED:
            r=simulate_gap_program(rows,policy,self.cfg(),forecast_provider=missing)
            self.assertEqual([x['filled_quantity_exact'] for x in r['fills']],[x['filled_quantity_exact'] for x in baseline['fills']])
            self.assertEqual(r['outcome']['research_cash_spent'],baseline['outcome']['research_cash_spent'])
            self.assertEqual(r['outcome']['model_active_decisions'],0)
            self.assertEqual(r['outcome']['fallback_decisions'],r['outcome']['total_decisions'])
            self.assertEqual(r['outcome']['program_model_status'],'pre_model_warmup')

    def test_common_available_provider_acts_with_zero_price_forecast_and_no_future_rows(self):
        rows=fixture();seen=[]
        def current(row,**kwargs):
            self.assertIsInstance(row,dict);self.assertNotIn('future_rows',row)
            seen.append(row['grid_id']);row['extra_mutation']='copy_only'
            return provider(row,**kwargs)
        r=simulate_gap_program(rows,'flex_slopes',self.cfg(100.),track='discrete_snapshot',forecast_provider=current)
        self.assertTrue(r['outcome']['completed']);self.assertGreater(r['outcome']['model_active_decisions'],0)
        self.assertEqual(r['outcome']['model_active_decisions'],r['outcome']['model_eligible_decisions'])
        self.assertTrue(all(d['expected_price_change_bps']==0 for d in r['decisions']))
        self.assertFalse(any('extra_mutation' in row for row in rows))
        self.assertTrue(set(seen).issubset({row['grid_id'] for row in rows}))

    def test_bad_model_availability_partial_arms_and_nonphysical_surfaces_fail(self):
        rows=fixture()
        for kind in ('late_labels','late_finish','future_release','partial_arms','nonphysical'):
            def bad(row,**kwargs):
                v=provider(row,**kwargs)
                if kind=='late_labels':v['availability_label_us']=v['feature_start_us']
                if kind=='late_finish':v['virtual_fit_finished_us']=v['feature_start_us']
                if kind=='future_release':v['release_decision_us']=str(int(row['decision_us'])+1)
                if kind=='partial_arms':del v['arms']['slope_changes']
                if kind=='nonphysical':v['arms']['slopes']['flexE']=-np.ones((10,21))
                return v
            with self.subTest(kind=kind),self.assertRaises(DataError):
                simulate_gap_program(rows,'power_no_slopes',self.cfg(100.),forecast_provider=bad)

    def test_candidate_selection_retains_invalid_futures_partial_capture_tails_and_all_candidates(self):
        rows=fixture(n=25);invalid(rows,1)
        r=build_gap_program_cohort({'2026-10-09':pd.DataFrame(rows)},max_programs_per_day=2)
        self.assertEqual(len(r['all_programs']),3)
        self.assertEqual(r['candidates'].start_row_index.tolist(),[0,11,22])
        self.assertEqual(r['candidates'].selected.tolist(),[True,False,True])
        self.assertEqual(r['all_programs'][0]['rows'][1]['valid'],False)
        self.assertTrue(r['all_programs'][-1]['metadata']['partial_observed_tail'])
        self.assertEqual(r['parameters']['shared_current_capacity_quantity'],250.)

    def test_cap_is_evenly_spaced_across_all_chronological_candidates(self):
        rows=fixture(n=11*205)
        r=build_gap_program_cohort({'2026-10-09':pd.DataFrame(rows)})
        selected=r['candidates'].loc[r['candidates'].selected,'candidate_index'].tolist()
        self.assertEqual(selected,[math.floor((j+.5)*205/200) for j in range(200)])
        self.assertEqual(len(r['programs']),200);self.assertEqual(len(r['all_programs']),205)
        self.assertGreater(selected[-1],200)

    def test_interleaved_capture_obligations_are_audited_not_arbitrarily_executed(self):
        a=fixture(n=4);b=fixture(n=4,sid='2',start='2026-10-09T14:00:03Z',ns=1)
        d=pd.DataFrame(a+b).sort_values('decision_us',kind='stable')
        r=build_gap_program_cohort({'2026-10-09':d})
        self.assertEqual(len(r['all_programs']),1)
        self.assertEqual(r['candidates'].eligible_nonoverlap.tolist(),[True,False])
        self.assertEqual(r['candidates'].iloc[1].selection_reason,'interleaved_capture_obligation_overlap')
        self.assertEqual(len(r['all_programs'][0]['rows']),4)

    def test_baseline_persistence_and_batch_preserve_all_unfinished_policy_rows(self):
        rows=fixture(n=2);invalid(rows,1)
        programs=[dict(metadata={'program_id':'fixture'},rows=rows)]
        r=run_gap_program_batch(programs,config=self.cfg(100.))
        self.assertEqual(len(r['outcomes']),9);self.assertFalse(r['outcomes'].completed.any())
        self.assertTrue(r['outcomes'].remaining_quantity.eq(100).all())
        self.assertTrue(r['outcomes'].marked_shortfall_bps.isna().all())
        with self.assertRaises(DataError):run_gap_program_batch(programs*1112,config=self.cfg())

    def test_exact_cash_fee_budget_and_target_constraints(self):
        r=simulate_gap_program(fixture(),'fastest_feasible',self.cfg(100.),fee_per_child=.01,risk_bps=.1)
        o=r['outcome'];self.assertTrue(o['completed']);self.assertEqual(o['remaining_quantity_exact'],'0.0')
        self.assertAlmostEqual(o['research_fees'],.04)
        self.assertAlmostEqual(o['executed_shortfall_bps'],sum(o[x+'_bps'] for x in ('timing','spread','walking','adverse','fees')))
        self.assertEqual(sum(Decimal(x['filled_quantity_exact']) for x in r['fills']),Decimal(100))


if __name__=='__main__':unittest.main()
