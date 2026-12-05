"""Minute-mode software fixtures only; never empirical market evidence."""
from copy import deepcopy
from decimal import Decimal,localcontext
from fractions import Fraction
from pathlib import Path
import json,math,sys,unittest
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.minute_deadline_purchasing import (MinuteDeadlineConfig,minute_milestone,
 simulate_minute_program,run_minute_program_batch,minute_source_opportunities,NS,POLICIES)
from orderbook.long_deadline_purchasing import LongDeadlineConfig,simulate_long_deadline_program,_guard_long_precision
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


def shifted(n,sid,offset,*,wall_extra_us=0,run='9',epoch='1'):
    rows=fixture(n,sid=sid)
    for row in rows:
        now=int(row['decision_ns'])+offset*NS;row['decision_ns']=str(now)
        row['decision_us']=str(int(row['decision_us'])+offset*1000000+wall_extra_us)
        row['grid_id']=sid+':'+str(now);row['run_id']=run;row['epoch']=epoch
    for i,row in enumerate(rows):row['source_previous_grid_id']=rows[i-1]['grid_id'] if i else ''
    return rows


def route_for(*captures):
    result=[]
    for rows in captures:
        first=rows[0];us=[int(r['decision_us']) for r in rows];ns=[int(r['decision_ns']) for r in rows]
        result.append(dict(**{k:first[k] for k in ('session_id','source','symbol','venue','contract_id','run_id','epoch','day')},
            first_native_ns=str(min(ns)),last_native_ns=str(max(ns)),first_observed_us=str(min(us)),last_observed_us=str(max(us)),
            recorded_first_native_ns=str(min(ns)-100),recorded_last_native_ns=str(max(ns)+100),
            lock_start_us=str(min(us)-100),lock_end_us=str(max(us)+100),recorded_start_us=str(min(us)-100),recorded_end_us=str(max(us)+100),
            original_rows=len(rows),route_kept=True,clock_qualified=True,raw_watermarks_match=True,timing_eligible=True,whole_clock_raw_qualified=True))
    return result


def history_provider(captures):
    first={str(rows[0]['session_id']):int(rows[0]['decision_us']) for rows in captures}
    def current(row,**kwargs):
        if int(row['decision_us'])-first[str(row['session_id'])]<10000000:
            return dict(available=False,model_available=True,feature_available=False,reason='required_current_capture_history_unavailable',evaluation_role='model_available_feature_fallback')
        return provider(row,**kwargs)
    return current


class MinuteDeadlinePurchasingTests(unittest.TestCase):
 def cfg(self,T=300,q=200,mode='strict_stop'):return MinuteDeadlineConfig(quantity=q,deadline_seconds=T,operational_mode=mode)
 def run_(self,rows,*,T=300,q=200,mode='segment_resume_same_run_epoch',policy='twap',route=None,current=None):
  return simulate_minute_program(rows,policy,self.cfg(T,q,mode),capture_route=route,forecast_provider=current)
 def exact(self,outcome):
  Q=Fraction(outcome['target_quantity_exact']);X=Fraction(outcome['executed_quantity_exact']);R=Fraction(outcome['remaining_quantity_exact'])
  self.assertEqual(Q,X+R);self.assertEqual(Fraction(outcome['unfilled_quantity_seconds_exact'])+Fraction(outcome['held_quantity_seconds_exact']),Q*outcome['deadline_seconds'])
  self.assertEqual(outcome['completed'],R==0)
 def test_config_minute_default_and_old_execution_guards(self):
  self.assertEqual(self.cfg(600).validate().deadline_seconds,600)
  for T in (300,600,900,1800):
   c=self.cfg(T).acquisition_config();self.assertEqual((c.history_seconds,c.forecast_seconds,c.deadline_seconds),(10,10,10))
  for T in (299,1801,True):
   with self.assertRaises(DataError):self.cfg(T).validate()
  with self.assertRaises(DataError):self.cfg(mode='unsafe_bridge').validate()
 def test_oldT120_strict_financial_and_action_parity_and_singlecapture_modes_equal(self):
  for q in (100,200,250):
   for policy in POLICIES:
    rows=fixture(121);invalid(rows,30)
    a=simulate_long_deadline_program(rows,policy,LongDeadlineConfig(quantity=q,deadline_seconds=120),forecast_provider=provider,risk_bps=.1,fee_per_child=.01)
    b=simulate_minute_program(rows,policy,self.cfg(120,q),forecast_provider=provider,risk_bps=.1,fee_per_child=.01)
    c=simulate_minute_program(rows,policy,self.cfg(120,q,'segment_resume_same_run_epoch'),forecast_provider=provider,risk_bps=.1,fee_per_child=.01)
    for key in ('executed_quantity_exact','remaining_quantity_exact','research_cash_spent','research_principal','research_fees','executed_shortfall_bps','marked_shortfall_bps','target_wait_area_seconds','held_quantity_seconds_exact','unfilled_squared_quantity_seconds_exact'):
     self.assertEqual(a['outcome'][key],b['outcome'][key],(policy,key));self.assertEqual(b['outcome'][key],c['outcome'][key],(policy,key))
    for left,right in zip(a['decisions'],b['decisions']):
     for key in ('requested_quantity_exact','reason','remaining_slots','current_cap_exact','model_active','fallback_used'):self.assertEqual(left[key],right[key])
 def test_all_minute_milestones_use_only_originaltenhorizons_and_globalQ(self):
  for T in (300,600,900,1800):
   m=minute_milestone(200,200,0,T);self.assertEqual(m['planning_horizon_seconds'],10);self.assertGreater(Decimal(m['planned_tranche_quantity_exact']),0)
   final=minute_milestone(Decimal('39.7'),200,(T-5)*NS,T);self.assertEqual(Decimal(final['planned_tranche_quantity_exact']),Decimal('39.7'));self.assertEqual(final['planning_horizon_seconds'],5)
 def test_boundary_cancels_pending_and_newpoint_decides_before_firstnewfill(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11);route=route_for(a,b)
  r=self.run_(a+b,T=120,route=route);o=r['outcome'];self.exact(o)
  self.assertEqual(o['qualified_capture_resumptions'],1);self.assertGreater(o['pending_boundary_cancellations'],0)
  self.assertFalse(any(f['decision_grid_id'].startswith('A:') and f['fill_grid_id'].startswith('B:') for f in r['fills']))
  fills=[f for f in r['fills'] if f['fill_grid_id'].startswith('B:')];self.assertEqual(fills[0]['decision_grid_id'],b[0]['grid_id']);self.assertEqual(fills[0]['fill_grid_id'],b[1]['grid_id'])
  self.assertEqual(o['terminal_mark_session_id'],'B')
 def test_strictstop_does_not_use_newcapture_even_with_same_clock(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11);o=self.run_(a+b,T=120,mode='strict_stop',route=route_for(a,b))['outcome']
  self.assertTrue(o['halted']);self.assertEqual(o['qualified_capture_resumptions'],0);self.assertEqual(o['last_capture_session_id'],'A');self.assertFalse(o['terminal_mark_available']);self.exact(o)
 def test_stop_quarantines_remaining_oldcapture_rows_then_freshcapture_resumes(self):
  a=fixture(11,sid='A');a[3]['quality']='stop';b=shifted(110,'B',11)
  r=self.run_(a+b,T=120,route=route_for(a,b));o=r['outcome'];self.exact(o)
  self.assertEqual(o['captures_quarantined'],1);self.assertEqual(o['qualified_capture_resumptions'],1)
  self.assertFalse(any(f['fill_grid_id'] in {row['grid_id'] for row in a[3:]} for f in r['fills']))
  self.assertGreaterEqual(o['suspension_observed_rows'],7)
 def test_invalid_newcapture_firstpoint_cannot_fill_until_new_strictedge(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11);invalid(b,0)
  r=self.run_(a+b,T=120,route=route_for(a,b));fills=[f for f in r['fills'] if f['fill_grid_id'].startswith('B:')]
  self.assertEqual(fills[0]['decision_grid_id'],b[1]['grid_id']);self.assertEqual(fills[0]['fill_grid_id'],b[2]['grid_id'])
 def test_pending_cannot_fill_boundary_even_if_foreign_firstedge_flag_is_true(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11);b[0]['source_continuous_from_previous_row']=True;b[0]['source_previous_grid_id']=a[-1]['grid_id']
  r=self.run_(a+b,T=120,route=route_for(a,b));self.assertFalse(any(f['fill_grid_id']==b[0]['grid_id'] for f in r['fills']))
 def test_unchanged_visible_price_keys_do_not_reset_at_newsession(self):
  a=fixture(6,sid='A');b=shifted(115,'B',6);asks=[[str(Decimal('100.01')+Decimal('.01')*i),'25'] for i in range(10)]
  for row in a+b:row['ask_ladder_json']=json.dumps(asks)
  r=self.run_(a+b,T=120,q=250,policy='fastest_feasible',route=route_for(a,b));used={}
  for fill in r['fills']:
   for p,q in json.loads(fill['levels_used_json']):used[p]=used.get(p,Fraction(0))+Fraction(q)
  self.assertTrue(all(q<=25 for q in used.values()));self.exact(r['outcome']);self.assertTrue(r['outcome']['completed'])
 def test_newcapture_does_not_create_new_cash_or_affordability(self):
  a=fixture(3,sid='A');b=shifted(118,'B',3)
  for row in b:
   row['midpoint']=1000.;row['ask_ladder_json']=json.dumps([[str(Decimal('1000')+Decimal('.01')*i),'10000'] for i in range(10)])
  o=self.run_(a+b,T=120,q=200,policy='fastest_feasible',route=route_for(a,b))['outcome'];self.exact(o)
  self.assertLessEqual(o['research_cash_spent'],o['research_cash_budget']);self.assertFalse(o['completed']);self.assertEqual(o['research_cash_budget'],20200.)
 def test_anchor_clock_guard_blocks_same_run_twohour_pause_without_rebase(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11,wall_extra_us=6394803440)
  r=self.run_(a+b,T=120,route=route_for(a,b));o=r['outcome'];self.exact(o)
  self.assertEqual(o['halt_reason'],'original_anchored_receipt_clock_divergence');self.assertEqual(o['qualified_capture_resumptions'],0)
  self.assertFalse(any(f['fill_grid_id'].startswith('B:') for f in r['fills']));self.assertFalse(o['terminal_mark_available'])
 def test_clock_guard_is_anchored_not_just_successive_local_deltas(self):
  a=fixture(11,sid='A');b=shifted(10,'B',11,wall_extra_us=600000);c=shifted(100,'C',21,wall_extra_us=1200000)
  r=self.run_(a+b+c,T=120,route=route_for(a,b,c));self.assertEqual(r['outcome']['halt_reason'],'original_anchored_receipt_clock_divergence')
  self.assertEqual(r['outcome']['qualified_capture_resumptions'],1);self.assertFalse(any(f['fill_grid_id'].startswith('C:') for f in r['fills']))
 def test_exact_one_second_anchor_bound_passes_and_one_microsecond_beyond_fails(self):
  for extra,accepted in ((1000000,True),(1000001,False)):
   a=fixture(11,sid='A');b=shifted(110,'B',11,wall_extra_us=extra)
   o=self.run_(a+b,T=120,route=route_for(a,b))['outcome']
   self.assertEqual(o['qualified_capture_resumptions']>0,accepted)
   if accepted:self.assertTrue(o['terminal_mark_available'])
 def test_foreign_run_or_epoch_halts_before_comparing_other_nativeclock(self):
  for field in ('run_id','epoch','day','venue'):
   a=fixture(11,sid='A');b=shifted(10,'B',11);route=route_for(a,b);b[0][field]='different';b[0]['decision_ns']='not-a-clock'
   o=self.run_(a+b,T=120,route=route)['outcome'];self.assertTrue(o['halted']);self.assertEqual(o['qualified_capture_resumptions'],0);self.exact(o)
 def test_overlap_proof_and_changed_native_phase_failclosed(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11)
  for kind in ('lifecycle','native','phase','missing'):
   aa=deepcopy(a);bb=deepcopy(b);route=route_for(aa,bb)
   if kind=='lifecycle':route[0]['lock_end_us']=str(int(bb[0]['decision_us'])+1)
   if kind=='native':route[0]['last_native_ns']=str(int(bb[0]['decision_ns'])+1)
   if kind=='phase':
    for row in bb:row['decision_ns']=str(int(row['decision_ns'])+NS//2);row['decision_us']=str(int(row['decision_us'])+500000)
    route=route_for(aa,bb)
   if kind=='missing':route=None
   r=self.run_(aa+bb,T=120,route=route);self.assertTrue(r['outcome']['halted']);self.assertFalse(any(f['fill_grid_id'].startswith('B:') for f in r['fills']))
 def test_reused_capture_identity_cannot_resume_or_supply_fresh_liquidity(self):
  a=fixture(11,sid='A');b=shifted(10,'B',11);again=shifted(10,'A',21)
  r=self.run_(a+b+again,T=120,route=route_for(a,b));self.assertEqual(r['outcome']['halt_reason'],'reused_or_interleaved_capture')
 def test_unsafe_intermediate_and_trailing_catalogonly_capture_never_silently_skipped(self):
  a=fixture(11,sid='A');c=shifted(90,'C',31);route=route_for(a,c)
  empty=deepcopy(route[0]);empty.update(session_id='B',first_native_ns='',last_native_ns='',first_observed_us='',last_observed_us='',original_rows=0,
    lock_start_us=str(int(a[-1]['decision_us'])+1000000),lock_end_us=str(int(c[0]['decision_us'])-1000000),whole_clock_raw_qualified=False)
  for rows,descriptors in ((a+c,[route[0],empty,route[1]]),(a,[route[0],empty])):
   r=self.run_(rows,T=120,route=descriptors);self.assertTrue(r['outcome']['halted']);self.assertFalse(r['outcome']['terminal_mark_available']);self.exact(r['outcome'])
 def test_bad_future_capture_clock_raw_flags_halt_instead_of_resume(self):
  for flag in ('clock_qualified','raw_watermarks_match','timing_eligible'):
   a=fixture(11,sid='A');b=shifted(110,'B',11);route=route_for(a,b);b[0][flag]=False
   r=self.run_(a+b,T=120,route=route);self.assertEqual(r['outcome']['halt_reason'],'unsafe_whole_capture_clock_raw_or_timing');self.assertFalse(any(f['fill_grid_id'].startswith('B:') for f in r['fills']))
 def test_exact_terminal_mark_may_be_newcapture_only_at_original_native_deadline(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11);r=self.run_(a+b,T=120,route=route_for(a,b));o=r['outcome']
  self.assertEqual(o['terminal_mark_session_id'],'B');self.assertEqual(o['terminal_mark_ns'],str(int(a[0]['decision_ns'])+120*NS))
  b[-1]['valid']=False;r=self.run_(a+b,T=120,route=route_for(a,b));self.assertFalse(r['outcome']['terminal_mark_available'])
 def test_source_observation_counters_are_shared_even_after_fastest_completion(self):
  a=fixture(11,sid='A');a[5]['quality']='stop';b=shifted(110,'B',11);route=route_for(a,b);values=[]
  names=('capture_boundaries_observed','captures_quarantined','qualified_capture_resumptions','suspension_observed_rows','initial_session_id','last_capture_session_id','terminal_mark_session_id')
  for policy in POLICIES:
   o=self.run_(a+b,T=120,q=100,policy=policy,route=route,current=history_provider([a,b]))['outcome'];values.append(tuple(o[n] for n in names))
  self.assertEqual(len(set(values)),1)
 def test_all_four_minute_tail_exposures_are_exact_and_never_pause(self):
  for T in (300,600,900,1800):
   o=self.run_(fixture(20),T=T,mode='strict_stop')['outcome'];self.exact(o);self.assertFalse(o['terminal_mark_available']);self.assertLess(o['executed_quantity'],200)
 def test_1800seconds_repeating_fractional_pace_keeps_exact_cash_quantity_and_areas(self):
  o=self.run_(fixture(1801),T=1800,q=250,mode='strict_stop')['outcome'];self.exact(o);self.assertTrue(o['completed']);self.assertEqual(Decimal(o['remaining_quantity_exact']),0)
  with self.assertRaises(DataError):_guard_long_precision(Decimal(1),Decimal('1e-1500'))
 def test_feature_history_cannot_be_supplied_across_current_capture_boundary(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11)
  def bad(row,**kw):
   if row['session_id']=='A':return dict(available=False,model_available=True,feature_available=False,reason='not_ready')
   return provider(row,**kw)
  with self.assertRaises(DataError):self.run_(a+b,T=120,policy='power_slopes',route=route_for(a,b),current=bad)
 def test_inherited_finite_precision_budget_guard_remains_failclosed(self):
  a=fixture(3,sid='A');b=shifted(118,'B',3)
  for row in b:
   row['midpoint']=1000.;row['ask_ladder_json']=json.dumps([[str(Decimal('1000.01')+Decimal('.01')*i),'10000'] for i in range(10)])
  with self.assertRaises(DataError):self.run_(a+b,T=120,q=200,policy='fastest_feasible',route=route_for(a,b))
 def test_next_capture_after_short_deadline_is_not_a_within_program_boundary(self):
  a=fixture(11,sid='A');b=shifted(10,'B',200)
  for mode in ('strict_stop','segment_resume_same_run_epoch'):
   o=self.run_(a+b,T=120,mode=mode,route=route_for(a,b))['outcome']
   self.assertEqual(o['capture_boundaries_observed'],0);self.assertEqual(o['qualified_capture_resumptions'],0)
   self.assertEqual(o['last_capture_session_id'],'A');self.assertEqual(int(o['information_end_us']),int(a[0]['decision_us'])+120000000)
  b[0]['run_id']='different';b[0]['decision_ns']='not-a-clock'
  o=self.run_(a+b,T=120,route=route_for(a))['outcome'];self.assertEqual(o['capture_boundaries_observed'],0)
 def test_source_opportunities_match_actor_source_state_and_do_not_parse_prices(self):
  a=fixture(11,sid='A');a[5]['quality']='stop';b=shifted(110,'B',11);route=route_for(a,b);program=dict(rows=a+b,capture_route=route)
  for mode in ('strict_stop','segment_resume_same_run_epoch'):
   scanned=minute_source_opportunities(program,120,mode)
   acted=self.run_(a+b,T=120,mode=mode,route=route)['outcome']
   for key,value in scanned['source_counters'].items():self.assertEqual(acted[key],value)
   for key in ('initial_session_id','last_capture_session_id','terminal_mark_session_id'):self.assertEqual(acted[key],scanned[key])
   self.assertTrue(all(int(row['decision_ns'])<int(a[0]['decision_ns'])+120*NS and row['quality']=='two_sided_unverified' for row in scanned['eligible_current_rows']))
   self.assertFalse(scanned['forecast_or_capacity_or_financial_policy_executed'])
  only=fixture(20);only[0]['ask_ladder_json']='not-a-ladder'
  scan=minute_source_opportunities(dict(rows=only),120,'strict_stop');self.assertIs(scan['eligible_current_rows'][0],only[0])
 def test_source_opportunities_exclude_anchored_clock_failed_and_late_points(self):
  a=fixture(11,sid='A');b=shifted(110,'B',11,wall_extra_us=6394803440);route=route_for(a,b)
  scan=minute_source_opportunities(dict(rows=a+b,capture_route=route),120,'segment_resume_same_run_epoch')
  self.assertEqual(scan['stop_reason'],'original_anchored_receipt_clock_divergence');self.assertTrue(all(r['session_id']=='A' for r in scan['eligible_current_rows']))
 def test_model_callback_gets_original_current_rows_only_and_batch_has_fifth_table(self):
  rows=fixture(121);seen=[]
  def current(row,**kw):seen.append(row['grid_id']);self.assertNotIn('rows',row);return provider(row,**kw)
  r=simulate_minute_program(rows,'power_slopes',self.cfg(120),forecast_provider=current);self.assertTrue(seen);self.assertTrue(all(d['bounded_model_horizon_seconds']<=10 for d in r['decisions']))
  b=run_minute_program_batch([dict(metadata=dict(program_id='fixed'),rows=rows,capture_route=route_for(rows))],config=self.cfg(120),policies=('twap',))
  self.assertEqual(set(b),{'outcomes','decisions','fills','cancellations','capture_events'});self.assertEqual(set(b['outcomes'].operational_mode),{'strict_stop'})

if __name__=='__main__':unittest.main()
