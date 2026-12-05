"""Software-only controller fixtures; never empirical acquisition evidence."""
from copy import deepcopy
from decimal import Decimal,localcontext
from fractions import Fraction
import itertools,json,math,sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.long_deadline_purchasing import (LongDeadlineConfig,milestone_tranche,
 optimize_long_deadline_plan,build_long_deadline_program_cohort,
 simulate_long_deadline_program,run_long_deadline_program_batch,NS,POLICIES)
from orderbook.daily_gap_purchasing import simulate_gap_program
from orderbook.daily_gap_optimizer import optimize_purchase_plan_vectorized
from orderbook.portfolio_acquisition import AcquisitionConfig,optimize_purchase_plan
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


class LongDeadlinePurchasingTests(unittest.TestCase):
 def cfg(self,q=200.,T=60):return LongDeadlineConfig(quantity=q,deadline_seconds=T)
 def test_new_config_delegates_unchanged_ten_second_execution_config(self):
  for T in (10,30,60,120):
   c=self.cfg(T=T).validate();b=c.acquisition_config()
   self.assertEqual((b.history_seconds,b.forecast_seconds,b.deadline_seconds),(10,10,10))
   self.assertEqual((b.max_child_quantity,b.max_depth_fraction,b.quantity_quantum,b.latency_steps),(25.,.05,5.,1))
  for T in (9,300,True,60.):
   with self.assertRaises(DataError):self.cfg(T=T).validate()
  with self.assertRaises(DataError):AcquisitionConfig(deadline_seconds=60).validate()
 def test_exact_absolute_milestone_does_not_refresh_a_ten_second_budget(self):
  first=milestone_tranche(200,200,0,120)
  self.assertEqual(first['planned_tranche_quantity_exact'],'20.0')
  next_=milestone_tranche(180,200,NS,120)
  self.assertEqual(Decimal(next_['planned_tranche_quantity_exact']),0)
  self.assertEqual(Fraction(next_['milestone_target_exact']),Fraction(55,3))
  self.assertEqual(next_['remaining_slots'],119)
 def test_fractional_fill_rounds_additional_tranche_on_original_lattice(self):
  m=milestone_tranche(Decimal('199.7'),200,20*NS,120)
  self.assertEqual(Decimal(m['planned_tranche_quantity_exact']),50)
  self.assertEqual(Decimal(m['terminal_remaining_quantity_exact']),Decimal('149.7'))
  final=milestone_tranche(Decimal('39.7'),200,115*NS,120)
  self.assertEqual(Decimal(final['planned_tranche_quantity_exact']),Decimal('39.7'))
  self.assertEqual(Decimal(final['terminal_remaining_quantity_exact']),0)
 def test_milestone_clock_and_rounding_boundaries_are_not_float_rounded(self):
  self.assertEqual(Decimal(milestone_tranche(200,200,5*NS,120)['planned_tranche_quantity_exact']),25)
  for elapsed in (1,-NS,120*NS):
   with self.assertRaises(DataError):milestone_tranche(200,200,elapsed,120)
 def test_terminal_zero_randomized_exact_old_optimizer_parity(self):
  rng=np.random.default_rng(20261115);u=np.linspace(0,1,21)
  for _ in range(30):
   H=int(rng.integers(1,11));Q=float(rng.choice([100,200,250]));R=Decimal(str(Q))-Decimal('0.3') if rng.integers(2) else Decimal(str(Q))
   cap=float(rng.choice([5,15,25]));L=rng.uniform(.01,1,H);E=rng.uniform(0,.5,(H,1))*u[None,:]**2
   args=(L,E,u,R,Q,cap,5.,float(rng.choice([0,.1,1])),float(rng.choice([0,.01])),100.)
   new=optimize_long_deadline_plan(*args,terminal_remaining=0)
   self.assertEqual(new,optimize_purchase_plan_vectorized(*args))
   self.assertEqual(new,optimize_purchase_plan(*args))
 def test_partial_terminal_optimizer_matches_small_exhaustive_search(self):
  u=np.linspace(0,1,21);L=np.array([.3,.2,.4]);E=np.array([.2*u*u,.1*u*u,.3*u*u]);Q=20.;R=20.;cap=10.;terminal=10.
  answer=optimize_long_deadline_plan(L,E,u,R,Q,cap,risk_bps=.1,fee_per_child=.01,current_midpoint=100.,terminal_remaining=terminal)
  costs=[]
  for plan in itertools.product((10.,5.,0.),repeat=3):
   if sum(plan)!=R-terminal:continue
   r=R;total=0.
   for h,q in enumerate(plan):
    total+=q*L[h]+Q*(np.interp((Q-r+q)/Q,u,E[h])-np.interp((Q-r)/Q,u,E[h]))+.1*Q*((r-q)/Q)**2+(.01*10000/100 if q>0 else 0)
    r-=q
   costs.append((total,plan))
  best=min(costs,key=lambda x:x[0]);self.assertAlmostEqual(answer['objective'],best[0],places=12);self.assertEqual(tuple(answer['plan']),best[1])
  self.assertEqual(sum(Decimal(q) for q in answer['plan_exact']),10)
 def test_no_more_than_ten_forecast_slots_and_terminal_must_be_on_lattice(self):
  u=np.linspace(0,1,21)
  with self.assertRaises(DataError):optimize_long_deadline_plan(np.ones(11),np.zeros((11,21)),u,100,100,25)
  with self.assertRaises(DataError):optimize_long_deadline_plan(np.ones(10),np.zeros((10,21)),u,100,100,25,terminal_remaining=2)
 def test_t10_all_nine_financial_and_decision_parity(self):
  fields=('executed_quantity_exact','remaining_quantity_exact','research_cash_spent','research_principal','research_fees','executed_shortfall_bps','marked_shortfall_bps','target_wait_area_seconds','held_quantity_seconds_exact','unfilled_squared_quantity_seconds_exact','cancellation_count')
  decisions=('requested_quantity_exact','current_cap_exact','remaining_slots','reason','model_active','model_eligible','fallback_used','planned_objective_bps_quantity')
  for Q in (100.,200.,250.):
   for policy in POLICIES:
    rows=fixture();invalid(rows,4)
    a=simulate_gap_program(rows,policy,AcquisitionConfig(quantity=Q),forecast_provider=provider,risk_bps=.1,fee_per_child=.01)
    b=simulate_long_deadline_program(rows,policy,self.cfg(Q,10),forecast_provider=provider,risk_bps=.1,fee_per_child=.01)
    for key in fields:self.assertEqual(a['outcome'][key],b['outcome'][key],(policy,key))
    self.assertEqual(len(a['decisions']),len(b['decisions']))
    for x,y in zip(a['decisions'],b['decisions']):
     for key in decisions:
      if isinstance(x[key],float) and math.isnan(x[key]):self.assertTrue(math.isnan(y[key]))
      else:self.assertEqual(x[key],y[key],(policy,key))
 def test_long_deadline_uses_only_short_surfaces_and_global_Q(self):
  calls=[]
  def current(row,**kw):calls.append((dict(row),kw));return provider(row,**kw)
  r=simulate_long_deadline_program(fixture(121),'power_slopes',self.cfg(200,120),forecast_provider=current)
  self.assertTrue(all(k['quantity']==200. for _,k in calls))
  self.assertTrue(all(d['planning_horizon_seconds']<=10 for d in r['decisions']))
  noops=[d for d in r['decisions'] if d['reason']=='absolute_milestone_no_purchase_due']
  self.assertTrue(noops);called={x['grid_id'] for x,_ in calls}
  self.assertTrue(all(d['decision_grid_id'] not in called and not d['model_active'] and not d['fallback_used'] for d in noops))
  self.assertEqual(r['outcome']['milestone_noop_decisions'],len(noops))
 def test_gaps_cancel_pending_but_exposure_and_known_inventory_keep_elapsed_T(self):
  rows=fixture(121);invalid(rows,20);invalid(rows,40)
  r=simulate_long_deadline_program(rows,'twap',self.cfg(250,120),fee_per_child=.01);o=r['outcome']
  forbidden={rows[i]['grid_id'] for i in (20,21,40,41)}
  self.assertTrue(all(f['fill_grid_id'] not in forbidden for f in r['fills']))
  self.assertLessEqual(o['executed_quantity'],250);self.assertLessEqual(o['research_cash_spent'],o['research_cash_budget'])
  self.assertEqual(Decimal(o['unfilled_quantity_seconds_exact'])+Decimal(o['held_quantity_seconds_exact']),Decimal(250*120))
  self.assertGreaterEqual(len(r['cancellations']),2)
 def test_same_price_keys_do_not_replenish_on_unchanged_observed_book(self):
  rows=fixture(121)
  asks=[[str(Decimal('100.01')+Decimal('.01')*i),'25'] for i in range(10)]
  for row in rows:row['ask_ladder_json']=json.dumps(asks)
  r=simulate_long_deadline_program(rows,'twap',self.cfg(250,120));used={}
  for fill in r['fills']:
   for price,size in json.loads(fill['levels_used_json']):used[price]=used.get(price,Fraction(0))+Fraction(Decimal(size))
  self.assertTrue(all(v<=25 for v in used.values()))
  self.assertEqual(sum(used.values(),Fraction(0)),Fraction(Decimal(r['outcome']['executed_quantity_exact'])))
  self.assertEqual(Decimal(r['outcome']['remaining_quantity_exact']),0);self.assertTrue(r['outcome']['completed'])
 def test_fatal_stop_halts_but_post_halt_residual_exposure_reaches_deadline(self):
  rows=fixture(121);rows[5]['quality']='stop'
  r=simulate_long_deadline_program(rows,'twap',self.cfg(200,120));o=r['outcome']
  self.assertTrue(o['halted']);self.assertTrue(o['halt_reason'].endswith('stop'))
  self.assertTrue(all(int(f['fill_ns'])<int(rows[5]['decision_ns']) for f in r['fills']))
  self.assertEqual(Decimal(o['unfilled_quantity_seconds_exact'])+Decimal(o['held_quantity_seconds_exact']),24000)
  self.assertFalse(o['qualified_terminal_quote_available'])
 def test_partial_observed_tail_never_completes_or_forward_fills_missing_mark(self):
  r=simulate_long_deadline_program(fixture(11),'twap',self.cfg(200,120));o=r['outcome']
  self.assertFalse(o['completed']);self.assertFalse(o['terminal_mark_available']);self.assertTrue(math.isnan(o['marked_shortfall_bps']))
  self.assertEqual(int(o['deadline_ns'])-int(o['start_ns']),120*NS)
 def test_actual_deadline_quote_retains_wall_microsecond_jitter(self):
  rows=fixture(61);rows[-1]['decision_us']=str(int(rows[-1]['decision_us'])+3)
  o=simulate_long_deadline_program(rows,'twap',self.cfg(200,60))['outcome']
  self.assertTrue(o['terminal_mark_available']);self.assertEqual(int(o['terminal_mark_us'])-int(o['nominal_wall_deadline_us']),3)
 def test_missing_or_invalid_deadline_quote_is_not_padded_even_after_completion(self):
  rows=fixture(61);invalid(rows,60)
  o=simulate_long_deadline_program(rows,'fastest_feasible',self.cfg(100,60))['outcome']
  self.assertTrue(o['completed']);self.assertFalse(o['terminal_mark_available']);self.assertTrue(math.isnan(o['marked_shortfall_bps']))
 def test_capture_context_change_does_not_adopt_another_recording(self):
  rows=fixture(121);rows[4]['session_id']='another'
  r=simulate_long_deadline_program(rows,'twap',self.cfg(200,120))
  self.assertTrue(r['outcome']['halted']);self.assertLess(r['outcome']['executed_quantity'],200)
  self.assertFalse(r['outcome']['terminal_mark_available'])
 def test_whole_source_clock_or_raw_failure_and_future_model_are_not_bypassed(self):
  for field in ('clock_qualified','raw_watermarks_match','timing_eligible'):
   rows=fixture(61);rows[30][field]=False
   with self.assertRaises(DataError):simulate_long_deadline_program(rows,'twap',self.cfg())
  def bad(row,**kw):
   x=provider(row,**kw);x['availability_label_us']=x['feature_start_us'];return x
  with self.assertRaises(DataError):simulate_long_deadline_program(fixture(61),'power_slopes',self.cfg(),forecast_provider=bad)
 def test_provider_receives_only_current_copy_not_future_rows(self):
  rows=fixture(61);seen=[]
  def current(row,**kw):
   self.assertNotIn('rows',row);seen.append(row['grid_id']);row['untrusted_mutation']='not_saved';return provider(row,**kw)
  simulate_long_deadline_program(rows,'flex_slopes',self.cfg(),forecast_provider=current)
  self.assertTrue(seen);self.assertTrue(all('untrusted_mutation' not in row for row in rows))
 def test_shared_120s_cohort_has121spacing_and_keeps_partial_invalid_future(self):
  rows=fixture(400);invalid(rows,5)
  r=build_long_deadline_program_cohort({'2026-10-09':pd.DataFrame(rows)},max_programs_per_day=2)
  self.assertEqual(len(r['all_programs']),4);self.assertEqual(len(r['programs']),2)
  self.assertEqual([p['metadata']['candidate_index'] for p in r['programs']],[1,3])
  self.assertEqual([p['metadata']['start_row_index'] for p in r['all_programs']],[0,121,242,363])
  self.assertTrue(r['all_programs'][-1]['metadata']['partial_observed_tail'])
  self.assertFalse(r['parameters']['future_quality_or_completion_used_for_selection'])
 def test_interleaved_obligation_overlap_and_batch_limit_are_explicit(self):
  a=fixture(122);b=fixture(122,sid='2',start='2026-10-09T14:01:40Z',ns=1)
  c=build_long_deadline_program_cohort({'2026-10-09':pd.DataFrame(a+b)})
  self.assertTrue(c['candidates'].selection_reason.eq('interleaved_capture_obligation_overlap').any())
  with self.assertRaises(DataError):run_long_deadline_program_batch([dict(rows=a)]*1112,config=self.cfg())
 def test_shared_long_reservation_does_not_read_later_quality_for_short_deadline(self):
  rows=fixture(121);rows[11]['clock_qualified']=False
  rows[12]['ask_ladder_json']='poisoned future ladder'
  o=simulate_long_deadline_program(rows,'twap',self.cfg(200,10))['outcome']
  self.assertTrue(o['completed']);self.assertTrue(o['terminal_mark_available'])
 def test_long_precision_guard_fails_closed_and_never_calls_tiny_residual_complete(self):
  from orderbook.long_deadline_purchasing import _guard_long_precision,_paced_quantity
  with self.assertRaises(DataError):_guard_long_precision(Decimal(1),Decimal('1e-1500'))
  tiny=Decimal('1e-380');self.assertGreater(tiny,0);self.assertEqual(_paced_quantity(tiny,1,120),tiny)
  rows=fixture(2);rows[1]['quality']='stop'
  o=simulate_long_deadline_program(rows,'twap',self.cfg(200,120))['outcome']
  self.assertFalse(o['completed']);self.assertGreater(Decimal(o['remaining_quantity_exact']),0)
 def test_positive_subfloat_residual_is_not_reported_as_completed(self):
  rows=fixture(31)
  with localcontext() as arithmetic:
   arithmetic.prec=1024;tiny=Decimal('1e-380')
   asks=[[str(Decimal('100.01')+Decimal('.01')*i),str(Decimal(50)-2*tiny)] for i in range(10)]
  rows[4]['ask_ladder_json']=json.dumps(asks);rows[5]['quality']='stop'
  o=simulate_long_deadline_program(rows,'fastest_feasible',self.cfg(100,30))['outcome']
  self.assertEqual(Decimal(o['remaining_quantity_exact']),tiny)
  self.assertEqual(o['remaining_quantity'],0.)
  self.assertFalse(o['completed'])
 def test_batch_keeps_deadline_and_original_case_id_schema(self):
  programs=[dict(metadata=dict(program_id='fixed-anchor'),rows=fixture(61))]
  r=run_long_deadline_program_batch(programs,config=self.cfg(),policies=('twap','fastest_feasible'))
  self.assertEqual(set(r['outcomes'].deadline_seconds),{60});self.assertEqual(set(r['outcomes'].forecast_seconds),{10})
  self.assertEqual(set(r['outcomes'].program_id),{'fixed-anchor'})
  self.assertEqual(set(r['outcomes'].planner_contract),{'absolute_clock_milestone_bounded_MPC'})

if __name__=='__main__':unittest.main()
