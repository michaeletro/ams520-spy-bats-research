"""Synthetic causality/ledger fixtures only, never empirical purchasing evidence."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import itertools
import json
import sys
import unittest

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.portfolio_acquisition import (AcquisitionConfig,AcquisitionModelConfig,
    INPUT_FEATURES,POLICIES,build_acquisition_dataset,fit_future_cost_models,
    predict_future_surfaces,optimize_purchase_plan,simulate_acquisition_program,
    verify_model_availability,summarize_acquisitions,run_portfolio_acquisition)
from orderbook.python_data import DataError
from orderbook.slope_strategy import StrategyError,VisibleLiquidityLedger
from orderbook.shape_curve_models import curve_geometry


def source_fixture(days=3,seconds=44):
    """Complete synthetic L10 source identities and exact one-second grids."""
    rows=[]
    for d in range(days):
        when=pd.Timestamp('2026-10-07T14:00:00Z')+pd.Timedelta(days=d)
        for k in range(seconds):
            mid=100.+d*.2+k*.0001;step=.001+(k%9)*.00005
            ask=np.array([mid+.01+i*step for i in range(10)])
            bid=np.array([mid-.01-i*step for i in range(10)])
            masses=np.ones(10)/10;aq=np.repeat(100.,10);bq=np.repeat(100.,10)
            ga=curve_geometry((ask-mid)/mid*10000,masses);gb=curve_geometry((mid-bid)/mid*10000,masses)
            now=when+pd.Timedelta(seconds=k);sid=str(d+1);ns=2**53+k*1_000_000_000
            rows.append(dict(grid_id=f'{sid}:{ns}',session_id=sid,day=now.strftime('%Y-%m-%d'),
                source='ibkr_tws',symbol='SPY',venue='BATS',contract_id='756733',run_id='synthetic-acquisition',
                decision_ns=str(ns),decision_us=str(now.value//1000),receipt_time=now.isoformat(),
                valid=True,quality='two_sided_unverified',generation='1',epoch='1',episode_id=f'{sid}:1',
                clock_qualified=True,raw_watermarks_match=True,timing_eligible=True,
                last_event_id=str(2**53+k+100),sequence=str(k+1),levels=10,midpoint=mid,
                ask_depth=1000.,bid_depth=1000.,spread_bps=(ask[0]-bid[0])/mid*10000,depth_imbalance=0.,
                ask_hhi=.1,bid_hhi=.1,ask_linear_slope_bps=ga['linear_slope_bps'],
                bid_linear_slope_bps=gb['linear_slope_bps'],
                ask_slope_quantity_bps_per_1000=ga['linear_slope_bps'],bid_slope_quantity_bps_per_1000=gb['linear_slope_bps'],
                ask_ladder_json=json.dumps([[repr(float(p)),repr(float(q))] for p,q in zip(ask,aq)]),
                bid_ladder_json=json.dumps([[repr(float(p)),repr(float(q))] for p,q in zip(bid,bq)])))
    return pd.DataFrame(rows)


CFG=AcquisitionConfig(risk_bps=(0.,),fee_scenarios=(0.,))
MC=AcquisitionModelConfig(ridge_penalties=(.1,),power_grid=(2.,),
    boosting_candidates=((8,3,.1),),min_train_origins=2,min_validation_origins=2,
    min_test_origins=2,min_samples_leaf=2,threads=1)


def program_fixture(mid=100.,quantity=100.,size='100'):
    rows=source_fixture(days=1,seconds=11).to_dict('records')
    for row in rows:
        row['midpoint']=mid
        row['ask_ladder_json']=json.dumps([[str(Decimal(str(mid))+Decimal('.01')+Decimal(i)/1000),size] for i in range(10)])
        row['_valid']=True;row['_selected']=True
    features={r['grid_id']:dict(grid_id=r['grid_id'],feature_start_us=str(int(r['decision_us'])-10_000_000)) for r in rows}
    u=np.linspace(0,1,21)
    forecasts={r['grid_id']:dict(L=np.zeros(10),powerE=np.tile(u*u,(10,1)),
                flexE=np.tile(u*u,(10,1)),u=u,quantity=quantity) for r in rows}
    return rows,features,forecasts


class FutureCostAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=source_fixture();cls.data=build_acquisition_dataset(cls.source,CFG,MC)
        cls.fitted=fit_future_cost_models(cls.data,CFG,MC)

    def test_future_target_normalization_and_zero_excess_below_best_depth(self):
        data=self.data;labels=data['label_rows'];origin=data['origins'].iloc[0]
        first=labels.iloc[0]
        future=self.source[self.source.grid_id.eq(f"{origin.session_id}:{int(origin.decision_ns)+1_000_000_000}")].iloc[0]
        best=float(json.loads(future.ask_ladder_json)[0][0])
        mid=float(origin.midpoint)
        self.assertAlmostEqual(first.true_L_bps,10000*(best/mid-1))
        np.testing.assert_allclose(data['E'][0],0.,atol=1e-12) # all Q100 at the best price
        self.assertEqual(len(labels),len(data['origins'])*10)

    def test_grid_clock_raw_generation_and_source_fail_closed(self):
        for key,value in [('clock_qualified',False),('raw_watermarks_match',False),('generation','2'),('epoch','2'),('source','mock')]:
            bad=self.source.copy();bad.loc[15,key]=value
            with self.subTest(key=key),self.assertRaises((DataError,StrategyError)):
                build_acquisition_dataset(bad,CFG,MC)
        with self.assertRaises((DataError,StrategyError)):
            build_acquisition_dataset(self.source.drop(index=15),CFG,MC)

    def test_scaling_models_and_capacity_selection_ignore_holdout_targets(self):
        altered={key:(value.copy() if isinstance(value,(pd.DataFrame,np.ndarray)) else value) for key,value in self.data.items()}
        holdout=altered['label_rows'].partition.eq('development_holdout').to_numpy()
        altered['L'][holdout]+=999.;altered['E'][holdout]+=np.linspace(0,50,21)**2
        fitted=fit_future_cost_models(altered,CFG,MC)
        self.assertEqual(fitted['metadata']['selected_settings'],self.fitted['metadata']['selected_settings'])
        np.testing.assert_array_equal(fitted['scaler_mean'],self.fitted['scaler_mean'])
        a=predict_future_surfaces(self.fitted,self.data['features'].iloc[:3])
        b=predict_future_surfaces(fitted,self.data['features'].iloc[:3])
        for key in ('L','powerE','flexE'):np.testing.assert_allclose(a[key],b[key],rtol=0,atol=0)

    def test_both_families_share_exact_causal_inputs_and_train_only_range(self):
        names=self.fitted['metadata']['feature_names']
        self.assertEqual(names,INPUT_FEATURES+['known_horizon_seconds/forecast_seconds'])
        self.assertFalse(any('future' in name or 'label' in name for name in names))
        data=self.data;raw=data['forecast_inputs'][INPUT_FEATURES+['horizon_seconds']].to_numpy(float);raw[:,-1]/=10
        train=data['label_rows'].partition.eq('train').to_numpy()
        np.testing.assert_allclose(self.fitted['metadata']['training_feature_min'],raw[train].min(axis=0))
        self.assertFalse(self.fitted['metadata']['test_labels_used_for_fitting_or_selection'])

    def test_exact_model_availability_precedes_entire_evaluation_history(self):
        cutoff=int(self.fitted['metadata']['availability_label_us'])
        self.assertEqual(verify_model_availability(self.fitted,cutoff+1,'development_holdout'),'post_selection_available')
        for stamp in (cutoff,cutoff-1):
            with self.assertRaises(DataError):verify_model_availability(self.fitted,stamp,'development_holdout')
        self.assertEqual(verify_model_availability(self.fitted,0,'validation'),'model_selection_diagnostic')

    def test_golden_cumulative_cost_does_not_reset_per_child(self):
        u=np.linspace(0,1,21);E=np.maximum(0.,u-.5)*100
        result=optimize_purchase_plan(np.repeat(100.,2),np.tile(E,(2,1)),u,100.,100.,50.,50.)
        self.assertTrue(result['feasible']);self.assertAlmostEqual(result['objective']/100,150.)
        remaining=optimize_purchase_plan(np.repeat(100.,2),np.tile(E,(2,1)),u,75.,100.,50.,25.)
        self.assertAlmostEqual(remaining['objective']/100,125.)

    def test_stationary_surfaces_telescope_with_shared_earliest_tie_break(self):
        u=np.linspace(0,1,21);E=50*u*u
        result=optimize_purchase_plan(np.repeat(100.,10),np.tile(E,(10,1)),u,100.,100.,25.,5.)
        self.assertEqual(result['plan'][:4],[25.]*4)
        self.assertAlmostEqual(result['objective']/100,150.)
        for q in ([25,25,25,25,0,0,0,0,0,0],[10]*10,[0]*6+[25]*4):
            total=0.;s=0.
            for child in q:
                total+=child*100+100*(np.interp((s+child)/100,u,E)-np.interp(s/100,u,E));s+=child
            self.assertAlmostEqual(total,result['objective'])

    def test_dynamic_program_matches_brute_force_with_price_risk_and_fee(self):
        rng=np.random.default_rng(17);u=np.linspace(0,1,21)
        for _ in range(15):
            H=int(rng.integers(2,5));R=float(rng.choice([15,20]));L=rng.normal(0,3,H)
            E=rng.uniform(0,2,(H,1))*u[None,:]**2;risk=float(rng.choice([0,.1,1]));fee=float(rng.choice([0,.01]))
            result=optimize_purchase_plan(L,E,u,R,20.,10.,5.,risk,fee,100.)
            costs=[]
            for plan in itertools.product([0,5,10],repeat=H):
                if sum(plan)!=R:continue
                remaining=R;cost=0.
                for h,q in enumerate(plan):
                    base=20-remaining;remaining-=q
                    cost+=q*L[h]+20*(np.interp((base+q)/20,u,E[h])-np.interp(base/20,u,E[h]))+risk*20*(remaining/20)**2+(fee*100 if q else 0)
                costs.append(cost)
            self.assertTrue(result['feasible']);self.assertAlmostEqual(result['objective'],min(costs),8)

    def test_fractional_residual_is_not_rounded_or_false_completed(self):
        u=np.linspace(0,1,21);r=Decimal('0.000000000000000000000001')
        result=optimize_purchase_plan([0.],np.zeros((1,21)),u,r,Decimal('100'),Decimal('25'),5.)
        self.assertEqual(Decimal(result['quantity_exact']),r)
        rows,features,forecast=program_fixture(quantity=100.0000000001,size='0.000000000001')
        cfg=replace(CFG,quantity=100.0000000001)
        outcome,_,_=simulate_acquisition_program(rows,'fastest_feasible',cfg,features,forecast)
        self.assertFalse(outcome['completed']);self.assertGreater(Decimal(outcome['remaining_quantity_exact']),0)

    def test_no_fresh_book_refill_and_no_overlapping_or_same_tick_fill(self):
        rows,features,forecast=program_fixture(size='3')
        cfg=replace(CFG,max_depth_fraction=1.,max_child_quantity=25.)
        outcome,decisions,fills=simulate_acquisition_program(rows,'fastest_feasible',cfg,features,forecast)
        self.assertEqual(outcome['executed_quantity'],30.);self.assertFalse(outcome['completed'])
        self.assertEqual(outcome['remaining_quantity'],70.)
        self.assertTrue(all(int(f['fill_ns'])-int(f['decision_ns'])==1_000_000_000 for f in fills))
        self.assertEqual(len({f['fill_grid_id'] for f in fills}),len(fills))

    def test_future_mutation_cannot_change_first_released_controller_decision(self):
        rows,features,forecast=program_fixture()
        for prediction in forecast.values():prediction['L']=np.arange(10.)
        original,decisions,_=simulate_acquisition_program(rows,'future_power',CFG,features,forecast)
        changed=[dict(r) for r in rows]
        for row in changed[1:]:row['ask_ladder_json']=json.dumps([[str(101+i/1000),'100'] for i in range(10)])
        altered,other,_=simulate_acquisition_program(changed,'future_power',CFG,features,forecast)
        self.assertEqual(decisions[0],other[0])
        self.assertNotEqual(original['research_cash_spent'],altered['research_cash_spent'])

    def test_budget_fee_and_cost_decomposition_reconcile(self):
        rows,features,forecast=program_fixture()
        cfg=replace(CFG,budget_buffer_bps=0.)
        result,_,fills=simulate_acquisition_program(rows,'fastest_feasible',cfg,features,forecast,fee_per_child=.01)
        self.assertLessEqual(result['research_cash_spent'],result['research_cash_budget'])
        self.assertFalse(result['completed'])
        self.assertAlmostEqual(sum(result[k+'_bps'] for k in ('timing','spread','walking','adverse','fees')),result['executed_shortfall_bps'])
        self.assertAlmostEqual(sum(f['research_fee'] for f in fills),result['research_fees'])
        self.assertAlmostEqual(result['final_cash']+result['executed_quantity']*result['terminal_midpoint'],result['terminal_marked_wealth'])

    def test_missing_quantity_prediction_and_program_clock_barriers_rejected(self):
        rows,features,forecast=program_fixture()
        forecast[rows[0]['grid_id']].pop('quantity')
        with self.assertRaises(DataError):simulate_acquisition_program(rows,'future_power',CFG,features,forecast)
        for key,value in [('decision_ns',str(int(rows[3]['decision_ns'])+1)),('clock_qualified',False),('epoch','2'),('valid','False')]:
            changed=[dict(r) for r in rows];changed[3].pop('_valid',None);changed[3][key]=value
            with self.subTest(key=key),self.assertRaises(DataError):
                simulate_acquisition_program(changed,'twap',CFG,features,forecast)

    def test_qualified_monotonic_grid_preserves_nonuniform_wall_mapping(self):
        rows,features,forecast=program_fixture()
        # Actual qualified caches map a latest-callback monotonic offset to
        # integer microseconds: adjacent wall deltas need not equal1e6 exactly.
        offsets=[0,0,0,0,1,1,0,0,0,0,0]
        for row,offset in zip(rows,offsets):
            row['decision_us']=str(int(row['decision_us'])+offset)
            row['receipt_time']=pd.Timestamp(int(row['decision_us']),unit='us',tz='UTC').isoformat()
        wall=np.diff([int(r['decision_us']) for r in rows])
        self.assertEqual((int(wall.min()),int(wall.max())),(999999,1000001))
        result,_,fills=simulate_acquisition_program(rows,'twap',CFG,features,forecast)
        self.assertTrue(result['completed'])
        self.assertTrue(all(int(f['fill_ns'])-int(f['decision_ns'])==1_000_000_000 for f in fills))
        self.assertEqual(fills[3]['fill_us'],rows[4]['decision_us'])
        backward=[dict(r) for r in rows];backward[4]['decision_us']=backward[3]['decision_us']
        with self.assertRaises(DataError):simulate_acquisition_program(backward,'twap',CFG,features,forecast)

    def test_incomplete_case_is_never_a_cheaper_equal_target_comparison(self):
        rows,features,forecast=program_fixture();outcomes=[]
        for pid in ['1','2']:
            for policy in POLICIES:
                outcome,_,_=simulate_acquisition_program(rows,policy,CFG,features,forecast,pid)
                if pid=='2' and policy=='future_flex':
                    outcome.update(completed=False,remaining_quantity=50.,executed_quantity=50.,completion_rate=.5,executed_shortfall_bps=-1000.)
                outcomes.append(outcome)
        summary,paired,_=summarize_acquisitions(pd.DataFrame(outcomes),CFG)
        self.assertTrue(paired.common_completed_programs.eq(1).all())
        self.assertTrue(paired.common_completed_program_ids_json.eq('["1"]').all())
        self.assertEqual(summary.loc[summary.policy.eq('future_flex'),'completed_programs'].iloc[0],1)
        absent=pd.DataFrame(outcomes);absent.loc[absent.program_id.eq('1') & absent.policy.eq('future_flex'),'completed']=False
        _,paired,_=summarize_acquisitions(absent,CFG)
        self.assertTrue(paired.mean_delta_shortfall_bps.isna().all())

    def test_run_exports_all_common_identities_and_forecast_result_schemas(self):
        run=run_portfolio_acquisition(self.source,CFG,MC)
        self.assertEqual(run['status'],'completed_offline_acquisition_proxy_pilot')
        self.assertEqual(set(run['programs'].policy),set(POLICIES))
        self.assertEqual(len(run['programs']),len(run['program_cohort'])*5)
        self.assertEqual(len(run['forecast_predictions']),len(run['dataset']['label_rows'])*20)
        self.assertEqual(set(run['forecast_metrics'].model),{'L_component','L_only','power','flex'})
        self.assertTrue(run['parameters']['no_orders'])
        self.assertTrue(run['parameters']['no_model_or_sensitivity_selection_on_holdout'])
        self.assertTrue(run['program_cohort'].loc[run['program_cohort'].partition.eq('development_holdout'),'model_availability_status'].eq('post_selection_available').all())


if __name__=='__main__':unittest.main()
