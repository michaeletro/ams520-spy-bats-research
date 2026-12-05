"""Synthetic static-curve protocol fixtures, not observed financial results."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.cost_curve_data import (build_cost_dataset,exact_costs_at_quantities,
    split_dates,calibrate_slope_regimes,apply_slope_regimes,training_sample_indices)
from orderbook.python_data import DataError
from orderbook.shape_curve_models import curve_geometry


def fixture(days=('2026-10-07',), rows=5):
    values=[]
    aq=['10.123456789012345678901234567890']+[str(10*(i+1)) for i in range(1,10)]
    bq=[str(15*(i+1)) for i in range(10)]
    ad=float(sum(map(Decimal,aq)));bd=float(sum(map(Decimal,bq)))
    asks=[[repr(101.+i),q] for i,q in enumerate(aq)]
    bids=[[repr(99.-i),q] for i,q in enumerate(bq)]
    mass=np.asarray([float(x) for x in aq])/ad;bm=np.asarray([float(x) for x in bq])/bd
    geometry=curve_geometry(np.arange(1,11)*100.,mass)
    bg=curve_geometry(np.arange(1,11)*100.,bm)
    for j,day in enumerate(days):
        when=pd.Timestamp(day+'T14:00:00Z')
        sid=str(j+1)
        for i in range(rows):
            stamp=when+pd.Timedelta(seconds=i)
            ns=2**53+i*1_000_000_000
            values.append(dict(grid_id=sid+':'+str(ns),session_id=sid,day=day,
                source='ibkr_tws',symbol='SPY',venue='BATS',contract_id='756733',
                run_id='synthetic-cost-fixture',decision_ns=str(ns),decision_us=str(stamp.value//1000),
                receipt_time=stamp,valid=True,quality='two_sided_unverified',generation='1',epoch='1',
                episode_id=sid+':1',clock_qualified=True,raw_watermarks_match=True,timing_eligible=True,
                last_event_id=str(2**53+100+i),sequence=str(i+1),levels=10,midpoint=100.,
                ask_depth=ad,bid_depth=bd,spread_bps=200.,depth_imbalance=(bd-ad)/(bd+ad),
                ask_hhi=float(np.dot(mass,mass)),bid_hhi=float(np.dot(bm,bm)),
                ask_linear_slope_bps=geometry['linear_slope_bps'],bid_linear_slope_bps=bg['linear_slope_bps'],
                ask_slope_quantity_bps_per_1000=geometry['linear_slope_bps']/ad*1000,
                bid_slope_quantity_bps_per_1000=bg['linear_slope_bps']/bd*1000,
                ask_ladder_json=json.dumps(asks,separators=(',',':')),
                bid_ladder_json=json.dumps(bids,separators=(',',':'))))
    return pd.DataFrame(values)


class CostCurveDataTests(unittest.TestCase):
    def test_current_curve_integral_and_exact_decimal_ladder_are_preserved(self):
        f=fixture();before=f.copy(deep=True)
        d=build_cost_dataset(f)
        self.assertEqual(d['total_cost_bps_depth'].shape,(5,17))
        self.assertTrue(np.equal(d['total_cost_bps_depth'][:,0],0).all())
        q=5.;F=exact_costs_at_quantities(d,[0],[q])[0,0]
        self.assertAlmostEqual(F,100*q/d['depth'][0],12)
        q=20.;F=exact_costs_at_quantities(d,[0],[q])[0,0]
        first=float(Decimal('10.123456789012345678901234567890'))
        self.assertAlmostEqual(F,(first*100+(q-first)*200)/d['depth'][0],12)
        self.assertEqual(d['states'].ask_ladder_json.iloc[0],f.ask_ladder_json.iloc[0])
        self.assertEqual(json.loads(d['states'].ask_ladder_json.iloc[0])[0][1],
                         '10.123456789012345678901234567890')
        self.assertGreater(int(d['states'].last_event_id.iloc[0]),2**53)
        self.assertTrue(np.isfinite(d['states'][d['feature_names']].to_numpy()).all())
        self.assertTrue(np.all(np.diff(d['marginal_excess_bps'],axis=1)>=-1e-7))
        pd.testing.assert_frame_equal(f,before)

    def test_invalid_and_offhours_rows_are_audited_without_being_promoted(self):
        f=fixture(rows=5)
        f.loc[2,['valid','quality','episode_id']]=[False,'unordered_rows','']
        f.loc[3:,['episode_id','generation']]=['1:2','3']
        d=build_cost_dataset(f)
        self.assertEqual(d['audit']['full_rows'],5)
        self.assertEqual(d['audit']['invalid_selected_rows'],1)
        self.assertEqual(d['audit']['eligible_states'],4)
        self.assertEqual(set(d['states'].episode_id),{'1:1','1:2'})
        self.assertFalse(d['audit']['temporal_continuity_qualified'])
        shifted=f.copy();shifted['receipt_time']=shifted.receipt_time-pd.Timedelta(hours=5)
        shifted['decision_us']=shifted.receipt_time.map(lambda t:str(t.value//1000))
        d=build_cost_dataset(shifted)
        self.assertEqual(len(d['states']),0)
        self.assertEqual(d['total_cost_bps_depth'].shape,(0,17))
        self.assertEqual(d['audit']['unselected_rows'],5)

    def test_missing_grid_is_rejected_before_date_or_time_selection(self):
        f=fixture(days=('2026-10-07','2026-10-09'))
        f=f.drop(index=2)
        with self.assertRaises(DataError):
            build_cost_dataset(f,selected_dates=('2026-10-09',))

    def test_clock_raw_quality_and_episode_failures_cannot_be_hidden(self):
        for field in ['clock_qualified','raw_watermarks_match','timing_eligible']:
            f=fixture();f.loc[2,field]=False
            with self.subTest(field=field),self.assertRaises(DataError):build_cost_dataset(f)
        f=fixture();f.loc[2,'quality']='unordered_rows'
        with self.assertRaises(DataError):build_cost_dataset(f)
        f=fixture();f.loc[2,'generation']='2'
        with self.assertRaises(DataError):build_cost_dataset(f)
        f=fixture();f.loc[2,'decision_us']=str(int(f.loc[2,'decision_us'])+1)
        with self.assertRaises(DataError):build_cost_dataset(f)

    def test_ladder_capacity_order_and_stored_geometry_are_checked(self):
        for field,value in [('ask_depth',500.),('bid_depth',500.),('midpoint',100.1),
                            ('spread_bps',100.),('levels',9),('ask_hhi',.9),
                            ('ask_linear_slope_bps',float('nan'))]:
            f=fixture();f.loc[0,field]=value
            with self.subTest(field=field),self.assertRaises(DataError):build_cost_dataset(f)
        for kind in ['missing','order','zero','negative','nondecimal']:
            f=fixture();ladder=json.loads(f.ask_ladder_json.iloc[0])
            if kind=='missing':ladder.pop()
            elif kind=='order':ladder[1][0]='100.5'
            elif kind=='zero':ladder[1][1]='0'
            elif kind=='negative':ladder[1][1]='-1'
            else:ladder[1][1]='NaN'
            f.loc[0,'ask_ladder_json']=json.dumps(ladder)
            with self.subTest(kind=kind),self.assertRaises(DataError):build_cost_dataset(f)

    def test_wrong_source_scope_is_never_a_synthetic_fallback(self):
        for field,value in [('source','mock'),('symbol','AAPL'),('venue','IEX'),('contract_id','999')]:
            f=fixture();f.loc[0,field]=value
            with self.subTest(field=field),self.assertRaises(DataError):build_cost_dataset(f)

    def test_fraction_grid_and_query_bounds(self):
        for grid in [(0,.5,.9),(0,.5,.5,1),(0,False,1),(0,float('nan'),1),(.1,.5,1)]:
            with self.subTest(grid=grid),self.assertRaises(DataError):build_cost_dataset(fixture(),fractions=grid)
        d=build_cost_dataset(fixture())
        D=d['depth'][0]
        F=exact_costs_at_quantities(d,[0],[0,D,D+1])
        self.assertEqual(F[0,0],0.)
        self.assertAlmostEqual(F[0,1],d['total_cost_bps_depth'][0,-1])
        self.assertTrue(np.isnan(F[0,2]))
        matrix=exact_costs_at_quantities(d,[1,3],np.array([[1.,2.],[3.,4.]]))
        self.assertEqual(matrix.shape,(2,2))
        for ids,q in [([True],[1]),([-1],[1]),([99],[1]),([0],[-1]),([0],[True]),([0],[[1],[2]])]:
            with self.subTest(ids=ids,q=q),self.assertRaises(DataError):exact_costs_at_quantities(d,ids,q)


class CostCurvePartitionsTests(unittest.TestCase):
    def states(self):
        days=['2026-10-07','2026-10-09','2026-10-12','2026-10-16',
              '2026-10-20','2026-10-23','2026-10-27','2026-11-09']
        rows=[]
        for i,day in enumerate(days):
            for j in range(11+i):rows.append(dict(day=day,grid_id=day+':'+str(j),
                ask_slope_quantity_bps_per_1000=float(j+i)))
        return pd.DataFrame(rows)

    def test_whole_date_partitions_and_training_only_regimes(self):
        s=self.states();parts=split_dates(s)
        self.assertEqual(tuple(map(len,parts.values())),(4,2,2))
        self.assertLess(max(parts['train']),min(parts['validation']))
        self.assertLess(max(parts['validation']),min(parts['test']))
        c=calibrate_slope_regimes(s,parts['train'])
        future=s.copy();future.loc[~future.day.isin(parts['train']),'ask_slope_quantity_bps_per_1000']=1e6
        self.assertEqual(c,calibrate_slope_regimes(future,parts['train']))
        labels=apply_slope_regimes(future,c)
        self.assertTrue(np.equal(labels[~future.day.isin(parts['train'])],'high').all())
        self.assertEqual(c['train_states'],len(s.loc[s.day.isin(parts['train'])]))
        with self.assertRaises(DataError):split_dates(s.loc[s.day.isin(parts['train'][:2])])
        degenerate=s.copy();degenerate['ask_slope_quantity_bps_per_1000']=1.
        with self.assertRaises(DataError):calibrate_slope_regimes(degenerate,parts['train'])

    def test_training_sample_is_repeatable_whole_state_and_population_weighted(self):
        s=self.states();parts=split_dates(s)
        a=training_sample_indices(s,parts['train'],max_per_day=5)
        b=training_sample_indices(s,parts['train'],max_per_day=5)
        np.testing.assert_array_equal(a['indices'],b['indices'])
        self.assertEqual(len(a['indices']),20)
        self.assertEqual(len(set(a['indices'])),20)
        self.assertTrue(s.iloc[a['indices']].day.isin(parts['train']).all())
        for row in a['audit']:
            self.assertEqual(row['sampled_states'],5)
            self.assertAlmostEqual(row['inverse_probability_weight']*row['sampled_states'],row['population_states'])
        altered=s.copy();altered['ask_slope_quantity_bps_per_1000']=np.arange(len(s))*999
        np.testing.assert_array_equal(a['indices'],training_sample_indices(altered,parts['train'],max_per_day=5)['indices'])
        all_rows=training_sample_indices(s,parts['train'],max_per_day=1000)
        self.assertTrue(np.equal(all_rows['weights'],1.).all())
        with self.assertRaises(DataError):training_sample_indices(s,parts['train'],max_per_day=True)


if __name__=='__main__':unittest.main()
