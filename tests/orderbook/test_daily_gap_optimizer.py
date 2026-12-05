"""Reference parity/performance fixtures, without empirical policy evaluation."""
from decimal import Decimal,localcontext
from pathlib import Path
import sys
import unittest
from unittest import mock
import json
import pandas as pd

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.portfolio_acquisition import optimize_purchase_plan
from orderbook.daily_gap_optimizer import optimize_purchase_plan_vectorized


def curve(rng,h=10,m=21,scale=1.):
    u=np.linspace(0.,1.,m)
    marginal=np.sort(rng.uniform(0.,scale,(h,m-1)),axis=1)
    E=np.column_stack([np.zeros(h),np.cumsum(marginal*np.diff(u),axis=1)])
    return rng.uniform(-.1,.3,h),E,u


class DailyGapOptimizerTests(unittest.TestCase):
    def compare(self,*args,**kwargs):
        old=optimize_purchase_plan(*args,**kwargs)
        new=optimize_purchase_plan_vectorized(*args,**kwargs)
        self.assertEqual(set(old),set(new))
        for key in old:
            if key=='objective' and np.isnan(old[key]):self.assertTrue(np.isnan(new[key]))
            else:self.assertEqual(old[key],new[key],key)
        return new

    def test_random_convex_surfaces_exact_plan_strings_and_objectives(self):
        rng=np.random.default_rng(20261115)
        for case in range(220):
            Q=float(rng.choice([100,150,200,225,250]));R=Decimal(str(Q))
            if case%3:R-=Decimal(str(rng.integers(0,int(Q*10))/10))
            cap=Decimal(str(rng.choice([0.,5.,10.,24.3,25.,30.,100.])))
            L,E,u=curve(rng,h=int(rng.choice([1,2,5,10,15])),scale=float(rng.choice([0.,.01,1.,100.])))
            with self.subTest(case=case):
                self.compare(L,E,u,R,Q,cap,risk_bps=float(rng.choice([0.,.1,1.])),
                    fee_per_child=float(rng.choice([0.,.01,.3])),current_midpoint=float(rng.uniform(50,1000)))

    def test_exact_descending_tie_break_and_tolerance_boundaries(self):
        u=np.linspace(0,1,21);E=np.zeros((2,21))
        boundary=1e-9/(1-1e-9)/10
        probes=[0.,1e-14,1e-8,-1e-8,boundary]
        x=boundary
        for _ in range(8):x=np.nextafter(x,np.inf);probes.append(x)
        x=boundary
        for _ in range(8):x=np.nextafter(x,-np.inf);probes.append(x)
        for value in probes:
            with self.subTest(value=value):
                self.compare(np.array([value,0.]),E,u,10.,10.,10.)
        result=self.compare([0.,0.],E,u,10.,10.,10.)
        self.assertEqual(result['plan_exact'],['10.0','0'])

    def test_fractional_remaining_caps_quanta_and_decimal_spellings(self):
        rng=np.random.default_rng(3)
        cases=[('100.000','83.700','24.300','5.000'),
               ('200.0','175.7','25.0','5.0'),
               ('10.5','7.2','1.3','.3'),
               ('100','25.7','5','5'),
               ('100.00','0.123456789012345678901234567890','24.3','5')]
        for precision in (28,384):
            with localcontext() as arithmetic:
                arithmetic.prec=precision
                for Q,R,cap,dq in cases:
                    L,E,u=curve(rng)
                    with self.subTest(precision=precision,Q=Q,R=R):
                        self.compare(L,E,u,Decimal(R),Decimal(Q),Decimal(cap),Decimal(dq),
                            risk_bps=.1,fee_per_child=.01,current_midpoint=100.)

    def test_already_acquired_and_infeasible_recovery_exact_contract(self):
        u=np.linspace(0,1,21);E=np.zeros((10,21));L=np.zeros(10)
        self.assertEqual(self.compare(L,E,u,0.,100.,25.)['reason'],'target_already_acquired')
        result=self.compare(L[:1],E[:1],u,100.,100.,24.3)
        self.assertFalse(result['feasible']);self.assertEqual(result['quantity_exact'],'24.3')
        result=self.compare(L,E,u,100.,100.,0.)
        self.assertFalse(result['feasible']);self.assertEqual(result['quantity'],0.)

    def test_original_input_guards_and_exception_classes_match(self):
        L=np.zeros(3);E=np.zeros((3,21));u=np.linspace(0,1,21)
        args=(L,E,u,100.,100.,25.)
        variants=[((),dict(remaining=True)),((),dict(remaining=101.)),((),dict(quantum=101.)),
            (([np.nan]*3,E,u,100.,100.,25.),{}),
            (([-10000.]*3,E,u,100.,100.,25.),{}),
            ((L,E[:2],u,100.,100.,25.),{}),
            ((L,E,np.zeros(21),100.,100.,25.),{}),
            ((L,np.ones((3,21)),u,100.,100.,25.),{})]
        for positional,options in variants:
            if not positional:
                names=['L','E','u','remaining','quantity','current_cap'];kw=dict(zip(names,args));kw.update(options)
                call=lambda function:function(**kw)
            else:call=lambda function:function(*positional,**options)
            old_error=new_error=None
            try:call(optimize_purchase_plan)
            except Exception as error:old_error=type(error)
            try:call(optimize_purchase_plan_vectorized)
            except Exception as error:new_error=type(error)
            self.assertIsNotNone(old_error);self.assertEqual(old_error,new_error)

    def test_inputs_not_mutated_and_noncontiguous_readonly_surfaces_work(self):
        rng=np.random.default_rng(4);L,E,u=curve(rng,h=20)
        L=L[::2];E=E[::2];before=[x.copy() for x in (L,E,u)]
        for x in (L,E,u):x.flags.writeable=False
        self.compare(L,E,u,200.,200.,25.,risk_bps=.1,fee_per_child=.01,current_midpoint=100.)
        for actual,expected in zip((L,E,u),before):np.testing.assert_array_equal(actual,expected)

    def test_full_gap_simulator_exact_reference_optimizer_outcome_parity(self):
        # Patch only the NEW simulator dependency for the reference run; the old
        # optimizer module/source and all historical workflows remain untouched.
        sys.path.insert(0,str(ROOT/'tests/orderbook'))
        from test_daily_gap_purchasing import fixture,invalid,provider
        import orderbook.daily_gap_purchasing as simulation
        from orderbook.portfolio_acquisition import AcquisitionConfig
        variants=[fixture(),fixture(n=6),fixture(),fixture(best_size='30'),fixture()]
        invalid(variants[2],1);invalid(variants[3],2)
        for row in variants[4][1:]:
            row['ask_ladder_json']=json.dumps([[str(Decimal('100.01')+Decimal('.01')*i),'43.3'] for i in range(10)])
        for case,rows in enumerate(variants):
            for policy in ('current_book_persistence','power_no_slopes','flex_slope_changes'):
                for risk,fee in ((0.,0.),(.1,.01),(1.,.01)):
                    options=dict(config=AcquisitionConfig(quantity=200.),forecast_provider=provider,
                                 risk_bps=risk,fee_per_child=fee,track='discrete_snapshot')
                    actual=simulation.simulate_gap_program(rows,policy,**options)
                    with mock.patch.object(simulation,'optimize_purchase_plan',optimize_purchase_plan):
                        expected=simulation.simulate_gap_program(rows,policy,**options)
                    for table in ('outcome','decisions','fills','cancellations'):
                        left=pd.DataFrame([actual[table]]) if table=='outcome' else pd.DataFrame(actual[table])
                        right=pd.DataFrame([expected[table]]) if table=='outcome' else pd.DataFrame(expected[table])
                        with self.subTest(case=case,policy=policy,risk=risk,fee=fee,table=table):
                            pd.testing.assert_frame_equal(left,right,check_exact=True)

    def test_short_closed_loop_purchase_states_and_cash_match(self):
        # An original causal replanning state evolves after a delayed child.
        # Identical pure actions must yield identical target/cash trajectories.
        rng=np.random.default_rng(7)
        for seed in range(8):
            remain_old=remain_new=Decimal('200');cash_old=cash_new=Decimal('20500')
            for t in range(10):
                if remain_old==0:break
                h=10-t;L,E,u=curve(rng,h=h,scale=.3)
                cap=Decimal('24.3') if (seed+t)%3==0 else Decimal('25')
                a=optimize_purchase_plan(L,E,u,remain_old,200.,cap,risk_bps=.1,fee_per_child=.01,current_midpoint=100.)
                b=optimize_purchase_plan_vectorized(L,E,u,remain_new,200.,cap,risk_bps=.1,fee_per_child=.01,current_midpoint=100.)
                qa=Decimal(a['quantity_exact']);qb=Decimal(b['quantity_exact'])
                self.assertEqual(qa,qb);self.assertEqual(a['plan_exact'],b['plan_exact'])
                # Deterministic late quote and partial capacity, independent of forecasts.
                fill_cap=Decimal('21.7') if (seed+t)%4==0 else Decimal('25')
                price=Decimal('100.01')+Decimal(t)/Decimal(1000)
                qa=min(qa,fill_cap,remain_old);qb=min(qb,fill_cap,remain_new)
                remain_old-=qa;remain_new-=qb;cash_old-=qa*price;cash_new-=qb*price
                if qa:cash_old-=Decimal('.01')
                if qb:cash_new-=Decimal('.01')
                self.assertEqual(remain_old,remain_new);self.assertEqual(cash_old,cash_new)


if __name__=='__main__':unittest.main()
