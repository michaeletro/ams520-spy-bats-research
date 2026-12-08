"""Synthetic independent planner audit; does not load source data or run replay."""
from decimal import Decimal as D
from pathlib import Path
import itertools
import json
import math
import sys

import numpy as np

ROOT=Path('/home/michperez/projects/Derivative_Trading_Strategy')
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools'),str(Path(__file__).parent)]
import replay as r


def objective(plan,L,E,u,R,Q,alpha,rho,inherited=None):
    """Explicit scalar prior-child convolution, independently of matrix code."""
    inherited=np.zeros(len(plan)) if inherited is None else inherited
    bought=float(Q)-float(R);cost=0.
    for h,q in enumerate(plan):
        raw=q*L[h]+float(Q)*(np.interp((bought+q)/float(Q),u,E[h])-np.interp(bought/float(Q),u,E[h]))
        premium=inherited[h]+sum(alpha*float(plan[j])*rho**(h-j) for j in range(h))
        cost+=raw+premium*(q+raw/10000)
        bought+=q
    return cost


def feasible_exact(plan,R,terminal,cap,quantum=D(5)):
    remaining=D(R)
    for q in plan:
        q=D(q)
        assert 0<=q<=min(D(cap),remaining),(plan,cap,q)
        # The original DP only permits a non-grid action as exact final fill.
        assert q%quantum==0 or q==remaining,(plan,remaining,q)
        remaining-=q
    assert remaining==D(terminal),(plan,remaining,terminal)


def main():
    rng=np.random.default_rng(20261207);u=np.linspace(0,1,21)
    ladder=[(D('100.01')+D(i)/100,D(100)) for i in range(10)]
    checks=0;changed=0;local_gaps=[]
    for case in range(160):
        H=int(rng.integers(2,7));Q=D('100');R=D(str(rng.choice([10.,15.,17.3,20.,22.7])))
        terminal=D(0) if case%2 else R-D(5)*int(rng.integers(1,min(3,int(R//5))+1))
        cap=D(str(rng.choice([10.,12.5,15.,25.])))
        L=rng.normal(1.,1.,H);E=rng.uniform(0.,2.,(H,1))*u[None,:]**2
        zero=r.Pressure(0.,30.)
        actual=zero.plan(L,E,u,R,Q,cap,5.,0.,0.,100.,terminal_remaining=terminal,native_now=1000000000,observed_asks=ladder)
        reference=r.engine.optimize_long_deadline_plan(L,E,u,R,Q,cap,5.,0.,0.,100.,terminal_remaining=terminal)
        assert actual==reference,('zero_parity',case)
        if not reference['feasible']:continue
        feasible_exact(reference['plan_exact'],R,terminal,cap)
        p=r.Pressure(10.,30.,level=3.,last_ns=0)
        result=p.plan(L,E,u,R,Q,cap,5.,0.,0.,100.,terminal_remaining=terminal,native_now=1000000000,observed_asks=ladder)
        feasible_exact(result['plan_exact'],R,terminal,cap)
        rho=math.exp2(-1/30);inherited=p.at(1000000000)*rho**np.arange(1,H+1)
        alpha=10.*100/300
        initial=objective(reference['plan'],L,E,u,R,Q,alpha,rho,inherited)
        final=objective(result['plan'],L,E,u,R,Q,alpha,rho,inherited)
        # The real seed includes inherited pressure; compare against that seed.
        shifted=r.engine.optimize_long_deadline_plan(L*(1+inherited/10000)+inherited,E*(1+inherited[:,None]/10000),u,
            R,Q,cap,5.,0.,0.,100.,terminal_remaining=terminal)
        seeded=objective(shifted['plan'],L,E,u,R,Q,alpha,rho,inherited)
        assert final<=seeded+1e-7,('nonimprovement',case,final,seeded)
        if result['reason']=='causal_pressure_pair_exchange':
            assert math.isclose(result['objective'],final,rel_tol=1e-10,abs_tol=1e-8),('reported_objective',case)
            changed+=1
        checks+=1
    edge_cases=0
    for residual in ('19.999999999999','20.000000000001','24.999999999999',
                     '25.000000000001','14.999999999999','15.000000000001'):
        for half_life in (1.,5.,30.):
            H=6;L=np.repeat(1.,H);E=np.zeros((H,len(u)))
            result=r.Pressure(100.,half_life).plan(L,E,u,D(residual),D(100),D(10),5.,0.,0.,100.,
                terminal_remaining=D(0),native_now=0,observed_asks=ladder)
            feasible_exact(result['plan_exact'],D(residual),0,D(10))
            edge_cases+=1
    # A zero-diagonal lagged kernel favours separated children when caps force
    # at least two buys; this tests real response rather than vacuous flat trees.
    H=6;L=np.repeat(1.,H);E=np.zeros((H,len(u)));Q=R=D(10);cap=D(5)
    p=r.Pressure(100.,30.)
    seed=r.engine.optimize_long_deadline_plan(L,E,u,R,Q,cap,5.,0.,0.,100.,terminal_remaining=D(0))
    dynamic=p.plan(L,E,u,R,Q,cap,5.,0.,0.,100.,terminal_remaining=D(0),native_now=0,observed_asks=ladder)
    assert seed['plan']!=dynamic['plan'],('no_synthetic_response',seed,dynamic)
    feasible_exact(dynamic['plan_exact'],R,0,cap)
    assert objective(dynamic['plan'],L,E,u,R,Q,100*100/300,math.exp2(-1/30))<objective(seed['plan'],L,E,u,R,Q,100*100/300,math.exp2(-1/30))
    print(json.dumps(dict(status='PASS',random_feasible_cases=checks,changed_cases=changed,
        zero_parity_cases=160,near_lot_exact_residual_cases=edge_cases,
        synthetic_seed=seed['plan'],synthetic_pressure_plan=dynamic['plan'],
        scope='Synthetic only; finite local search, not global optimum or empirical execution evidence'),sort_keys=True))


if __name__=='__main__':main()
