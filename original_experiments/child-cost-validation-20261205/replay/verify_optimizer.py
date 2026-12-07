
"""Small exhaustive stage-rule checks independent of the optimizer's dynamic recursion."""
from itertools import product
import math
import numpy as np

from run_replays import ORIGINAL, TOUCH

def check_E(u,y,x):
    for i,right in enumerate(u[1:],1):
        if x<=right:
            left = u[i-1]
            w=(x-left)/(right-left)
            return float(y[i-1]*(1-w)+y[i]*w)
    return float(y[-1])

def brute_all(L,E,u,Q,R,cap,dq,terminal,mode,test_risk,test_fee,midpoint):
    B=R-terminal
    choices=[]
    for actions in product(range(0,cap+dq,dq),repeat=len(L)):
        if sum(actions)!=B:
            continue
        r=R
        stages=[]
        for i,q in enumerate(actions):
            before=(Q-r)/Q
            r-=q
            after=(Q-r)/Q
            increment=(check_E(u,E[i],after)-check_E(u,E[i],before) if mode=='parent'
                       else check_E(u,E[i],q/Q))
            stages.append(q*L[i]+Q*increment+test_risk*Q*(r/Q)**2+(test_fee*10000/midpoint if q else 0))
        choices.append((sum(stages),tuple(actions)))
    return min(choices,key=lambda a:(round(a[0],8),tuple(-q for q in a[1])))

def main():
    rng=np.random.default_rng(20261205)
    u=np.linspace(0,1,21)
    checked=0
    differing=0
    for i in range(80):
        quantity=100
        remaining=int(rng.integers(4,20))*5
        cap=int(rng.integers(1,6))*5
        slots=int(rng.integers(1,5))
        terminal=remaining-5*int(rng.integers(1,1+min(cap*slots,remaining)//5))
        L=rng.uniform(0,2,slots)
        E=rng.uniform(.25,3,slots)[:,None]*u**2
        risk=.1 if i%2 else 0
        fee=.01 if i%3 else 0
        chosen=[]
        for mode,opt in [('parent',ORIGINAL),('touch',TOUCH)]:
            exp_cost,exp_path=brute_all(L,E,u,quantity,remaining,cap,5,terminal,mode,risk,fee,770.)
            result=opt(L,E,u,remaining,quantity,cap,5,risk,fee,770.,terminal_remaining=terminal)
            assert result['feasible'], (mode,L,E)
            assert tuple(result['plan'])==exp_path, (mode,result,exp_path)
            assert math.isclose(result['objective'],exp_cost,rel_tol=0,abs_tol=1e-8),mode
            checked+=1
            chosen.append(exp_path)
        differing+=chosen[0]!=chosen[1]
        # Linear E gives exactly the same stage cost for each rule.
        E=rng.uniform(0.25,3,slots)[:,None]*u
        x=ORIGINAL(L,E,u,remaining,quantity,cap,5,risk,fee,770.,terminal_remaining=terminal)
        y=TOUCH(L,E,u,remaining,quantity,cap,5,risk,fee,770.,terminal_remaining=terminal)
        assert x['plan']==y['plan'] and abs(x['objective']-y['objective'])<1e-8
        checked+=1
    assert differing>0
    print(f'{checked} checks passed including {differing} convex-surface plans that differ across the two objectives.')

if __name__=='__main__': main()
