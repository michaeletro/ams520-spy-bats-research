"""Exact reachable-state pruning for the frozen milestone MPC objective.

No model, fill, capacity, physical-surface or numerical guard is removed. States
below a nonnegative terminal residual cannot reach it through purchases. This
standalone implementation leaves every original module and active run intact.
"""
from decimal import Decimal
import numpy as np
from .portfolio_acquisition import _decimal,_number
from .cost_curve_models import _physical
from .python_data import DataError
VERSION='reachable-terminal-state-pruned-vectorized-v1'

def optimize_long_deadline_plan(L,E,u,remaining,quantity,current_cap,quantum=5.,
        risk_bps=0.,fee_per_child=0.,current_midpoint=1.,*,terminal_remaining=0.):
    """Return the same plan/first child as the preserved reference optimizer.

    The declared terminal residual replaces zero; all original stage/tie math
    is retained. Exact local action strings include a fractional final
    residual. All candidates are visited in the original descending action order
    with the original relative1e-9 improvement test and earliest/largest tie break.
    """
    Q=_decimal(quantity,'planner quantity',True);R=_decimal(remaining,'planner remaining')
    cap=_decimal(current_cap,'planner cap');dq=_decimal(quantum,'planner quantum',True)
    risk=_number(risk_bps,'planner risk');fee=_number(fee_per_child,'planner fee')
    mid=_number(current_midpoint,'planner midpoint',True)
    terminal=_decimal(terminal_remaining,'planner terminal remaining')
    L=np.asarray(L,float);E=np.asarray(E,float);u=np.asarray(u,float)
    if (L.ndim!=1 or not 1<=len(L)<=10 or E.shape!=(len(L),len(u))
            or not np.isfinite(L).all() or np.any(L<=-10000) or R>Q
            or terminal>R or dq>Q or Q/dq>200 or len(u)<3 or u[0]!=0 or u[-1]!=1 or np.any(np.diff(u)<=0)):
        raise DataError('Invalid finite-grid purchasing problem')
    _physical(E,u,np.zeros(len(L)))
    if R==0:
        return dict(feasible=True,quantity=0.,quantity_exact='0',plan=[0.]*len(L),
            plan_exact=['0']*len(L),objective=0.,reason='target_already_acquired')
    residuals=[R-k*dq for k in range(int(R//dq)+1) if R-k*dq>0]+[Decimal(0)]
    states=sorted(set(residuals));indices={r:i for i,r in enumerate(states)}
    if terminal not in indices:raise DataError('Terminal residual is outside original quantity lattice')
    # Purchases are nonnegative. A state below the terminal cannot ever return
    # to it; removing it leaves every feasible edge and tie order unchanged.
    states=[r for r in states if r>=terminal];indices={r:i for i,r in enumerate(states)}
    if terminal==R:
        risk_after=risk*float(Q)*float(R/Q)**2
        value=0.
        for _ in range(len(L)):
            value=((0.+0.)+risk_after+0.)+value
        return dict(feasible=True,quantity=0.,quantity_exact='0',plan=[0.]*len(L),
            plan_exact=['0']*len(L),objective=float(value),reason='causal_finite_grid_optimum')
    # Keep local Decimal representations rather than normalizing equivalent
    # numeric actions through a global key (plan_exact is part of the contract).
    edges=[];groups={};left=np.empty(len(states));risk_by_after=np.empty(len(states))
    for i,r in enumerate(states):
        left[i]=float((Q-r)/Q)
        risk_by_after[i]=risk*float(Q)*float(r/Q)**2
        options=[Decimal(0)]+[k*dq for k in range(1,int(min(cap,r)//dq)+1)]
        if r<=cap and r>0:options.append(r)
        for q in sorted(set(options),reverse=True):
            after=r-q
            if after not in indices:continue
            edge=len(edges);edges.append((i,indices[after],q,float((Q-r+q)/Q)))
            groups.setdefault(q,[]).append(edge)
    row=np.asarray([e[0] for e in edges],dtype=np.int64)
    after=np.asarray([e[1] for e in edges],dtype=np.int64)
    q_float=np.asarray([float(e[2]) for e in edges])
    right=np.asarray([e[3] for e in edges])
    fees=np.asarray([fee*10000/mid if e[2]>0 else 0. for e in edges])
    ordered_groups=[np.asarray(groups[q],dtype=np.int64) for q in sorted(groups,reverse=True)]
    count=len(states);values=np.zeros(count);valid=np.zeros(count,dtype=bool);valid[indices[terminal]]=True
    choices=[None]*len(L)
    for h in range(len(L)-1,-1,-1):
        best=np.zeros(count);initialized=np.zeros(count,dtype=bool);choice=np.full(count,-1,dtype=np.int64)
        # The original scalar expression is left associative in this same order.
        # Python-computed risk and fee terms above retain its scalar rounding.
        with np.errstate(over='ignore',invalid='ignore'):
            increment=float(Q)*(np.interp(right,u,E[h])-np.interp(left,u,E[h])[row])
            stage=q_float*L[h]+increment+risk_by_after[after]+fees
            costs=stage+values[after]
            for group in ordered_groups:
                candidates=group[valid[after[group]]]
                if not len(candidates):continue
                rr=row[candidates];cost=costs[candidates]
                tolerance=1e-9*(1+np.abs(cost)+np.abs(best[rr]))
                improve=(~initialized[rr])|(cost<best[rr]-tolerance)
                changed=rr[improve]
                best[changed]=cost[improve];choice[changed]=candidates[improve];initialized[changed]=True
        values,valid=best,initialized;choices[h]=choice
    initial=indices.get(R)
    if initial is None or not valid[initial]:
        q=min(cap,R)
        return dict(feasible=False,quantity=float(q),quantity_exact=str(q),plan=[],plan_exact=[],
            objective=np.nan,reason='finite_grid_infeasible_common_fastest_recovery')
    node=initial;plan=[]
    for h in range(len(L)):
        edge=int(choices[h][node])
        if edge<0:raise DataError('Vectorized purchasing path did not reconcile')
        plan.append(edges[edge][2]);node=edges[edge][1]
    return dict(feasible=True,quantity=float(plan[0]),quantity_exact=str(plan[0]),
        plan=[float(q) for q in plan],plan_exact=[str(q) for q in plan],
        objective=float(values[initial]),reason='causal_finite_grid_optimum')
