"""Long native deadlines with sealed ten-second forecasts and strict local fills.

New predeclared absolute-clock milestone controller. Original studies and their
validators remain unchanged; no broker or database interface is used here.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_HALF_EVEN
from fractions import Fraction
from functools import wraps
import math,json
import numpy as np
import pandas as pd
from .python_data import DataError
from .cost_curve_models import _physical
from .portfolio_acquisition import (AcquisitionConfig,AcquisitionModelConfig,
    VisibleLiquidityLedger,_consume_exact,parse_ask_ladder,_decimal,_number)
from .zero_price_purchasing import POLICIES,FEATURE_ARMS,current_surface,_validate_config
from .daily_gap_purchasing import (_true,_exact,_context,_point,_capacity,
    _forecast,_decimal_precision,CONTEXT,FATAL,TARGETS,LEARNED,NS)
VERSION='long-deadline-short-forecast-purchasing-v1'
PLANNER_CONTRACT='absolute_clock_milestone_bounded_MPC'
DEADLINES=(10,30,60,120)

def _guard_long_precision(*values):
    """Refuse an arithmetic envelope that cannot be exact in1024 digits.

    Children/division results are finite384-digit decimals. Addition/subtraction
    require the complete exponent span;24 guard digits cover all<=121-row sums.
    Products are separately bounded before multiplication. This is a fail-closed
    numerical assertion, never an epsilon completion or price/quantity clipping.
    """
    numbers=[v for v in values if v!=0]
    if any(not isinstance(v,Decimal) or not v.is_finite() for v in numbers):
        raise DataError('Long-deadline financial operands must be finite Decimal')
    if numbers and (max(v.adjusted() for v in numbers)-min(v.as_tuple().exponent for v in numbers)+1>1000
            or max(len(v.as_tuple().digits) for v in numbers)>1000):
        raise DataError('Long-deadline finite bookkeeping exceeds its exact precision budget')


def _guarded_product(a,b):
    _guard_long_precision(a,b)
    if len(a.as_tuple().digits)+len(b.as_tuple().digits)>1000:
        raise DataError('Long-deadline product exceeds its exact precision budget')
    return a*b


def _long_decimal_precision(function):
    @wraps(function)
    def wrapped(rows,policy,config=None,**kwargs):
        operational=(config or LongDeadlineConfig()).validate()
        with localcontext() as arithmetic:
            arithmetic.prec=384 if operational.deadline_seconds==10 else 1024
            return function(rows,policy,operational,**kwargs)
    return wrapped


def _paced_quantity(remaining,slots,T):
    if T==10:return remaining/Decimal(slots)
    _guard_long_precision(remaining)
    if slots==1:return remaining
    with localcontext() as division:
        division.prec=384;division.rounding=ROUND_HALF_EVEN
        return remaining/Decimal(slots)


def _consume_long_finite(ledger,quantity,cash_available,fee,adverse_bps):
    """Original consumption rule with bounded division and guarded finite sums."""
    desired=_decimal(quantity,'exact child',True);fee=_decimal(fee,'exact fee')
    multiplier=Decimal(1)+_decimal(adverse_bps,'exact adverse')/Decimal(10000)
    _guard_long_precision(desired,fee,multiplier,cash_available)
    cash=max(Decimal(0),cash_available-fee);remain=desired;notional=Decimal(0);filled=Decimal(0);used=[]
    for price,size in ledger.visible():
        _guard_long_precision(price,size,ledger.available[price],remain,notional,cash,filled)
        effective=_guarded_product(price,multiplier)
        with localcontext() as division:
            division.prec=384;division.rounding=ROUND_FLOOR
            affordable=max(Decimal(0),(cash-notional)/effective)
        take=min(remain,size,affordable)
        if take<=0:break
        product=_guarded_product(take,effective)
        _guard_long_precision(ledger.available[price],take,filled,remain,notional,product)
        ledger.available[price]-=take;filled+=take;remain-=take;notional+=product
        used.append([str(price),str(take)])
        if remain==0:break
    charged=fee if filled>0 else Decimal(0)
    _guard_long_precision(notional,charged)
    return dict(quantity=filled,notional=notional,fee=charged,total_cash=notional+charged,levels=used)


@dataclass(frozen=True)
class LongDeadlineConfig:
    quantity:float=200.
    deadline_seconds:int=60
    def validate(self):
        if type(self.deadline_seconds) is not int or self.deadline_seconds not in DEADLINES:
            raise DataError('Use a declared long-deadline purchasing window')
        if self.quantity not in TARGETS:raise DataError('Use an original declared target')
        _validate_config(AcquisitionConfig(quantity=self.quantity),AcquisitionModelConfig())
        return self
    def acquisition_config(self):
        self.validate()
        return AcquisitionConfig(quantity=self.quantity)


def milestone_tranche(remaining,quantity,elapsed_ns,deadline_seconds,quantum=5.):
    """Exact rational milestone; B is on the residual-minus-quantum lattice."""
    R=_decimal(remaining,'milestone remaining');Q=_decimal(quantity,'milestone quantity',True)
    dq=_decimal(quantum,'milestone quantum',True)
    if (type(deadline_seconds) is not int or deadline_seconds not in DEADLINES or
        type(elapsed_ns) is not int or elapsed_ns<0 or elapsed_ns>=deadline_seconds*NS or elapsed_ns%NS or R>Q):
        raise DataError('Milestone requires original integral native elapsed slots')
    slots=(deadline_seconds*NS-elapsed_ns)//NS;H=min(10,slots)
    target=Fraction(Q)*Fraction(elapsed_ns+H*NS,deadline_seconds*NS)
    needed=max(Fraction(0),target-Fraction(Q-R));ratio=needed/Fraction(dq)
    steps=-(-ratio.numerator//ratio.denominator)
    B=min(R,dq*steps)
    return dict(planning_horizon_seconds=H,remaining_slots=slots,
        native_elapsed_ns=str(elapsed_ns),milestone_target_exact=str(target),
        milestone_target_numerator=str(target.numerator),milestone_target_denominator=str(target.denominator),
        planned_tranche_quantity_exact=str(B),terminal_remaining_quantity_exact=str(R-B),
        bounded_model_horizon_seconds=H)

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


def build_long_deadline_program_cohort(daily_frames,*,quantity=250.,max_programs_per_day=200,anchor_deadline_seconds=120):
    """Per-capture original-row anchors; no future completion/cost selection.

    Reserve the full frozen120-second obligation, including partial observed capture
    tails. Merge candidates stably by exact wall time, audit interleaved-capture
    overlaps, then cap accepted candidates by fixed chronological index strata.
    """
    if type(anchor_deadline_seconds) is not int or anchor_deadline_seconds!=120:
        raise DataError('The shared cohort must reserve the frozen120-second obligation')
    reserve=anchor_deadline_seconds+1
    if quantity not in TARGETS or type(max_programs_per_day) is not int or not 1<=max_programs_per_day<=200:
        raise DataError('Choose the declared shared-capacity target and cap at most200')
    if not isinstance(daily_frames,dict):raise DataError('Require preserved per-date snapshot matrices')
    candidates=[];selected_programs=[];all_programs=[]
    for day,frame in sorted(daily_frames.items()):
        if not isinstance(frame,pd.DataFrame):raise DataError('Daily rows must be a DataFrame')
        source_candidates=[]
        for sid,group in frame.groupby('session_id',sort=False):
            rows=group.to_dict('records');index=0;earliest_next_ns=None
            while index<len(rows):
                row=rows[index];now=_exact(row['decision_ns'],'decision_ns')
                if (earliest_next_ns is not None and now<earliest_next_ns) or not _capacity(row,quantity):
                    index+=1;continue
                window=rows[index:index+reserve];wall=_exact(row['decision_us'],'decision_us')
                end_ns=now+anchor_deadline_seconds*NS
                observed_end=max(int(r['decision_us']) for r in window if int(r['decision_ns'])<=end_ns)
                entry=dict(day=day,anchor_deadline_seconds=anchor_deadline_seconds,source_session_id=str(sid),source_candidate_index=len(source_candidates),
                    start_row_index=index,reserved_original_rows=len(window),start_grid_id=row['grid_id'],
                    start_us=row['decision_us'],start_ns=row['decision_ns'],
                    nominal_wall_deadline_us=str(wall+anchor_deadline_seconds*1_000_000),deadline_ns=str(end_ns),
                    obligation_wall_interval_end_us=str(max(wall+anchor_deadline_seconds*1_000_000,observed_end)),
                    last_reserved_grid_id=window[-1]['grid_id'],last_reserved_us=window[-1]['decision_us'],
                    shared_current_capacity_quantity=float(quantity),partial_observed_tail=len(window)<reserve)
                source_candidates.append((entry,window));earliest_next_ns=now+reserve*NS;index+=reserve
        source_candidates.sort(key=lambda pair:int(pair[0]['start_us']))
        accepted=[];previous_end=None
        for entry,window in source_candidates:
            wall=int(entry['start_us']);eligible=previous_end is None or wall>previous_end
            entry.update(eligible_nonoverlap=eligible,candidate_index=len(accepted) if eligible else -1,
                program_id=day+':candidate-'+str(len(accepted)) if eligible else day+':overlap-excluded-'+str(entry['source_candidate_index']))
            if eligible:
                accepted.append((entry,window));previous_end=int(entry['obligation_wall_interval_end_us'])
        count=len(accepted)
        chosen=set(range(count)) if count<=max_programs_per_day else {
            int(math.floor((j+.5)*count/max_programs_per_day)) for j in range(max_programs_per_day)}
        for entry,window in source_candidates:
            selected=entry['eligible_nonoverlap'] and entry['candidate_index'] in chosen
            entry.update(candidate_count_for_day=count,selected=selected,
                selection_reason='interleaved_capture_obligation_overlap' if not entry['eligible_nonoverlap'] else
                    'all_candidates_below_cap' if count<=max_programs_per_day else
                    'deterministic_equal_index_stratum_midpoint' if selected else 'outside_fixed_index_stratum_midpoints')
            candidates.append(entry)
            if entry['eligible_nonoverlap']:
                program=dict(metadata=entry.copy(),rows=window);all_programs.append(program)
                if selected:selected_programs.append(program)
    columns=['day','anchor_deadline_seconds','source_session_id','source_candidate_index','start_row_index','reserved_original_rows',
        'start_grid_id','start_us','start_ns','nominal_wall_deadline_us','deadline_ns',
        'obligation_wall_interval_end_us','last_reserved_grid_id','last_reserved_us',
        'shared_current_capacity_quantity','partial_observed_tail','eligible_nonoverlap','candidate_index',
        'program_id','candidate_count_for_day','selected','selection_reason']
    return dict(programs=selected_programs,all_programs=all_programs,candidates=pd.DataFrame(candidates,columns=columns),
        parameters=dict(version=VERSION,shared_current_capacity_quantity=quantity,
            max_programs_per_day=max_programs_per_day,reserved_original_rows=reserve,anchor_deadline_seconds=anchor_deadline_seconds,
            future_quality_or_completion_used_for_selection=False,partial_tails_retained=True,
            cap_method='floor((j+0.5)*N/cap), chronological accepted candidate indices'))



def _long_areas(fills,Q,start_ns,deadline):
    with localcontext() as arithmetic:
        arithmetic.prec=1024
        area=squared=held=Decimal(0);residual=Q;previous=start_ns
        for fill in fills:
            elapsed=Decimal(int(fill['fill_ns'])-previous)/Decimal(NS)
            area+=residual*elapsed;squared+=residual*residual*elapsed;held+=(Q-residual)*elapsed
            residual-=Decimal(fill['filled_quantity_exact']);previous=int(fill['fill_ns'])
        elapsed=Decimal(deadline-previous)/Decimal(NS)
        area+=residual*elapsed;squared+=residual*residual*elapsed;held+=(Q-residual)*elapsed
        if area+held!=Q*Decimal(deadline-start_ns)/Decimal(NS):raise DataError('Known inventory exposure does not reconcile through gaps')
        return area,squared,held


@_long_decimal_precision
def simulate_long_deadline_program(rows,policy,config=None,*,track='strict_history',
        forecast_provider=None,program_id='1',risk_bps=0.,fee_per_child=0.,partition='long_deadline_operational_all_started'):
    """Return outcome,decisions,fills,cancellations from current-only actions.

    ``forecast_provider(current_row, *, track, quantity)`` supplies a common six-arm
    forecast or an explicit unavailable response; only h<=10 are used. No future rows are supplied.
    Native elapsed time owns the exact deadline in the original qualified capture;
    nominal wall +T seconds is disclosed without rounding away permitted wall jitter.
    """
    operational=(config or LongDeadlineConfig()).validate()
    cfg=operational.acquisition_config();T=operational.deadline_seconds
    if cfg.quantity not in TARGETS or policy not in POLICIES or track not in ('strict_history','discrete_snapshot'):
        raise DataError('Unknown gap-aware target, policy or track')
    if risk_bps not in cfg.risk_bps or fee_per_child not in cfg.fee_scenarios:
        raise DataError('Use original declared risk/fee scenarios')
    if not isinstance(rows,list) or not 1<=len(rows)<=121 or not _capacity(rows[0],cfg.quantity):
        raise DataError('Require a current-qualified full-target start and at most121 original reserved rows')
    start=rows[0];context=_context(start)
    if any(not str(start.get(k,'')) for k in CONTEXT):raise DataError('Program source context is incomplete')
    start_ns=_exact(start['decision_ns'],'decision_ns');start_us=_exact(start['decision_us'],'decision_us')
    deadline=start_ns+T*NS;Q=Decimal(str(cfg.quantity));remaining=Q
    arrival=Decimal(str(start['midpoint']));budget=Q*arrival*(Decimal(1)+Decimal(str(cfg.budget_buffer_bps))/Decimal(10000))
    if not arrival.is_finite() or arrival<=0:raise DataError('Arrival midpoint must be positive and finite')
    spent=principal=fees=Decimal(0);ledger=VisibleLiquidityLedger();pending=None
    fills=[];decisions=[];cancellations=[];counts=Counter();pieces={k:Decimal(0) for k in ('timing','spread','walking','adverse','fees')}
    terminal=None;halt_reason='';last_ns=None;last_wall=None;last_observed_us=start_us;information_start_us=start_us
    common=dict(program_id=str(program_id),partition=partition,track=track,policy=policy,
                day=start['day'],deadline_seconds=T,forecast_seconds=10,history_seconds=10,planner_contract=PLANNER_CONTRACT,arithmetic_policy='legacy384_decimal' if T==10 else 'finite_child384_division_guard1024',target_quantity=float(Q),risk_bps=float(risk_bps),fee_per_child=float(fee_per_child))
    def cancel(reason,row=None):
        nonlocal pending
        if pending is None:return
        cancellations.append(dict(common,decision_grid_id=pending['grid_id'],
            decision_ns=str(pending['decision_ns']),required_fill_ns=str(pending['due_ns']),
            detected_grid_id=row.get('grid_id','') if row is not None else '',
            detected_ns=str(row.get('decision_ns','')) if row is not None else '',
            cancelled_quantity_exact=str(pending['quantity']),cancelled_quantity=float(pending['quantity']),
            reason=reason,fill_inferred=False))
        counts['cancel_'+reason]+=1;pending=None
    for row in rows:
        # A shared120s reservation must not expose a short-T policy to later point data.
        if _exact(row['decision_ns'],'decision_ns')>deadline:
            cancel('deadline_elapsed_before_next_observation',row);break
        if _context(row)!=context:
            halt_reason='recording_run_epoch_or_instrument_context_changed';cancel(halt_reason,row);break
        if not all(_true(row.get(k)) for k in ('clock_qualified','raw_watermarks_match','timing_eligible')):
            raise DataError('Whole-source clock/raw qualification cannot be bypassed')
        now=_exact(row['decision_ns'],'decision_ns');wall=_exact(row['decision_us'],'decision_us')
        if last_ns is not None and (now<=last_ns or wall<=last_wall):raise DataError('Original program clocks reverse or repeat')
        last_ns,last_wall,last_observed_us=now,wall,wall
        if now>deadline:cancel('deadline_elapsed_before_next_observation',row);break
        if row.get('quality') in FATAL:
            halt_reason='source_structural_or_terminal_'+str(row['quality']);cancel(halt_reason,row);break
        valid=_point(row)
        if pending is not None:
            reason=None
            if not valid:reason='invalid_observed_snapshot'
            elif str(row.get('generation'))!=pending['generation']:reason='native_quality_generation_changed'
            elif str(row.get('epoch'))!=pending['epoch']:reason='native_epoch_changed'
            elif str(row.get('episode_id'))!=pending['episode_id']:reason='original_strict_episode_changed'
            elif now!=pending['due_ns']:reason='required_latency_observation_missing'
            elif not (_true(row.get('source_continuous_from_previous_row'))
                and row.get('source_previous_grid_id')==pending['grid_id']):reason='original_strict_edge_unavailable'
            if reason:cancel(reason,row)
        if not valid:
            counts['unusable_observed_rows']+=1
            continue
        if T>10:
            parsed=parse_ask_ladder(row['ask_ladder_json'])
            _guard_long_precision(remaining,spent,principal,fees,arrival,budget,
                *(v for pair in parsed for v in pair),*ledger.available.values(),*ledger.observed.values())
        ledger.update(row['ask_ladder_json'])
        if pending is not None:
            cap=min(remaining,Decimal(str(cfg.max_child_quantity)),ledger.observed_depth()*Decimal(str(cfg.max_depth_fraction)),ledger.available_depth(),pending['quantity'])
            fill=(_consume_exact if T==10 else _consume_long_finite)(ledger,cap,budget-spent,fee_per_child,cfg.adverse_bps) if cap>0 else dict(quantity=Decimal(0),notional=Decimal(0),fee=Decimal(0),total_cash=Decimal(0),levels=[])
            filled=fill['quantity'];base=sum((Decimal(p)*Decimal(q) for p,q in fill['levels']),Decimal(0));mid=Decimal(str(row['midpoint']));best=parse_ask_ladder(row['ask_ladder_json'])[0][0]
            component=dict(timing=filled*(mid-arrival),spread=filled*(best-mid),walking=base-filled*best,
                adverse=fill['notional']-base,fees=fill['fee'])
            for name,value in component.items():pieces[name]+=value
            remaining-=filled;spent+=fill['total_cash'];principal+=fill['notional'];fees+=fill['fee']
            fills.append(dict(common,decision_grid_id=pending['grid_id'],fill_grid_id=row['grid_id'],
                session_id=row['session_id'],epoch=str(row['epoch']),generation=str(row['generation']),
                decision_ns=str(pending['decision_ns']),fill_ns=str(now),decision_us=str(pending['decision_us']),fill_us=str(wall),
                requested_quantity_exact=str(pending['quantity']),filled_quantity_exact=str(filled),
                filled_quantity=float(filled),remaining_quantity_exact=str(remaining),
                research_notional=float(fill['notional']),research_fee=float(fill['fee']),
                levels_used_json=json.dumps(fill['levels']),proxy_price=float(fill['notional']/filled) if filled else np.nan,
                **{name+'_notional':float(value) for name,value in component.items()},
                execution_basis='observed_strict_one_second_edge_net_visible_proxy_not_verified_fill'))
            if filled<pending['quantity']:
                pending['quantity']-=filled
                cancel('partial_or_unfilled_child_remainder',row)
            pending=None
        if now==deadline:
            terminal=(Decimal(str(row['midpoint'])),row['grid_id'],wall)
            continue
        if remaining==0:continue
        milestone=milestone_tranche(remaining,Q,now-start_ns,T,cfg.quantity_quantum)
        slots=milestone['remaining_slots'];H=milestone['planning_horizon_seconds']
        B=Decimal(milestone['planned_tranche_quantity_exact'])
        cap=min(remaining,Decimal(str(cfg.max_child_quantity)),
            ledger.observed_depth()*Decimal(str(cfg.max_depth_fraction)),ledger.available_depth())
        model_active=fallback=False;info={};objective=np.nan;eligible=False
        if policy=='fastest_feasible':desired=cap;reason='fastest_feasible_same_caps'
        elif policy=='twap':desired=min(cap,_paced_quantity(remaining,slots,T));reason='equal_remaining_pace'
        elif B==0:
            desired=Decimal(0);reason='absolute_milestone_no_purchase_due'
            info=dict(evaluation_role='milestone_noop_no_forecast_requested')
            counts['milestone_noop_decisions']+=1
        else:
            prediction=None
            if policy in LEARNED:
                prediction,info=_forecast(forecast_provider,row,track,float(Q))
                if prediction is not None:information_start_us=min(information_start_us,int(prediction['feature_start_us']))
            if not _capacity(row,float(Q)):
                prediction=None;info=dict(info,reason='current_full_target_capacity_unavailable');fallback=True
            elif policy=='current_book_persistence':
                u=np.linspace(0.,1.,21);L,E=current_surface(row,float(Q),u)
                prediction=dict(u=u,E=np.tile(E,(10,1)),L=L)
            elif prediction is None:fallback=True
            eligible=policy in LEARNED and prediction is not None and not fallback
            if fallback:
                desired=min(cap,_paced_quantity(remaining,slots,T));reason='common_twap_fallback_'+str(info.get('reason') or 'feature_or_model_unavailable')
            else:
                if policy=='current_book_persistence':E=prediction['E'];u=prediction['u'];L=prediction['L']
                else:
                    family,arm=policy.split('_',1);E=np.asarray(prediction['arms'][arm][family+'E'],float);u=np.asarray(prediction['u'],float)
                    L,_=current_surface(row,float(Q),u);model_active=True
                solution=optimize_long_deadline_plan(np.repeat(L,H),np.asarray(E)[:H],u,remaining,Q,cap,
                    cfg.quantity_quantum,risk_bps,fee_per_child,float(row['midpoint']),
                    terminal_remaining=Decimal(milestone['terminal_remaining_quantity_exact']))
                counts['planner_infeasible_decisions']+=not solution['feasible']
                desired=Decimal(solution['quantity_exact']);objective=solution['objective'];reason=solution['reason']
        desired=min(max(Decimal(0),desired),cap)
        counts['model_active_decisions']+=model_active;counts['model_eligible_decisions']+=eligible;counts['fallback_decisions']+=fallback
        counts['released_model_seen']+=info.get('model_available') is True
        counts['feature_available_decisions']+=info.get('feature_available') is True
        counts['pre_model_warmup_decisions']+=info.get('evaluation_role')=='pre_model_warmup'
        counts['decisions']+=1
        decisions.append(dict(common,decision_grid_id=row['grid_id'],decision_ns=str(now),decision_us=str(wall),
            deadline_ns=str(deadline),**milestone,milestone_applies=policy not in ('fastest_feasible','twap'),remaining_quantity_exact=str(remaining),
            current_cap_exact=str(cap),requested_quantity_exact=str(desired),requested_quantity=float(desired),
            reason=reason,model_active=model_active,model_eligible=eligible,fallback_used=fallback,
            model_available=info.get('model_available'),feature_available=info.get('feature_available'),
            evaluation_role=info.get('evaluation_role','benchmark'),release_id=info.get('release_id',''),
            expected_price_change_bps=0.,planned_objective_bps_quantity=objective,
            future_ladders_used_as_decision_inputs=False))
        if desired>0:pending=dict(quantity=desired,grid_id=row['grid_id'],decision_ns=now,decision_us=wall,
            due_ns=now+NS,generation=str(row['generation']),epoch=str(row['epoch']),episode_id=str(row.get('episode_id','')))
    cancel('required_latency_observation_missing_at_observed_tail')
    executed=Q-remaining;shortfall=principal+fees-executed*arrival;factor=Decimal(10000)/(arrival*Q)
    if remaining<0 or spent>budget or abs(sum(pieces.values(),Decimal(0))-shortfall)>Decimal('1e-8'):
        raise DataError('Gap-aware cash, quantity or cost decomposition failed')
    area,squared,held=_long_areas(fills,Q,start_ns,deadline)
    opportunity=remaining*(terminal[0]-arrival) if terminal is not None else None
    outcome=dict(common,session_id=start['session_id'],run_id=start['run_id'],epoch=str(start['epoch']),
        start_grid_id=start['grid_id'],start_ns=str(start_ns),deadline_ns=str(deadline),start_us=str(start_us),
        nominal_wall_deadline_us=str(start_us+T*1_000_000),deadline_us=str(start_us+T*1_000_000),
        information_start_us=str(information_start_us),feature_start_us=str(information_start_us),
        information_end_us=str(max(start_us+T*1_000_000,last_observed_us)),last_observed_us=str(last_observed_us),
        qualified_terminal_quote_available=terminal is not None,terminal_mark_available=terminal is not None,terminal_mark_grid_id=terminal[1] if terminal else '',
        terminal_mark_us=str(terminal[2]) if terminal else '',terminal_mark_ns=str(deadline) if terminal else '',terminal_midpoint=float(terminal[0]) if terminal else np.nan,
        arrival_midpoint=float(arrival),target_quantity_exact=str(Q),executed_quantity_exact=str(executed),
        remaining_quantity_exact=str(remaining),executed_quantity=float(executed),remaining_quantity=float(remaining),
        completed=remaining==0,completion_rate=float(executed/Q),
        research_cash_budget=float(budget),research_cash_spent=float(spent),research_principal=float(principal),
        research_fees=float(fees),final_cash=float(budget-spent),executed_shortfall_bps=float(shortfall*factor),
        unfinished_mark_bps=float(opportunity*factor) if opportunity is not None else np.nan,
        marked_shortfall_bps=float((shortfall+opportunity)*factor) if opportunity is not None else np.nan,
        **{name+'_bps':float(value*factor) for name,value in pieces.items()},
        unfilled_quantity_seconds_exact=str(area),unfilled_squared_quantity_seconds_exact=str(squared),
        held_quantity_seconds_exact=str(held),target_wait_area_seconds=float(area/Q),
        unfilled_quantity_seconds=float(area),unfilled_squared_quantity_seconds=float(squared),held_quantity_seconds=float(held),
        model_available_decisions=counts['released_model_seen'],feature_available_decisions=counts['feature_available_decisions'],
        model_active_decisions=counts['model_active_decisions'],model_eligible_decisions=counts['model_eligible_decisions'],fallback_decisions=counts['fallback_decisions'],
        total_decisions=counts['decisions'],pre_model_warmup_decisions=counts['pre_model_warmup_decisions'],
        program_model_status='model_active_at_least_once' if counts['model_active_decisions'] else
            'released_model_feature_fallback' if counts['released_model_seen'] else
            'pre_model_warmup' if counts['pre_model_warmup_decisions'] else 'benchmark_or_unclassified_unavailable',
        halted=bool(halt_reason),halt_reason=halt_reason,cancellation_count=len(cancellations),milestone_noop_decisions=counts['milestone_noop_decisions'],planner_infeasible_decisions=counts['planner_infeasible_decisions'],
        status='completed_proxy_program' if remaining==0 else 'unfinished_proxy_program',
        executed_cost_scope='Executed leg only; an unfinished target is not a cost saving.',
        deadline_basis='Original qualified same-capture native elapsed declared T seconds; not count of usable rows.',
        quantity_unit='feed_reported_not_certified_shares',cash_unit='research_notional_not_account_USD',
        expected_price_change_bps=0.,learned_price_models=0)
    return dict(outcome=outcome,decisions=decisions,fills=fills,cancellations=cancellations)

def run_long_deadline_program_batch(programs,*,config=None,track='strict_history',forecast_provider=None,
        risk_bps=0.,fee_per_child=0.,policies=POLICIES):
    """Expand at most10,000 outcomes in one caller-owned batch, with all failures retained."""
    if not isinstance(programs,list) or len(programs)*len(policies)>10_000:
        raise DataError('Gap-aware batch exceeds10,000 expanded cases')
    tables={k:[] for k in ('outcomes','decisions','fills','cancellations')}
    for program in programs:
        for policy in policies:
            result=simulate_long_deadline_program(program['rows'],policy,config,track=track,
                forecast_provider=forecast_provider,program_id=program['metadata']['program_id'],
                risk_bps=risk_bps,fee_per_child=fee_per_child)
            tables['outcomes'].append(result['outcome'])
            for name in ('decisions','fills','cancellations'):tables[name].extend(result[name])
    return {name:pd.DataFrame(records) for name,records in tables.items()}
