"""Additive minute obligations with original strict fills and explicit resume.

The old studies remain unchanged. Only original-clock canonical captures can
supply observations; neither models nor pending children cross capture histories.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
from fractions import Fraction
from functools import wraps
import json,math
import numpy as np
import pandas as pd
from .python_data import DataError
from .portfolio_acquisition import (AcquisitionConfig,AcquisitionModelConfig,
    VisibleLiquidityLedger,_consume_exact,parse_ask_ladder)
from .zero_price_purchasing import POLICIES,current_surface,_validate_config
from .daily_gap_purchasing import (_true,_exact,_context,_point,_capacity,_forecast,
    CONTEXT,FATAL,TARGETS,LEARNED,NS)
from .long_deadline_purchasing import (_guard_long_precision,_consume_long_finite,
    _paced_quantity,_long_areas,optimize_long_deadline_plan)
VERSION='minute-deadline-zero-price-purchasing-v1'
PLANNER_CONTRACT='absolute_clock_milestone_bounded_MPC'
EMPIRICAL_DEADLINES=(300,600,900,1800)
DEADLINES=(10,30,60,120,*EMPIRICAL_DEADLINES)
MODES=('strict_stop','segment_resume_same_run_epoch')
STABLE_CONTEXT=tuple(k for k in CONTEXT if k!='session_id')

@dataclass(frozen=True)
class MinuteDeadlineConfig:
    quantity:float=200.
    deadline_seconds:int=600
    operational_mode:str='strict_stop'
    def validate(self):
        if type(self.deadline_seconds) is not int or self.deadline_seconds not in DEADLINES:
            raise DataError('Choose a declared minute deadline or software parity reference')
        if self.quantity not in TARGETS or self.operational_mode not in MODES:
            raise DataError('Unknown minute target or operational mode')
        _validate_config(AcquisitionConfig(quantity=self.quantity),AcquisitionModelConfig())
        return self
    def acquisition_config(self):
        self.validate();return AcquisitionConfig(quantity=self.quantity)


def _minute_precision(function):
    @wraps(function)
    def wrapped(rows,policy,config=None,**kwargs):
        operational=(config or MinuteDeadlineConfig()).validate()
        with localcontext() as arithmetic:
            arithmetic.prec=384 if operational.deadline_seconds==10 else 1024
            arithmetic.rounding=ROUND_HALF_EVEN
            return function(rows,policy,operational,**kwargs)
    return wrapped


def minute_milestone(remaining,quantity,elapsed_ns,deadline_seconds,quantum=5.):
    from .portfolio_acquisition import _decimal
    R=_decimal(remaining,'milestone remaining');Q=_decimal(quantity,'milestone quantity',True)
    dq=_decimal(quantum,'milestone quantum',True)
    if (type(deadline_seconds) is not int or deadline_seconds not in DEADLINES or
        type(elapsed_ns) is not int or elapsed_ns<0 or elapsed_ns>=deadline_seconds*NS or elapsed_ns%NS or R>Q):
        raise DataError('Milestone requires original integral native elapsed slots')
    slots=(deadline_seconds*NS-elapsed_ns)//NS;H=min(10,slots)
    target=Fraction(Q)*Fraction(elapsed_ns+H*NS,deadline_seconds*NS)
    needed=max(Fraction(0),target-Fraction(Q-R));ratio=needed/Fraction(dq)
    B=min(R,dq*(-(-ratio.numerator//ratio.denominator)))
    return dict(planning_horizon_seconds=H,remaining_slots=slots,native_elapsed_ns=str(elapsed_ns),
        milestone_target_exact=str(target),milestone_target_numerator=str(target.numerator),
        milestone_target_denominator=str(target.denominator),planned_tranche_quantity_exact=str(B),
        terminal_remaining_quantity_exact=str(R-B),bounded_model_horizon_seconds=H)


def _stable(row):return tuple(str(row.get(k,'')) for k in STABLE_CONTEXT)


def _route_index(capture_route):
    if capture_route is None:return [],{},{}
    if not isinstance(capture_route,list):raise DataError('Canonical capture_route must be an explicit descriptor list')
    mapping={};positions={}
    for index,descriptor in enumerate(capture_route):
        if not isinstance(descriptor,dict) or not str(descriptor.get('session_id','')):
            raise DataError('Canonical capture descriptor lacks original identity')
        sid=str(descriptor['session_id'])
        if sid in mapping:raise DataError('Canonical capture descriptor repeats a source identity')
        mapping[sid]=descriptor;positions[sid]=index
    return capture_route,mapping,positions


def _descriptor_safety(descriptor):
    if not _true(descriptor.get('route_kept')):return 'capture_not_owned_by_canonical_route'
    if not all(_true(descriptor.get(k)) for k in ('clock_qualified','raw_watermarks_match','timing_eligible','whole_clock_raw_qualified')):
        return 'unsafe_whole_capture_clock_raw_or_timing'
    if not descriptor.get('first_native_ns') or not descriptor.get('last_native_ns'):
        return 'canonical_capture_has_no_qualified_native_clock'
    return ''


def _descriptor_point(row,descriptor):
    reason=_descriptor_safety(descriptor)
    if reason:return reason
    if any(str(row.get(k,''))!=str(descriptor.get(k,'')) for k in STABLE_CONTEXT):
        return 'source_route_context_disagrees'
    now=_exact(row['decision_ns'],'decision_ns');wall=_exact(row['decision_us'],'decision_us')
    if not (_exact(descriptor['first_native_ns'],'first_native_ns')<=now<=_exact(descriptor['last_native_ns'],'last_native_ns')):
        return 'source_point_outside_original_native_capture_bounds'
    if not (_exact(descriptor['first_observed_us'],'first_observed_us')<=wall<=_exact(descriptor['last_observed_us'],'last_observed_us')):
        return 'source_point_outside_original_observed_wall_bounds'
    if not (_exact(descriptor['lock_start_us'],'lock_start_us')<=wall<=_exact(descriptor['lock_end_us'],'lock_end_us')):
        return 'source_point_outside_original_lifecycle_lock'
    return ''


def _outside_obligation(row,stable_context,start_us,deadline,T):
    if not all(_true(row.get(k)) for k in ('clock_qualified','raw_watermarks_match','timing_eligible')):return False
    if _stable(row)==stable_context:
        return _exact(row['decision_ns'],'decision_ns')>deadline
    # Do not compare native clocks from different domains. A qualified wall
    # observation beyond the original window+original1s clock bound is outside.
    return _exact(row['decision_us'],'decision_us')>start_us+(T+1)*1000000


def _transition_reason(previous,new,row,route,mapping,positions):
    if previous not in mapping or new not in mapping:return 'missing_canonical_capture_route_proof'
    before=positions[previous];after=positions[new]
    if after<=before:return 'reused_or_interleaved_capture'
    for descriptor in route[before+1:after+1]:
        reason=_descriptor_safety(descriptor)
        if reason:return reason
    if after!=before+1:return 'unobserved_timed_canonical_capture_between_sources'
    prior=mapping[previous];next_=mapping[new]
    if _exact(prior['lock_end_us'],'lock_end_us')>=_exact(next_['lock_start_us'],'lock_start_us'):
        return 'overlapping_canonical_capture_lifecycles'
    if _exact(prior['last_native_ns'],'last_native_ns')>=_exact(next_['first_native_ns'],'first_native_ns'):
        return 'overlapping_or_reversed_native_capture_intervals'
    return _descriptor_point(row,next_)


@_minute_precision
def simulate_minute_program(rows,policy,config=None,*,track='strict_history',
        forecast_provider=None,program_id='1',risk_bps=0.,fee_per_child=0.,partition='minute_operational_all_started',capture_route=None):
    """Return outcome,decisions,fills,cancellations from current-only actions.

    ``forecast_provider(current_row, *, track, quantity)`` supplies a common six-arm
    forecast or an explicit unavailable response; only h<=10 are used. No future rows are supplied.
    Native elapsed time owns the exact deadline in the original qualified capture;
    nominal wall +T seconds is disclosed without rounding away permitted wall jitter.
    """
    operational=(config or MinuteDeadlineConfig()).validate()
    cfg=operational.acquisition_config();T=operational.deadline_seconds
    if cfg.quantity not in TARGETS or policy not in POLICIES or track not in ('strict_history','discrete_snapshot'):
        raise DataError('Unknown gap-aware target, policy or track')
    if risk_bps not in cfg.risk_bps or fee_per_child not in cfg.fee_scenarios:
        raise DataError('Use original declared risk/fee scenarios')
    if not isinstance(rows,list) or not 1<=len(rows)<=1802 or not _capacity(rows[0],cfg.quantity):
        raise DataError('Require a current-qualified full-target start and at most1801 original grid rows plus one foreign-clock sentinel')
    start=rows[0];context=_context(start);stable_context=_stable(start)
    mode=operational.operational_mode;active_sid=str(start['session_id']);initial_sid=active_sid
    seen={active_sid};quarantined=set();awaiting_qualified=False
    route,route_by_sid,route_positions=_route_index(capture_route)
    if any(not str(start.get(k,'')) for k in CONTEXT):raise DataError('Program source context is incomplete')
    start_ns=_exact(start['decision_ns'],'decision_ns');start_us=_exact(start['decision_us'],'decision_us')
    deadline=start_ns+T*NS;Q=Decimal(str(cfg.quantity));remaining=Q
    arrival=Decimal(str(start['midpoint']));budget=Q*arrival*(Decimal(1)+Decimal(str(cfg.budget_buffer_bps))/Decimal(10000))
    if not arrival.is_finite() or arrival<=0:raise DataError('Arrival midpoint must be positive and finite')
    spent=principal=fees=Decimal(0);ledger=VisibleLiquidityLedger();pending=None
    fills=[];decisions=[];cancellations=[];capture_events=[];counts=Counter();pieces={k:Decimal(0) for k in ('timing','spread','walking','adverse','fees')}
    terminal=None;halt_reason='';last_ns=None;last_wall=None;last_observed_us=start_us;information_start_us=start_us
    common=dict(program_id=str(program_id),partition=partition,track=track,policy=policy,
                day=start['day'],operational_mode=mode,deadline_seconds=T,forecast_seconds=10,history_seconds=10,planner_contract=PLANNER_CONTRACT,arithmetic_policy='legacy384_decimal' if T==10 else 'finite_child384_division_guard1024',target_quantity=float(Q),risk_bps=float(risk_bps),fee_per_child=float(fee_per_child))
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
    def event(kind,reason,row=None,descriptor=None):
        capture_events.append(dict(common,event=kind,reason=reason,
            session_id=str(row.get('session_id','')) if row is not None else str((descriptor or {}).get('session_id','')),
            observed_ns=str(row.get('decision_ns','')) if row is not None else '',
            observed_us=str(row.get('decision_us','')) if row is not None else str((descriptor or {}).get('lock_start_us','')),
            fill_inferred=False,clock_rebased=False))
    for row in rows:
        if _outside_obligation(row,stable_context,start_us,deadline,T):
            cancel('deadline_elapsed_before_next_observation',row);break
        sid=str(row.get('session_id',''));boundary=sid!=active_sid
        if boundary:
            counts['capture_boundaries_observed']+=1
            if pending is not None:counts['pending_boundary_cancellations']+=1
            cancel('recording_run_epoch_or_instrument_context_changed' if mode=='strict_stop' else 'capture_boundary',row)
            event('capture_boundary','pending_cancelled_before_source_switch',row)
        # Never compare native clocks from another run/epoch/day/instrument.
        if _stable(row)!=stable_context:
            halt_reason='recording_run_epoch_or_instrument_context_changed';cancel(halt_reason,row);event('halt',halt_reason,row);break
        if boundary and mode=='strict_stop':
            halt_reason='recording_run_epoch_or_instrument_context_changed';event('halt',halt_reason,row);break
        if not all(_true(row.get(k)) for k in ('clock_qualified','raw_watermarks_match','timing_eligible')):
            if not boundary:raise DataError('Whole-source clock/raw qualification cannot be bypassed')
            halt_reason='unsafe_whole_capture_clock_raw_or_timing';event('halt',halt_reason,row);break
        now=_exact(row['decision_ns'],'decision_ns');wall=_exact(row['decision_us'],'decision_us')
        if mode=='segment_resume_same_run_epoch' and abs((wall-start_us)*1000-(now-start_ns))>NS:
            halt_reason='original_anchored_receipt_clock_divergence';cancel(halt_reason,row);event('halt',halt_reason,row);break
        if now>deadline:cancel('deadline_elapsed_before_next_observation',row);break
        if now<start_ns or (now-start_ns)%NS:
            halt_reason='original_native_grid_phase_changed';cancel(halt_reason,row);event('halt',halt_reason,row);break
        if last_ns is not None and (now<=last_ns or wall<=last_wall):
            if not boundary:raise DataError('Original program clocks reverse or repeat')
            halt_reason='canonical_capture_clock_reversal_or_overlap';event('halt',halt_reason,row);break
        if boundary:
            if sid in seen:halt_reason='reused_or_interleaved_capture'
            else:halt_reason=_transition_reason(active_sid,sid,row,route,route_by_sid,route_positions)
            if halt_reason:event('halt',halt_reason,row);break
            seen.add(sid);active_sid=sid;awaiting_qualified=True
        if active_sid in route_by_sid:
            reason=_descriptor_point(row,route_by_sid[active_sid])
            if reason:halt_reason=reason;cancel(reason,row);event('halt',reason,row);break
        last_ns,last_wall,last_observed_us=now,wall,wall
        if sid in quarantined:
            counts['suspension_observed_rows']+=1;continue
        if row.get('quality') in FATAL:
            reason='source_structural_or_terminal_'+str(row['quality']);cancel(reason,row)
            quarantined.add(sid);counts['captures_quarantined']+=1;event('capture_quarantine',reason,row)
            if mode=='strict_stop':halt_reason=reason;break
            awaiting_qualified=False;continue
        valid=_point(row)
        if valid and awaiting_qualified:
            counts['qualified_capture_resumptions']+=1;event('qualified_capture_resumption','first_new_point_is_decision_only',row)
            awaiting_qualified=False
        if pending is not None:
            reason=None
            if str(pending.get('session_id'))!=sid:reason='cross_capture_pending_child_forbidden'
            elif not valid:reason='invalid_observed_snapshot'
            elif str(row.get('generation'))!=pending['generation']:reason='native_quality_generation_changed'
            elif str(row.get('epoch'))!=pending['epoch']:reason='native_epoch_changed'
            elif str(row.get('episode_id'))!=pending['episode_id']:reason='original_strict_episode_changed'
            elif now!=pending['due_ns']:reason='required_latency_observation_missing'
            elif not (_true(row.get('source_continuous_from_previous_row'))
                and row.get('source_previous_grid_id')==pending['grid_id']):reason='original_strict_edge_unavailable'
            if reason:cancel(reason,row)
        if not valid:
            counts['unusable_observed_rows']+=1;counts['suspension_observed_rows']+=1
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
            terminal=(Decimal(str(row['midpoint'])),row['grid_id'],wall,sid)
            break
        if remaining==0:continue
        milestone=minute_milestone(remaining,Q,now-start_ns,T,cfg.quantity_quantum)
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
                if prediction is not None:
                    if active_sid in route_by_sid and int(prediction['feature_start_us'])<_exact(route_by_sid[active_sid]['first_observed_us'],'first_observed_us'):
                        raise DataError('A supplied feature history crosses its original current capture')
                    information_start_us=min(information_start_us,int(prediction['feature_start_us']))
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
            due_ns=now+NS,session_id=sid,generation=str(row['generation']),epoch=str(row['epoch']),episode_id=str(row.get('episode_id','')))
    if mode=='segment_resume_same_run_epoch' and not halt_reason and (last_ns is None or last_ns<deadline) and active_sid in route_positions:
        for descriptor in route[route_positions[active_sid]+1:]:
            if _exact(descriptor['lock_start_us'],'lock_start_us')>start_us+T*1_000_000:break
            reason=_descriptor_safety(descriptor)
            if reason:
                halt_reason=reason;cancel(reason);event('halt',reason,descriptor=descriptor);break
    cancel('required_latency_observation_missing_at_observed_tail')
    executed=Q-remaining;shortfall=principal+fees-executed*arrival;factor=Decimal(10000)/(arrival*Q)
    if remaining<0 or spent>budget or abs(sum(pieces.values(),Decimal(0))-shortfall)>Decimal('1e-8'):
        raise DataError('Gap-aware cash, quantity or cost decomposition failed')
    area,squared,held=_long_areas(fills,Q,start_ns,deadline)
    opportunity=remaining*(terminal[0]-arrival) if terminal is not None else None
    outcome=dict(common,initial_session_id=initial_sid,last_capture_session_id=active_sid,terminal_mark_session_id=terminal[3] if terminal else '',
        capture_boundaries_observed=counts['capture_boundaries_observed'],pending_boundary_cancellations=counts['pending_boundary_cancellations'],
        captures_quarantined=counts['captures_quarantined'],qualified_capture_resumptions=counts['qualified_capture_resumptions'],suspension_observed_rows=counts['suspension_observed_rows'],
        session_id=start['session_id'],run_id=start['run_id'],epoch=str(start['epoch']),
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
    return dict(outcome=outcome,decisions=decisions,fills=fills,cancellations=cancellations,capture_events=capture_events)

def run_minute_program_batch(programs,*,config=None,track='strict_history',forecast_provider=None,
        risk_bps=0.,fee_per_child=0.,policies=POLICIES):
    if not isinstance(programs,list) or len(programs)*len(policies)>10000:
        raise DataError('Minute batch exceeds10000 expanded obligations')
    tables={k:[] for k in ('outcomes','decisions','fills','cancellations','capture_events')}
    for program in programs:
        for policy in policies:
            result=simulate_minute_program(program['rows'],policy,config,track=track,
                forecast_provider=forecast_provider,program_id=program['metadata']['program_id'],
                risk_bps=risk_bps,fee_per_child=fee_per_child,capture_route=program.get('capture_route'))
            tables['outcomes'].append(result['outcome'])
            for kind in tables:
                if kind!='outcomes':tables[kind].extend(result[kind])
    return {kind:pd.DataFrame(values) for kind,values in tables.items()}


def minute_source_opportunities(program,deadline_seconds,operational_mode):
    """Exact policy-independent admissibility; original dictionaries are retained.

    Clock-qualified same-domain observations after nativeT and qualified foreign
    wall observations after nominalT+1s are not within-program boundaries. Point
    eligibility uses only _point; the caller adds Q-specific capacity/model gates.
    """
    T=deadline_seconds;mode=operational_mode
    if type(T) is not int or T not in DEADLINES or mode not in MODES:raise DataError('Unknown source-scan minute contract')
    rows=program['rows']
    if not isinstance(rows,list) or not 1<=len(rows)<=1802 or not _point(rows[0]):raise DataError('Source scan requires an original current-qualified anchor')
    start=rows[0];start_ns=_exact(start['decision_ns'],'decision_ns');start_us=_exact(start['decision_us'],'decision_us');deadline=start_ns+T*NS
    stable_context=_stable(start);active_sid=str(start['session_id']);initial_sid=active_sid;seen={active_sid};quarantined=set();awaiting=False
    route,mapping,positions=_route_index(program.get('capture_route'));counts=Counter();observed=[];eligible=[];terminal=None;last_ns=last_us=None;reason=''
    for row in rows:
        if _outside_obligation(row,stable_context,start_us,deadline,T):reason='deadline_elapsed_before_next_observation';break
        sid=str(row.get('session_id',''));boundary=sid!=active_sid
        if boundary:counts['capture_boundaries_observed']+=1
        if _stable(row)!=stable_context:reason='recording_run_epoch_or_instrument_context_changed';break
        if boundary and mode=='strict_stop':reason='recording_run_epoch_or_instrument_context_changed';break
        if not all(_true(row.get(k)) for k in ('clock_qualified','raw_watermarks_match','timing_eligible')):
            if not boundary:raise DataError('Whole-source clock/raw qualification cannot be bypassed')
            reason='unsafe_whole_capture_clock_raw_or_timing';break
        now=_exact(row['decision_ns'],'decision_ns');wall=_exact(row['decision_us'],'decision_us')
        if mode=='segment_resume_same_run_epoch' and abs((wall-start_us)*1000-(now-start_ns))>NS:
            reason='original_anchored_receipt_clock_divergence';break
        if now>deadline:reason='deadline_elapsed_before_next_observation';break
        if now<start_ns or (now-start_ns)%NS:reason='original_native_grid_phase_changed';break
        if last_ns is not None and (now<=last_ns or wall<=last_us):
            if not boundary:raise DataError('Original program clocks reverse or repeat')
            reason='canonical_capture_clock_reversal_or_overlap';break
        if boundary:
            reason='reused_or_interleaved_capture' if sid in seen else _transition_reason(active_sid,sid,row,route,mapping,positions)
            if reason:break
            seen.add(sid);active_sid=sid;awaiting=True
        if active_sid in mapping:
            reason=_descriptor_point(row,mapping[active_sid])
            if reason:break
        last_ns,last_us=now,wall;observed.append(row)
        if sid in quarantined:counts['suspension_observed_rows']+=1;continue
        if row.get('quality') in FATAL:
            quarantine_reason='source_structural_or_terminal_'+str(row['quality']);quarantined.add(sid);counts['captures_quarantined']+=1
            if mode=='strict_stop':reason=quarantine_reason;break
            awaiting=False;continue
        valid=_point(row)
        if valid and awaiting:counts['qualified_capture_resumptions']+=1;awaiting=False
        if not valid:counts['suspension_observed_rows']+=1;continue
        if now==deadline:terminal=row;reason='exact_native_deadline_observed';break
        eligible.append(row)
    if mode=='segment_resume_same_run_epoch' and not reason and (last_ns is None or last_ns<deadline) and active_sid in positions:
        for descriptor in route[positions[active_sid]+1:]:
            if _exact(descriptor['lock_start_us'],'lock_start_us')>start_us+T*1000000:break
            reason=_descriptor_safety(descriptor)
            if reason:break
    counter_names=('capture_boundaries_observed','captures_quarantined','qualified_capture_resumptions','suspension_observed_rows')
    return dict(eligible_current_rows=eligible,observed_rows=observed,stop_reason=reason or 'observed_tail_before_deadline',
        actual_terminal_row=terminal,source_counters={name:counts[name] for name in counter_names},
        initial_session_id=initial_sid,last_capture_session_id=active_sid,terminal_mark_session_id=str(terminal['session_id']) if terminal else '',
        last_observed_ns=str(last_ns) if last_ns is not None else '',last_observed_us=str(last_us) if last_us is not None else '',
        forecast_or_capacity_or_financial_policy_executed=False)
