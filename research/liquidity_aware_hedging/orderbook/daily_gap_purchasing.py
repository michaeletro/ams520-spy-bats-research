"""Gap-explicit purchasing proxies; no broker, clock repair or inferred fills.

A new operational protocol alongside the preserved complete-path study. Known
inventory/cash persist through quality gaps; orders require original strict edges.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal,localcontext
import math
import json
import re
from functools import wraps

import numpy as np
import pandas as pd

from .python_data import DataError
from .cost_curve_models import _physical,CostModelError
from .portfolio_acquisition import (AcquisitionConfig,AcquisitionModelConfig,
    VisibleLiquidityLedger,_consume_exact,parse_ask_ladder)
from .zero_price_purchasing import POLICIES,FEATURE_ARMS,current_surface,_validate_config
from .daily_gap_optimizer import optimize_purchase_plan_vectorized as optimize_purchase_plan

VERSION='gap-explicit-daily-purchasing-v1'
NS=1_000_000_000
TARGETS=(100.,150.,200.,225.,250.)
LEARNED=tuple(p for p in POLICIES if p.startswith(('power_','flex_')))
CONTEXT=('source','symbol','venue','contract_id','run_id','session_id','epoch','day')
FATAL={'stop','error','gap','interrupted','local_sequence_gap',
    'nonincreasing_local_sequence','invalid_depth_update','invalid_depth_size',
    'invalid_depth_price','missing_row_position','unexpected_start','unexpected_reset'}


def _true(value):
    return isinstance(value,(bool,np.bool_)) and bool(value)


def _exact(value,name):
    if not isinstance(value,str) or not re.fullmatch(r'0|[1-9][0-9]{0,21}',value):
        raise DataError('Require original exact integer clock/identity strings: '+name)
    return int(value)


def _context(row):
    return tuple(str(row.get(c,'')) for c in CONTEXT)


def _point(row):
    return (all(_true(row.get(k)) for k in ('valid','static_usable','snapshot_rth_eligible',
                'clock_qualified','raw_watermarks_match','timing_eligible'))
            and row.get('quality')=='two_sided_unverified'
            and all(str(row.get(k))==v for k,v in
                {'source':'ibkr_tws','symbol':'SPY','venue':'BATS','contract_id':'756733'}.items()))


def _capacity(row,quantity):
    if not _point(row):return False
    asks=parse_ask_ladder(row['ask_ladder_json'])
    return len(asks)==10 and sum((q for _,q in asks),Decimal(0))>=Decimal(str(quantity))


def build_gap_program_cohort(daily_frames,*,quantity=250.,max_programs_per_day=200):
    """Per-capture original-row anchors; no future completion/cost selection.

    Reserve the full ten-second obligation, including partial observed capture
    tails. Merge candidates stably by exact wall time, audit interleaved-capture
    overlaps, then cap accepted candidates by fixed chronological index strata.
    """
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
                window=rows[index:index+11];wall=_exact(row['decision_us'],'decision_us')
                end_ns=now+10*NS
                observed_end=max(int(r['decision_us']) for r in window if int(r['decision_ns'])<=end_ns)
                entry=dict(day=day,source_session_id=str(sid),source_candidate_index=len(source_candidates),
                    start_row_index=index,reserved_original_rows=len(window),start_grid_id=row['grid_id'],
                    start_us=row['decision_us'],start_ns=row['decision_ns'],
                    nominal_wall_deadline_us=str(wall+10_000_000),deadline_ns=str(end_ns),
                    obligation_wall_interval_end_us=str(max(wall+10_000_000,observed_end)),
                    last_reserved_grid_id=window[-1]['grid_id'],last_reserved_us=window[-1]['decision_us'],
                    shared_current_capacity_quantity=float(quantity),partial_observed_tail=len(window)<11)
                source_candidates.append((entry,window));earliest_next_ns=now+11*NS;index+=11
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
    columns=['day','source_session_id','source_candidate_index','start_row_index','reserved_original_rows',
        'start_grid_id','start_us','start_ns','nominal_wall_deadline_us','deadline_ns',
        'obligation_wall_interval_end_us','last_reserved_grid_id','last_reserved_us',
        'shared_current_capacity_quantity','partial_observed_tail','eligible_nonoverlap','candidate_index',
        'program_id','candidate_count_for_day','selected','selection_reason']
    return dict(programs=selected_programs,all_programs=all_programs,candidates=pd.DataFrame(candidates,columns=columns),
        parameters=dict(version=VERSION,shared_current_capacity_quantity=quantity,
            max_programs_per_day=max_programs_per_day,reserved_original_rows=11,
            future_quality_or_completion_used_for_selection=False,partial_tails_retained=True,
            cap_method='floor((j+0.5)*N/cap), chronological accepted candidate indices'))


def _validated_forecast(provider,row,track,quantity):
    value=None if provider is None else provider(dict(row),track=track,quantity=float(quantity))
    if value is None:return None,dict(reason='feature_or_model_unavailable',model_available=None,feature_available=None,evaluation_role='unclassified_unavailable')
    if not isinstance(value,dict):raise DataError('Current-only forecast provider must return a dictionary or None')
    info={k:value.get(k) for k in ('reason','model_available','feature_available','evaluation_role','release_id')}
    if not _true(value.get('available')):return None,info
    if _exact(value['availability_label_us'],'availability_label_us')>=_exact(value['feature_start_us'],'feature_start_us'):
        raise DataError('A supplied model is unavailable before the released feature interval')
    if _exact(value['virtual_fit_finished_us'],'virtual_fit_finished_us')>=_exact(value['feature_start_us'],'feature_start_us'):
        raise DataError('A supplied fit did not finish before the released feature interval')
    if _exact(value['release_decision_us'],'release_decision_us')>_exact(row['decision_us'],'decision_us'):
        raise DataError('A supplied model release is in the future')
    if _exact(value['feature_start_us'],'feature_start_us')>_exact(row['decision_us'],'decision_us'):
        raise DataError('A supplied feature uses future input')
    u=np.asarray(value['u'],float)
    if u.ndim!=1 or len(u)<3 or u[0]!=0 or u[-1]!=1 or not np.isfinite(u).all() or np.any(np.diff(u)<=0):
        raise DataError('Invalid common current-only forecast quantity grid')
    for arm in FEATURE_ARMS:
        if arm not in value.get('arms',{}):raise DataError('All six learned arms must share availability')
        for family in ('powerE','flexE'):
            E=np.asarray(value['arms'][arm].get(family),float)
            if E.shape!=(10,len(u)) or not np.isfinite(E).all():
                raise DataError('All six learned surfaces require aligned finite ten-second forecasts')
            _physical(E,u,np.zeros(10))
    return value,dict(info,model_available=True,feature_available=True,evaluation_role='model_available')


def _forecast(provider,row,track,quantity):
    try:
        return _validated_forecast(provider,row,track,quantity)
    except DataError:
        raise
    except (KeyError,TypeError,ValueError,CostModelError) as error:
        raise DataError('Invalid or unavailable common released forecast contract') from error


def _decimal_precision(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with localcontext() as arithmetic:
            arithmetic.prec=384
            return function(*args,**kwargs)
    return wrapped


def _areas(fills,Q,start_ns,deadline):
    with localcontext() as arithmetic:
        arithmetic.prec=1024
        area=squared=held=Decimal(0);residual=Q;previous=start_ns
        for fill in fills:
            elapsed=Decimal(int(fill['fill_ns'])-previous)/Decimal(NS)
            area+=residual*elapsed;squared+=residual*residual*elapsed;held+=(Q-residual)*elapsed
            residual-=Decimal(fill['filled_quantity_exact']);previous=int(fill['fill_ns'])
        elapsed=Decimal(deadline-previous)/Decimal(NS)
        area+=residual*elapsed;squared+=residual*residual*elapsed;held+=(Q-residual)*elapsed
        if area+held!=Q*Decimal(10):raise DataError('Known inventory exposure does not reconcile through gaps')
        return area,squared,held


@_decimal_precision
def simulate_gap_program(rows,policy,config=None,*,track='strict_history',
        forecast_provider=None,program_id='1',risk_bps=0.,fee_per_child=0.,partition='gap_operational_all_started'):
    """Return outcome,decisions,fills,cancellations from current-only actions.

    ``forecast_provider(current_row, *, track, quantity)`` supplies a common six-arm
    forecast or an explicit unavailable response. No future rows are supplied.
    Native elapsed time owns the exact deadline in the original qualified capture;
    nominal wall +10s is disclosed without rounding away permitted wall jitter.
    """
    cfg,_=_validate_config(config or AcquisitionConfig(quantity=200.),AcquisitionModelConfig())
    if cfg.quantity not in TARGETS or policy not in POLICIES or track not in ('strict_history','discrete_snapshot'):
        raise DataError('Unknown gap-aware target, policy or track')
    if risk_bps not in cfg.risk_bps or fee_per_child not in cfg.fee_scenarios:
        raise DataError('Use original declared risk/fee scenarios')
    if not isinstance(rows,list) or not 1<=len(rows)<=11 or not _capacity(rows[0],cfg.quantity):
        raise DataError('Require a current-qualified full-target start and at most11 original rows')
    start=rows[0];context=_context(start)
    if any(not str(start.get(k,'')) for k in CONTEXT):raise DataError('Program source context is incomplete')
    start_ns=_exact(start['decision_ns'],'decision_ns');start_us=_exact(start['decision_us'],'decision_us')
    deadline=start_ns+10*NS;Q=Decimal(str(cfg.quantity));remaining=Q
    arrival=Decimal(str(start['midpoint']));budget=Q*arrival*(Decimal(1)+Decimal(str(cfg.budget_buffer_bps))/Decimal(10000))
    if not arrival.is_finite() or arrival<=0:raise DataError('Arrival midpoint must be positive and finite')
    spent=principal=fees=Decimal(0);ledger=VisibleLiquidityLedger();pending=None
    fills=[];decisions=[];cancellations=[];counts=Counter();pieces={k:Decimal(0) for k in ('timing','spread','walking','adverse','fees')}
    terminal=None;halt_reason='';last_ns=None;last_wall=None;last_observed_us=start_us;information_start_us=start_us
    common=dict(program_id=str(program_id),partition=partition,track=track,policy=policy,
                day=start['day'],target_quantity=float(Q),risk_bps=float(risk_bps),fee_per_child=float(fee_per_child))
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
        ledger.update(row['ask_ladder_json'])
        if pending is not None:
            cap=min(remaining,Decimal(str(cfg.max_child_quantity)),ledger.observed_depth()*Decimal(str(cfg.max_depth_fraction)),ledger.available_depth(),pending['quantity'])
            fill=_consume_exact(ledger,cap,budget-spent,fee_per_child,cfg.adverse_bps) if cap>0 else dict(quantity=Decimal(0),notional=Decimal(0),fee=Decimal(0),total_cash=Decimal(0),levels=[])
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
        slots=int(math.ceil((deadline-now)/NS));cap=min(remaining,Decimal(str(cfg.max_child_quantity)),
            ledger.observed_depth()*Decimal(str(cfg.max_depth_fraction)),ledger.available_depth())
        model_active=fallback=False;info={};objective=np.nan;eligible=False
        if policy=='fastest_feasible':desired=cap;reason='fastest_feasible_same_caps'
        elif policy=='twap':desired=min(cap,remaining/Decimal(slots));reason='equal_remaining_pace'
        else:
            prediction=None
            if policy in LEARNED:
                prediction,info=_forecast(forecast_provider,row,track,float(Q))
                if prediction is not None:information_start_us=min(information_start_us,int(prediction['feature_start_us']))
            if not _capacity(row,float(Q)):
                prediction=None;info=dict(info,reason='current_full_target_capacity_unavailable')
                fallback=True
            elif policy=='current_book_persistence':
                u=np.linspace(0.,1.,21);L,E=current_surface(row,float(Q),u)
                prediction=dict(u=u,E=np.tile(E,(10,1)),L=L)
            elif prediction is None:fallback=True
            eligible=policy in LEARNED and prediction is not None and not fallback
            if fallback:
                desired=min(cap,remaining/Decimal(slots));reason='common_twap_fallback_'+str(info.get('reason') or 'feature_or_model_unavailable')
            else:
                if policy=='current_book_persistence':E=prediction['E'];u=prediction['u'];L=prediction['L']
                else:
                    family,arm=policy.split('_',1);E=np.asarray(prediction['arms'][arm][family+'E'],float);u=np.asarray(prediction['u'],float)
                    L,_=current_surface(row,float(Q),u);model_active=True
                solution=optimize_purchase_plan(np.repeat(L,slots),np.asarray(E)[:slots],u,remaining,Q,cap,
                    cfg.quantity_quantum,risk_bps,fee_per_child,float(row['midpoint']))
                desired=Decimal(solution['quantity_exact']);objective=solution['objective'];reason=solution['reason']
        desired=min(max(Decimal(0),desired),cap)
        counts['model_active_decisions']+=model_active;counts['model_eligible_decisions']+=eligible;counts['fallback_decisions']+=fallback
        counts['released_model_seen']+=info.get('model_available') is True
        counts['feature_available_decisions']+=info.get('feature_available') is True
        counts['pre_model_warmup_decisions']+=info.get('evaluation_role')=='pre_model_warmup'
        counts['decisions']+=1
        decisions.append(dict(common,decision_grid_id=row['grid_id'],decision_ns=str(now),decision_us=str(wall),
            deadline_ns=str(deadline),remaining_slots=slots,remaining_quantity_exact=str(remaining),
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
    area,squared,held=_areas(fills,Q,start_ns,deadline)
    opportunity=remaining*(terminal[0]-arrival) if terminal is not None else None
    outcome=dict(common,session_id=start['session_id'],run_id=start['run_id'],epoch=str(start['epoch']),
        start_grid_id=start['grid_id'],start_ns=str(start_ns),deadline_ns=str(deadline),start_us=str(start_us),
        nominal_wall_deadline_us=str(start_us+10_000_000),deadline_us=str(start_us+10_000_000),
        information_start_us=str(information_start_us),feature_start_us=str(information_start_us),
        information_end_us=str(max(start_us+10_000_000,last_observed_us)),last_observed_us=str(last_observed_us),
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
        halted=bool(halt_reason),halt_reason=halt_reason,cancellation_count=len(cancellations),
        status='completed_proxy_program' if remaining==0 else 'unfinished_proxy_program',
        executed_cost_scope='Executed leg only; an unfinished target is not a cost saving.',
        deadline_basis='Original qualified same-capture native elapsed10seconds; not count of usable rows.',
        quantity_unit='feed_reported_not_certified_shares',cash_unit='research_notional_not_account_USD',
        expected_price_change_bps=0.,learned_price_models=0)
    return dict(outcome=outcome,decisions=decisions,fills=fills,cancellations=cancellations)


def run_gap_program_batch(programs,*,config=None,track='strict_history',forecast_provider=None,
        risk_bps=0.,fee_per_child=0.,policies=POLICIES):
    """Expand at most10,000 outcomes in one caller-owned batch, with all failures retained."""
    if not isinstance(programs,list) or len(programs)*len(policies)>10_000:
        raise DataError('Gap-aware batch exceeds10,000 expanded cases')
    tables={k:[] for k in ('outcomes','decisions','fills','cancellations')}
    for program in programs:
        for policy in policies:
            result=simulate_gap_program(program['rows'],policy,config,track=track,
                forecast_provider=forecast_provider,program_id=program['metadata']['program_id'],
                risk_bps=risk_bps,fee_per_child=fee_per_child)
            tables['outcomes'].append(result['outcome'])
            for name in ('decisions','fills','cancellations'):tables[name].extend(result[name])
    return {name:pd.DataFrame(records) for name,records in tables.items()}
