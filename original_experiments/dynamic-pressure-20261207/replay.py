"""Replay the sealed SPY $1M study with assumed, decaying own-fill pressure."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
from functools import lru_cache
import gzip
import json
import inspect
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
MODEL = STUDY / 'dollar-models-20261205'
sys.path.insert(0, str(MODEL))
import replay_runner as rr
from replay_engine import ReplayConfig, engine, engine_sha256, optimizer_sha256, load_isolated, check_forecast, frozen_minute
from orderbook.portfolio_acquisition import parse_ask_ladder
from fit_dollars import provider, load_points
from orderbook.minute_deadline_purchasing import minute_source_opportunities
from minute_study_support import source_cohort, sha, save

D = Decimal
NS = 1_000_000_000
TIER = 1_000_000
PRIMARY_DEADLINE = 1800
PARAMS = (0, .025, .05, .075, .10, .12, .15, .20, .30, .50, 1.)
ALL_POLICIES = rr.POLICIES
BASE = {}
PROGRAMS = []
RELEASES = ()
EXPECTED_FILLS = {}
PRESERVE = (
    "    terminal=None;halt_reason='';",
    "            fill=(_consume_exact if T==10 else _consume_long_finite)(ledger,cap,budget-spent,fee_per_child,cfg.adverse_bps)",
    "            if filled<pending['quantity']:",
    "                solution=optimize_long_deadline_plan(np.repeat(L,H),np.asarray(E)[:H],u,remaining,Q,cap,",
    "                    terminal_remaining=Decimal(milestone['terminal_remaining_quantity_exact']))",
)

changes = [
    ("if cfg.quantity not in TARGETS or policy not in POLICIES or track not in",
     "if policy not in POLICIES or track not in"),
    ("if not _capacity(row,float(Q)):", "if not _capacity(row,Q):"),
    ("partition='minute_operational_all_started',capture_route=None):",
     "partition='minute_operational_all_started',capture_route=None,pressure=None):"),
    (PRESERVE[1],
     """            raw_adverse=cfg.adverse_bps
            pre_fill_pressure=pressure.at(now) if pressure is not None else 0.
            adverse=Decimal(str(raw_adverse))+pressure_bps(pre_fill_pressure)
            fill=(_consume_exact if T==10 else consume_pressure_cash)(ledger,cap,budget-spent,fee_per_child,adverse,pressure is not None and pressure.coefficient>0)"""),
    (PRESERVE[2],
     """            if pressure is not None and filled>0:
                pressure.observe(now,filled,parsed,base,fill['notional'],filled<cap)
            if filled<pending['quantity']:"""),
    (PRESERVE[3],
     """                planner=optimize_long_deadline_plan if pressure is None else pressure.plan
                extra={} if pressure is None else dict(native_now=now,observed_asks=parsed)
                solution=planner(np.repeat(L,H),np.asarray(E)[:H],u,remaining,Q,cap,"""),
    ("elif policy=='twap':desired=min(cap,_paced_quantity(remaining,slots,T));",
     "elif policy=='twap':desired=min(cap,scenario_pace(remaining,slots,T,pressure));"),
    ("                desired=min(cap,_paced_quantity(remaining,slots,T));",
     "                desired=min(cap,scenario_pace(remaining,slots,T,pressure));"),
    (PRESERVE[4],
     "                    terminal_remaining=Decimal(milestone['terminal_remaining_quantity_exact']),**extra)"),
]
dynamic, dynamic_sha = load_isolated(frozen_minute, 'orderbook._dollar_pressure_feedback', changes)
dynamic.optimize_long_deadline_plan = engine.optimize_long_deadline_plan
dynamic._forecast = check_forecast


def pressure_bps(value):
    return D(str(value)).quantize(D('0.000000000001')) if value else D(0)


dynamic.pressure_bps = pressure_bps

# The original significant-digit quotient can create increasingly small cash dust
# after a stressed cash-limited fill. Bound that quotient on a fixed decimal
# grid for positive pressure only. Prices, caps, exact final residuals and
# affordability inequalities still use the original code and guards.
original_consume = dynamic._consume_long_finite
consume_source = inspect.getsource(original_consume)
take = '        take=min(remain,size,affordable)'
adjusted = '''        if affordable < min(remain,size):
            affordable=affordable.quantize(Decimal("1e-48"),rounding=ROUND_FLOOR)
        take=min(remain,size,affordable)'''
assert consume_source.count(take)==1
consume_globals = original_consume.__globals__.copy()
exec(compile(consume_source.replace(take,adjusted), '<pressure_cash_division>', 'exec'), consume_globals)
bounded_consume = consume_globals[original_consume.__name__]


def consume_pressure_cash(ledger, quantity, cash_available, fee, adverse_bps, stressed=False):
    consume = bounded_consume if stressed else original_consume
    return consume(ledger,quantity,cash_available,fee,adverse_bps)


dynamic.consume_pressure_cash = consume_pressure_cash


def scenario_pace(remaining, slots, T, pressure):
    quantity = engine._paced_quantity(remaining,slots,T)
    if pressure is not None and pressure.coefficient > 0 and slots > 1:
        return quantity.quantize(D('1e-48'),rounding=ROUND_FLOOR)
    return quantity


dynamic.scenario_pace = scenario_pace


@lru_cache(maxsize=32)
def matrix_horizon(h, rho):
    indices = np.arange(h)
    distances = np.abs(indices[:, None] - indices[None, :])
    kernel = np.where(distances > 0, rho ** distances, 0)
    pairs = np.nonzero(distances)
    return kernel, pairs


def improve_plan(plan, L, E, u, R, Q, cap, step, alpha, rho, inherited=None):
    """Best-improving feasible pair exchanges on the original quantity grid."""
    horizon = len(L)
    if horizon < 2 or sum(plan) <= float(step) + 1e-10:
        return plan, 0
    kernel, (source, dest) = matrix_horizon(horizon, rho)
    inherited = np.zeros(horizon) if inherited is None else inherited
    # Quantities between nonfinal slots use the original five-unit grid.
    # Move the unique residual too, either alone or with a single grid unit,
    # when it is a valid exact finish on the resulting original plan.
    lot = float(step)
    cap_float, remaining_float = float(cap), float(R)
    q_total = sum(plan)
    base = np.asarray(plan, float)
    fractional = q_total % lot if q_total >= lot else q_total
    horizon_idx = np.arange(horizon)
    positions = np.arange(horizon) + 1
    for _ in range(12):
        exact_moves = np.arange(1, int(min(q_total, cap_float)//lot)+1) * lot
        from_slot = np.tile(source, len(exact_moves))
        to_slot = np.tile(dest, len(exact_moves))
        amount = np.repeat(exact_moves, len(source))
        if 1e-9 < fractional < lot - 1e-9:
            # Only the last positive slot may hold the fractional remainder.
            last = np.flatnonzero(base > 1e-10)[-1]
            eligible = np.flatnonzero(source == last)
            fraction_moves = fractional + np.arange(int((min(q_total,cap_float)-fractional)//lot)+1)*lot
            from_slot = np.r_[from_slot,np.tile(source[eligible],len(fraction_moves))]
            to_slot = np.r_[to_slot,np.tile(dest[eligible],len(fraction_moves))]
            amount = np.r_[amount,np.repeat(fraction_moves,len(eligible))]
        valid = (base[from_slot] >= amount-1e-10) & (base[to_slot]+amount <= cap_float+1e-10)
        candidate = np.broadcast_to(base, (len(from_slot), horizon)).copy()
        row_ids = np.arange(len(from_slot))
        candidate[row_ids, from_slot] -= amount
        candidate[row_ids, to_slot] += amount
        if 1e-9 < fractional < lot - 1e-9:
            last_positive = np.max(np.where(candidate>1e-10,positions,0),axis=1)-1
            tail = candidate[row_ids,last_positive]
            valid &= np.isclose(tail-np.floor((tail+1e-10)/lot)*lot,fractional,rtol=0.,atol=1e-8)
        if not np.any(valid):
            break
        choices=candidate[valid]
        choices[np.abs(choices)<1e-10]=0.
        choices=np.vstack((base, choices))
        left = (float(Q)-remaining_float+np.cumsum(choices,axis=1)-choices)/float(Q)
        right = left + choices/float(Q)
        cost = choices * L
        for j in horizon_idx:
            cost[:,j]+=float(Q)*(np.interp(right[:,j],u,E[j])-np.interp(left[:,j],u,E[j]))
        future_pressure = inherited + alpha * (choices @ np.triu(kernel, k=1))
        cost=np.sum(cost + future_pressure*(choices+cost/10000),axis=1)
        best = int(cost.argmin())
        tolerance = 1e-9*(1+abs(cost[0])+abs(cost[best]))
        if cost[0]-cost[best] <= tolerance:
            break
        base=choices[best]
    return base, int(not np.allclose(plan,base,rtol=0.,atol=1e-9))


@dataclass
class Pressure:
    coefficient: float
    half_life: float
    level: float = 0.
    last_ns: int | None = None
    premium_cash: Decimal = D(0)
    cash_limited_fills: int = 0
    plan_decisions: int = 0
    revised_plans: int = 0

    def at(self, native_now):
        if self.last_ns is None:
            return 0.
        assert native_now >= self.last_ns
        return self.level * math.exp2((self.last_ns-native_now)/(NS*self.half_life))

    def observe(self, native_now, filled, ladder, raw, paid, clipped):
        assert filled > 0 and paid >= raw
        depth = sum(q for _,q in ladder[:3])
        assert depth > 0
        previous=self.at(native_now)
        assert math.isclose(float(paid-raw),float(raw)*float(pressure_bps(previous))/10000,rel_tol=1e-10,abs_tol=2e-9)
        self.level = previous + self.coefficient*100*float(filled/depth)
        self.last_ns = native_now
        self.premium_cash += paid-raw
        self.cash_limited_fills += bool(clipped)

    def plan(self, L, E, u, remaining, qty, cap, quantum, risk_bps,
             fee_per_child, midpoint, *, terminal_remaining, native_now, observed_asks):
        self.plan_decisions += 1
        rho = math.exp2(-1/self.half_life)
        inherited = self.at(native_now)*rho**np.arange(1,len(L)+1)
        rate = self.coefficient*100/float(sum(q for _,q in observed_asks[:3]))
        # Current observed depth is the causal proxy for future shock sizes.
        # Walking curve and half-spread are still the unshifted fitted/observed costs.
        scale=1.+inherited/10000
        shifted_L = L*scale + inherited
        shifted_E = E*scale[:,None]
        result = engine.optimize_long_deadline_plan(shifted_L,shifted_E,u,remaining,qty,cap,quantum,
            risk_bps,fee_per_child,midpoint,terminal_remaining=terminal_remaining)
        if not result['feasible'] or self.coefficient == 0:
            return result
        assert risk_bps == fee_per_child == 0
        revised, changed = improve_plan(result['plan'],L,E,u,remaining,qty,cap,quantum,rate,rho,inherited)
        if not changed:
            return result
        # Recover the final slot from the exact total, even if its
        # fractional residual is within floating-point tolerance of a lot.
        lot = D(str(quantum))
        remaining_exact = D(remaining)
        positive_slots = np.flatnonzero(revised > 1e-10)
        if not len(positive_slots):
            return result
        last = positive_slots[-1]
        exact = []
        for i,value in enumerate(revised):
            if i==last:
                action = remaining_exact - D(terminal_remaining)
            else:
                action = lot * round(float(value)/float(lot))
            if action < 0 or action > min(D(cap),remaining_exact):
                return result
            exact.append(str(action))
            remaining_exact -= action
        if remaining_exact != D(terminal_remaining):
            return result
        plan_float = np.asarray([float(q) for q in exact])
        left = (float(qty)-float(remaining)+np.cumsum(plan_float)-plan_float)/float(qty)
        right = left + plan_float/float(qty)
        objective = plan_float * L
        for h in range(len(L)):
            objective[h] += float(qty) * (np.interp(right[h],u,E[h])-np.interp(left[h],u,E[h]))
        kernel, _ = matrix_horizon(len(L),rho)
        forecast_pressure = inherited + rate * (plan_float @ np.triu(kernel,k=1))
        objective = float(np.sum(objective + forecast_pressure*(plan_float+objective/10000)))
        result.update(quantity=float(exact[0]),quantity_exact=exact[0],plan_exact=exact,
                      plan=plan_float.tolist(),objective=objective,reason='causal_pressure_pair_exchange')
        self.revised_plans += 1
        return result


def audit_fills(result, originals, quantity, arrival, coefficient, half_life):
    """Reprice recorded levels independently and verify workflow conservation."""
    by_order={str(row['decision_grid_id']):row for row in result['decisions']}
    fill_count=0
    times=np.empty(len(result['fills']), dtype=np.int64)
    shocks=np.empty(len(times))
    half_life_ns=half_life*NS
    with localcontext() as ctx:
        ctx.prec=1024
        spent=prior=D(0)
        cash_limit=quantity*arrival*D('1.01')
        last_ns=-1
        for fill in result['fills']:
            after=originals[str(fill['fill_grid_id'])]
            before=originals[str(fill['decision_grid_id'])]
            order=by_order[str(fill['decision_grid_id'])]
            now=int(after['decision_ns'])
            q=D(fill['filled_quantity_exact'])
            request=D(fill['requested_quantity_exact'])
            assert rr._point(before) and rr._point(after) and rr._true(after['source_continuous_from_previous_row'])
            assert now>last_ns and now==int(before['decision_ns'])+NS
            assert after['source_previous_grid_id']==before['grid_id']
            assert all(str(before[k])==str(after[k]) for k in ('session_id','generation','epoch','episode_id'))
            ask=parse_ask_ladder(after['ask_ladder_json'])
            assert 0<=q<=request==D(order['requested_quantity_exact'])<=D(order['current_cap_exact'])<=25
            assert q<=D(".05")*sum(size for _,size in ask)
            levels=[(D(p),D(x)) for p,x in json.loads(fill['levels_used_json'])]
            shown=dict(ask)
            assert all(0<x<=shown[p] for p,x in levels)
            assert sum((x for _,x in levels),D(0))==q
            # Evaluate the explicit prior-fill sum independently of the
            # simulator recurrence and keep only information known at this fill.
            pressure=float(shocks[:fill_count] @ np.exp2((times[:fill_count]-now)/half_life_ns)) if coefficient else 0.
            raw=sum((p*x for p,x in levels),D(0))
            effective=raw*(1+pressure_bps(pressure)/10000)
            assert math.isclose(float(effective),fill['research_notional'],rel_tol=5e-13,abs_tol=1e-9)
            spent+=effective
            prior+=q
            assert prior<=quantity and spent<=cash_limit+D('0.000001')
            if q>0:
                shock=coefficient*100*float(q/sum(size for _,size in ask[:3]))
                times[fill_count]=now
                shocks[fill_count]=shock
                fill_count+=1
            last_ns=now
        assert D(result['outcome']['executed_quantity_exact'])==prior
        assert math.isclose(float(spent),result['outcome']['research_cash_spent'],rel_tol=5e-13,abs_tol=1e-7)
    return fill_count


def run(task):
    index,deadline,coefficients,half_life,policies,wide_audit=task
    program=PROGRAMS[index]
    start=program['rows'][0]
    pid=program['metadata']['program_id']
    arrive=D(start['midpoint'])
    q=(D(TIER)/arrive).quantize(D('0.000000000001'),rounding=ROUND_FLOOR)
    admissible=rr._capacity(start,q)
    cfg=ReplayConfig(q,deadline,rr.MODE)
    originals={str(row['grid_id']): row for row in program['rows']}
    scan=minute_source_opportunities(program,deadline,rr.MODE) if admissible else None
    cached=None
    if admissible and any(policy in rr.LEARNED for policy in policies):
        cached=rr.prepare_current_provider(provider(TIER,program,releases=RELEASES),originals)
    rows=[]
    for strength in coefficients:
        for policy in policies:
            baseline=BASE[(pid,deadline,policy)]
            assert baseline['admissible']==admissible
            fields=dict(program_id=pid,day=start['day'],deadline_seconds=deadline,policy=policy,
                        coefficient=strength,half_life=half_life,admissible=admissible)
            if not admissible:
                rows.append(dict(fields,completed=False,marked_loss_bp=None,spend=None,
                    shares_filled=None,executed_bp=None,filled_children=None,plan_decisions=0,
                    cash_limited_fills=0,pressure_cash_bp=0.,terminal_grid_id=None,
                    revised_plans=0,orders_changed_vs_zero=False,fill_edges_audited=0))
                continue
            pressure=Pressure(strength,half_life)
            try:
                result=dynamic.simulate_minute_program(program['rows'],policy,cfg,track=rr.TRACK,
                    forecast_provider=cached,program_id=pid,capture_route=program['capture_route'],
                    pressure=pressure)
            except Exception as exc:
                raise RuntimeError(f'Case {index}, {policy}, pressure {strength}, half-life {half_life}') from exc
            out=result['outcome']
            mapping={'spend':'research_cash_spent','shares_filled':'executed_quantity',
                     'executed_bp':'executed_shortfall_bps','completed':'completed',
                     'marked_loss_bp':'marked_shortfall_bps','terminal_grid_id':'terminal_mark_grid_id'}
            row=dict(fields,**{target:out[key] for target,key in mapping.items()})
            if not math.isfinite(row['marked_loss_bp']):
                row['marked_loss_bp']=None
            assert row['terminal_grid_id']==baseline['source_mark_grid_id']
            assert str(out['last_observed_us'])==str(scan['last_observed_us'] or out['start_us'])
            assert all(out[key]==value for key,value in scan['source_counters'].items())
            filled=[(int(fill['fill_ns']),D(fill['filled_quantity_exact']))
                    for fill in result['fills'] if fill['filled_quantity']>0]
            baseline_tape=EXPECTED_FILLS[(pid,deadline,policy)]
            expected=[(round(float(fill[0])) ,float(fill[1])) for fill in baseline_tape]
            actual=[((nano-int(start['decision_ns']))//NS,float(size)) for nano,size in filled]
            differs=len(actual)!=len(expected) or any(t!=t0 or not math.isclose(x,x0,rel_tol=1e-12,abs_tol=1e-10)
                    for (t,x),(t0,x0) in zip(actual,expected))
            if strength==0:
                assert not differs,(pid,policy)
                for key in mapping:
                    if key!='terminal_grid_id':
                        rr.same(row[key],baseline[key],(pid,policy,key))
                for key in rr.DIAGNOSTICS:
                    rr.same(out[key],baseline[key],(pid,policy,key))
                assert pressure.premium_cash==0 and pressure.revised_plans==0
            assert row['spend']<=out['research_cash_budget']+1e-8
            assert math.isclose(out['adverse_bps'],float(pressure.premium_cash)*10000/baseline['arrival_notional'],abs_tol=1e-8)
            edges=0
            if wide_audit or strength in (0,.12,1.):
                edges=audit_fills(result,originals,q,arrive,strength,half_life)
                assert edges==len(filled)
            rows.append(dict(row,filled_children=len(filled),plan_decisions=pressure.plan_decisions,
              cash_limited_fills=pressure.cash_limited_fills,
              pressure_cash_bp=float(pressure.premium_cash)*10000/baseline['arrival_notional'],
              revised_plans=pressure.revised_plans,orders_changed_vs_zero=differs,fill_edges_audited=edges))
    return rows


def main():
    import argparse
    import csv
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=20)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--coefficients',type=float,nargs='+',default=PARAMS)
    p.add_argument('--half-life',type=float,default=30.)
    p.add_argument('--deadline',type=int,default=PRIMARY_DEADLINE)
    p.add_argument('--benchmarks-only',action='store_true')
    p.add_argument('--wide-audit',action='store_true')
    p.add_argument('--output',required=True)
    options=p.parse_args()
    assert options.half_life>0 and all(x>=0 for x in options.coefficients)
    assert len(set(options.coefficients))==len(options.coefficients)
    started=time.monotonic()
    baseline_path = MODEL/'replay-outcomes-1000000.jsonl'
    assert sha(baseline_path)=='16686688ee7c4e33caf2b767acd1b7ff8d52d9e637a23f10702f2b1df153d692'
    for line in baseline_path.read_text().splitlines():
        row=json.loads(line)
        BASE[row['program_id'],row['deadline_seconds'],row['policy']]=row
    tape_path=STUDY/'dollar-impact-20261205/fill-tapes-1000000.jsonl.gz'
    manifest=json.loads((tape_path.parent/'fill_tape_manifest.json').read_text())
    assert sha(tape_path)==manifest['tier_audits'][str(TIER)]['sha256']
    with gzip.open(tape_path,'rt') as handle:
        for row in map(json.loads,handle):
            if int(row['deadline_seconds'])==options.deadline and row['admissible']:
                EXPECTED_FILLS[row['program_id'],int(row['deadline_seconds']),row['policy']]=row['fills']
    _,cohort=source_cohort()
    PROGRAMS.extend(cohort['programs'])
    with (MODEL/'fit_1000000_release_schedule.csv').open() as handle:
        days=tuple(row['day'] for row in csv.DictReader(handle))
    global RELEASES
    if not options.benchmarks_only:
        RELEASES=rr.sealed_releases(TIER,days)
        load_points()
    policies=ALL_POLICIES[:2] if options.benchmarks_only else ALL_POLICIES
    indices=[14,28,44] if options.smoke else list(range(len(PROGRAMS)))
    tasks=[(i,options.deadline,tuple(options.coefficients),options.half_life,policies,options.wide_audit) for i in indices]
    output=HERE/options.output
    output.mkdir(exist_ok=False,mode=0o700)
    status=output/'replay_manifest.json'
    progress=output/'progress.json'
    print(f'{len(tasks)} starts, {len(options.coefficients)} strengths, {len(policies)} policies, {options.workers} workers',flush=True)
    with mp.get_context('fork').Pool(options.workers) as pool, (output/'scenarios.running.jsonl').open('w') as handle:
        count=0
        for i,rows in enumerate(pool.imap_unordered(run,tasks),1):
            for row in rows:
                handle.write(json.dumps(row,allow_nan=False)+'\n')
            count+=len(rows)
            handle.flush()
            save(progress,dict(complete=i,total=len(tasks),rows=count,seconds=round(time.monotonic()-started,1)))
            if i%5==0 or i==len(tasks):
                print(f'{i}/{len(tasks)} starts, {count} outcomes, {time.monotonic()-started:.0f}s',flush=True)
    (output/'scenarios.running.jsonl').replace(output/'scenarios.jsonl')
    assert count==len(tasks)*len(options.coefficients)*len(policies)
    save(status,dict(target_dollars=TIER,deadline_seconds=options.deadline,coefficients=options.coefficients,
         half_life=options.half_life,starts=len(tasks),policies=list(policies),outcomes=count,
         execution='Original guarded-discrete replay, same frozen release gate, top-three depth shocks added only after eligible positive fills',
         accounting='Observed terminal midpoint stays fixed. Cash affordability uses pressure-adjusted prices and floors binding affordability and paced division to 10^-48 units under positive coefficients, preserving the hard cap.',
         planner='Original milestone grid with inherited decayed pressure. Refines by feasible whole-lot pair exchanges to account for cross-child interaction using current top-three depth; not globally optimized.',
         code_sha256=sha(__file__),base_engine_sha256=engine_sha256,optimizer_sha256=optimizer_sha256,
         dynamic_engine_sha256=dynamic_sha,baseline_sha256=sha(baseline_path),baseline_fill_tape_sha256=sha(tape_path),
         result_sha256=sha(output/'scenarios.jsonl'),seconds=time.monotonic()-started))

if __name__=='__main__':
    main()
