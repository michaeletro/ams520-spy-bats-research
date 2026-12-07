
"""Paired historical Q200 replay with a touch-origin cost inside the frozen planner."""
import argparse
from functools import partial
import os
from pathlib import Path
import gzip
import hashlib
import inspect
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

BASE = Path(os.environ.get("SPY_BATS_PRIVATE_STUDIES", Path.home() / "orderbook-analysis")) / "minute-deadline-purchasing-20261115"
THIS = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
os.environ.setdefault("SPY_BATS_REPO_ROOT", str(Path(__file__).resolve().parents[3]))
import minute_study_support as frozen
from orderbook import long_deadline_optimizer as kernel
from orderbook import minute_deadline_purchasing as replay

ORIGINAL = replay.optimize_long_deadline_plan
old_source = inspect.getsource(ORIGINAL)
original_expression = 'increment=float(Q)*(np.interp(right,u,E[h])-np.interp(left,u,E[h])[row])'
new_expression = 'increment=float(Q)*np.interp(q_fraction,u,E[h])'
original_boundary = '    right=np.asarray([e[3] for e in edges])'
new_source = old_source.replace(original_expression, new_expression)
new_source = new_source.replace(original_boundary,original_boundary+'\n    q_fraction=q_float/float(Q)')
assert old_source.count(original_expression) == 1 and old_source.count(original_boundary)==1
compiled = dict(ORIGINAL.__globals__)
exec(compile(new_source, str(THIS/'touch_optimizer_runtime.py'), 'exec'), compiled)
TOUCH = compiled['optimize_long_deadline_plan']
RULES = {'original_parent_increment': ORIGINAL, 'child_from_touch': TOUCH}
DEADLINES = [300,600,900,1800]
TRACKS = ['discrete_snapshot','strict_history']
MODES = ['segment_resume_same_run_epoch','strict_stop']
CONTROL = ['fastest_feasible','twap']
MODEL = [p for p in replay.POLICIES if p not in CONTROL]
assert len(MODEL)==7
PROGRAMS = {}
CACHE = None

def atomic_csv(frame, destination):
    temporary=destination.with_name(destination.name+'.partial')
    frame.to_csv(temporary,index=False,compression='gzip')
    temporary.replace(destination)

def run(task):
    rule, deadline, mode, track, user_index = task
    program=PROGRAMS[user_index]
    pid=program['metadata']['program_id']
    replay.optimize_long_deadline_plan = RULES[rule]
    config = replay.MinuteDeadlineConfig(quantity=200.,deadline_seconds=deadline,operational_mode=mode)
    policies = MODEL if rule=='child_from_touch' else replay.POLICIES
    values=[]; fill_values=[]
    terminal, = [x for x in [replay.minute_source_opportunities(program,deadline,mode)['actual_terminal_row']]]
    for policy in policies:
        answer = replay.simulate_minute_program(program['rows'],policy,config,track=track,
            forecast_provider=CACHE,program_id=pid,risk_bps=0.,fee_per_child=0.,capture_route=program['capture_route'])
        outcome = answer['outcome']
        fills = answer['fills']
        outcome['cost_rule']=rule
        outcome['positive_fills']=sum(f['filled_quantity']>0 for f in fills)
        outcome['walking_fills']=sum(f['walking_notional']>0 for f in fills)
        assert outcome['qualified_terminal_quote_available']==(terminal is not None)
        assert outcome['terminal_mark_grid_id']==(terminal['grid_id'] if terminal else '')
        assert outcome['research_cash_spent']<=outcome['research_cash_budget']
        values.append(outcome)
    target=THIS/'batches'/f'{rule}/{deadline}/{mode}/{track}'
    target.mkdir(parents=True,exist_ok=True)
    atomic_csv(pd.DataFrame(values),target/f'{user_index:02d}.csv.gz')
    return rule,deadline,mode,track,user_index

def main():
    global CACHE,PROGRAMS
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    a=parser.parse_args()
    start=time.monotonic()
    proof=json.loads((BASE/'software_validation.json').read_text())
    assert proof['passed'] and proof['protocol_sha256']==frozen.PROTOCOL
    for rel in ('minute_deadline_purchasing.py','long_deadline_optimizer.py','long_deadline_purchasing.py'):
        entry='research/liquidity_aware_hedging/orderbook/'+rel
        assert frozen.sha(frozen.ROOT/entry)==proof['source_sha256'][entry],entry
    _,cohort=frozen.source_cohort()
    PROGRAMS={i:p for i,p in enumerate(cohort['programs'])}
    assert len(PROGRAMS)==53
    CACHE=frozen.MinuteForecastCache(200.,BASE/'forecasts/Q200')
    print(json.dumps({'phase':'inputs_verified','starts':len(PROGRAMS),'dates':len(cohort['parameters']['selected_counts_by_day']),
                      'input_seconds':time.monotonic()-start,'cache_manifest':CACHE.manifest_sha256}),flush=True)
    # One original replay on every date at every deadline in the primary configuration.
    samples={}
    for i,p in PROGRAMS.items():
        samples.setdefault(p['metadata']['day'],i)
    assert len(samples)==8
    group=lambda m,t: [('child_from_touch',deadline,m,t,i)
                     for i in PROGRAMS for deadline in DEADLINES]
    primary_mode,primary_track=MODES[0],TRACKS[0]
    primary=group(primary_mode,primary_track)
    ordinary=[('original_parent_increment',deadline,primary_mode,primary_track,i)
              for i in samples.values() for deadline in DEADLINES]
    # Verify old and new in parallel while keeping primary first.
    pending=[]
    for step, t in enumerate(primary):
        pending.append(t)
        if step < len(ordinary)*4 and step%4==0:
            pending.append(ordinary[step//4])
    for mode,track in [(MODES[0],TRACKS[1]),(MODES[1],TRACKS[0]),(MODES[1],TRACKS[1])]:
        pending.extend(group(mode,track))
    pending=[p for p in pending if not (THIS/'batches'/f'{p[0]}/{p[1]}/{p[2]}/{p[3]}/{p[4]:02d}.csv.gz').exists()]
    configurations={}
    with threadpool_limits(limits=1):
        pool=mp.get_context('fork').Pool(processes=a.workers)
        try:
            for count,job in enumerate(pool.imap_unordered(run,pending),1):
                k=job[:4]
                configurations[k]=configurations.get(k,0)+1
                if count%10==0 or count==len(pending):
                    print(json.dumps({'phase':'replay','done':count,'queued':len(pending),'latest':job,
                        'seconds':round(time.monotonic()-start,1),
                        'completed_by_configuration':{'|'.join(map(str,k)):v for k,v in configurations.items()}}),flush=True)
        finally:
            pool.close()
            pool.join()
    print(json.dumps({'phase':'scans_complete','seconds':time.monotonic()-start}),flush=True)

if __name__=='__main__':
    main()
