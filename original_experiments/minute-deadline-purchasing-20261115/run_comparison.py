"""All prespecified minute deadlines/modes from preserved source and models."""
from pathlib import Path
import argparse,gzip,json,time
from collections import Counter
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from minute_study_support import *
from orderbook import minute_deadline_purchasing as sim
from orderbook.daily_gap_purchasing import _capacity

COMMON=['program_id','partition','track','policy','day','operational_mode','deadline_seconds','forecast_seconds','history_seconds','planner_contract','arithmetic_policy','target_quantity','risk_bps','fee_per_child']
FALLBACK={'capture_events':COMMON+['event','reason','session_id','observed_ns','observed_us','fill_inferred','clock_rebased'],
 'cancellations':COMMON+['decision_grid_id','decision_ns','required_fill_ns','detected_grid_id','detected_ns','cancelled_quantity_exact','cancelled_quantity','reason','fill_inferred']}
class Stream:
    def __init__(self,path,kind):
        self.path=path;self.kind=kind;path.parent.mkdir(parents=True,exist_ok=True);self.handle=gzip.open(path,'wt');self.rows=0;self.columns=None
    def write(self,frame):
        if frame.empty:return
        if self.columns is None:self.columns=list(frame.columns)
        assert set(self.columns)==set(frame.columns),str(self.path)
        frame.loc[:,self.columns].to_csv(self.handle,index=False,header=self.rows==0);self.rows+=len(frame);self.handle.flush()
    def close(self):
        if self.columns is None:
            self.columns=FALLBACK.get(self.kind,COMMON)
            pd.DataFrame(columns=self.columns).to_csv(self.handle,index=False)
        self.handle.close();self.path.chmod(0o600)

def case_fields(program,T,mode,cache,track,Q,scan):
    start=program['rows'][0];begin=int(start['decision_us'])-10_000_000
    counts=dict(case_model_eligible_snapshots=0,case_feature_qualified_snapshots=0,case_causal_model_available_snapshots=0)
    for row in scan['eligible_current_rows']:
        gate=cache.gate(row,track=track,quantity=float(Q))
        counts['case_model_eligible_snapshots']+=bool(gate['available'] and _capacity(row,float(Q)))
        counts['case_feature_qualified_snapshots']+=bool(gate['feature_available'])
        counts['case_causal_model_available_snapshots']+=bool(gate['model_available'])
        if gate.get('feature_start_us'):begin=min(begin,int(gate['feature_start_us']))
    first=cache.gate(start,track=track,quantity=float(Q));observed=scan['observed_rows'];terminal=scan['actual_terminal_row']
    last=int(scan['last_observed_us'] or start['decision_us'])
    return dict(counts,case_model_eligible=counts['case_model_eligible_snapshots']>0,
        component_history_start_us=str(begin),component_end_us=str(max(int(start['decision_us'])+T*1_000_000,last)),
        case_slope_regime=first.get('slope_regime','unclassified'),case_partial_observed_tail=terminal is None,
        case_observed_rows=len(observed),case_invalid_observed_rows=sum(not sim._point(r) for r in observed),
        case_native_generation_break_edges=sum(str(a['generation'])!=str(b['generation']) for a,b in zip(observed,observed[1:])),
        case_source_stop_reason=scan['stop_reason'],case_source_terminal_grid_id=terminal['grid_id'] if terminal else '',
        anchor_deadline_seconds=1800,source_case_evidence='policy_independent_original_route_clock_and_current_capacity_only')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quantity',type=int,required=True,choices=[100,150,200,225,250]);a=parser.parse_args()
    protocol();started=time.monotonic();runner_sha=sha(Path(__file__));common_sha=sha(BASE/'minute_study_support.py')
    proof=json.loads((BASE/'software_validation.json').read_text());assert proof['passed'] and proof['tests']>=731 and proof['failures']==proof['errors']==0
    assert proof['protocol_sha256']==PROTOCOL
    for rel,wanted in proof['source_sha256'].items():assert sha(ROOT/rel)==wanted,rel
    cache_folder=BASE/'forecasts'/f'Q{a.quantity}';assert not(cache_folder/'failure.json').exists()
    cache=MinuteForecastCache(a.quantity,cache_folder);source,cohort=source_cohort();programs=cohort['programs']
    target=BASE/'simulations'/f'Q{a.quantity}';assert not target.exists();target.mkdir(parents=True,mode=0o700);writers=[]
    def progress(**item):
        item.update(quantity=a.quantity,elapsed_seconds=time.monotonic()-started)
        with (target/'progress.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
        save(target/'status.json',dict(status='running',**item));print(json.dumps(item),flush=True)
    try:
        pd.DataFrame([p['metadata'] for p in programs]).to_csv(target/'programs.csv',index=False)
        scans={};support={};support_rows=[]
        for T in [300,600,900,1800]:
            for mode in sim.MODES:
                for p in programs:
                    pid=p['metadata']['program_id'];scan=sim.minute_source_opportunities(p,T,mode);scans[(T,mode,pid)]=scan
                    for track in ['strict_history','discrete_snapshot']:
                        fields=case_fields(p,T,mode,cache,track,a.quantity,scan);support[(T,mode,track,pid)]=fields
                        support_rows.append(dict(deadline_seconds=T,operational_mode=mode,track=track,program_id=pid,**fields))
        pd.DataFrame(support_rows).to_csv(target/'case_model_opportunities.csv.gz',index=False)
        progress(phase='source_models_and_policy_independent_opportunities_verified',programs=53)
        gate=Stream(target/'used_forecast_gate_audit.csv.gz','forecast_gates');writers.append(gate);seen=set()
        def provider(row,*,track,quantity):
            answer=cache(row,track=track,quantity=quantity);key=(track,str(row['grid_id']),str(answer.get('release_id','')))
            if key not in seen:
                seen.add(key);meta=cache.gate(row,track=track,quantity=quantity)
                fields=('available','model_available','feature_available','reason','evaluation_role','release_id','feature_start_us','availability_label_us','virtual_fit_finished_us','release_decision_us','strict_history_eligible','slope_regime')
                gate.write(pd.DataFrame([{**{k:meta.get(k) for k in fields},'track':track,'target_quantity':quantity,'grid_id':str(row['grid_id']),
                    'decision_us':str(row['decision_us']),'forecast_preparation_manifest_sha256':cache.manifest_sha256}]))
            return answer
        specs=[]
        for T in [300,600,900,1800]:
            for mode in sim.MODES:
                for track in ['strict_history','discrete_snapshot']:
                    label=f'D{T}/{mode}/{track}/risk0_fee0';group={kind:Stream(target/label/(kind+'.csv.gz'),kind) for kind in ['outcomes','decisions','fills','cancellations','capture_events']}
                    writers.extend(group.values());specs.append((T,mode,track,label,group))
        actual_checks=0
        for first in range(0,len(programs),4):
            batch=programs[first:first+4]
            for T,mode,track,label,group in specs:
                cfg=sim.MinuteDeadlineConfig(quantity=float(a.quantity),deadline_seconds=T,operational_mode=mode)
                result=sim.run_minute_program_batch(batch,config=cfg,track=track,forecast_provider=provider,risk_bps=0.,fee_per_child=0.)
                out=result['outcomes'];assert len(out)==len(batch)*9
                for _,row in out.iterrows():
                    scan=scans[(T,mode,row.program_id)];terminal=scan['actual_terminal_row']
                    assert bool(row.qualified_terminal_quote_available)==(terminal is not None)
                    assert str(row.terminal_mark_grid_id)==(str(terminal['grid_id']) if terminal else '')
                    assert str(row.last_observed_us)==str(scan['last_observed_us'] or row.start_us)
                    for field,count in scan['source_counters'].items():assert int(row[field])==count,(row.program_id,T,mode,field,row[field],count)
                    actual_checks+=1
                for field in next(iter(support.values())):
                    out[field]=out.program_id.map({p['metadata']['program_id']:support[(T,mode,track,p['metadata']['program_id'])][field] for p in batch})
                for kind,table in result.items():
                    if not table.empty:table['cohort_scope']='shared_1800_second_nonoverlap_canonical_53_starts'
                    group[kind].write(table)
                progress(phase='simulate_batch',deadline_seconds=T,operational_mode=mode,track=track,programs_finished=min(first+len(batch),53),total_programs=53)
        for writer in writers:writer.close()
        tables={w.path.relative_to(target).as_posix():{'rows':w.rows,'columns':w.columns or []} for w in writers}
        total=sum(v['rows'] for k,v in tables.items() if k.endswith('/outcomes.csv.gz'));assert total==actual_checks==7632
        protocol();assert sha(Path(__file__))==runner_sha and sha(BASE/'minute_study_support.py')==common_sha
        for rel,wanted in proof['source_sha256'].items():assert sha(ROOT/rel)==wanted,rel
        save(target/'parameters.json',{'protocol_sha256':PROTOCOL,'quantity':a.quantity,'programs':53,'policy_outcomes':total,
            'software_validation_sha256':sha(BASE/'software_validation.json'),'source_sha256':proof['source_sha256'],
            'source_export_manifest_sha256':EXPORT_SHA,'forecast_preparation_manifest_sha256':cache.manifest_sha256,
            'runner_sha256':runner_sha,'support_sha256':common_sha,'source_only_actual_outcome_checks':actual_checks,
            'new_fits':0,'raw_database_opened':False,'broker_contacted':False})
        save(target/'status.json',{'status':'complete','quantity':a.quantity,'policy_outcomes':total,'elapsed_seconds':time.monotonic()-started})
        artifacts={p.relative_to(target).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(target.rglob('*')) if p.is_file() and p.name!='manifest.json'}
        save(target/'manifest.json',{'status':'completed_minute_policy_replay','protocol_sha256':PROTOCOL,'quantity':a.quantity,'tables':tables,'artifacts':artifacts})
        print(json.dumps({'status':'complete','quantity':a.quantity,'outcomes':total,'seconds':time.monotonic()-started,'manifest_sha256':sha(target/'manifest.json')}),flush=True)
    except BaseException as e:
        for writer in writers:
            try:writer.close()
            except Exception:pass
        save(target/'failure.json',{'status':'failed','type':type(e).__name__,'message':str(e),'elapsed_seconds':time.monotonic()-started});raise

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
