"""Sealed minute-deadline outcomes to dated fastest-reference inference."""
from pathlib import Path
import argparse,dataclasses,datetime,json,math,time
import numpy as np,pandas as pd
from minute_study_support import *
from orderbook.minute_inference import analyze_minute_purchasing,MinuteInferenceConfig,SCENARIO

def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

def read_outcome_csv(path):
    header=pd.read_csv(path,nrows=0).columns
    dtype={name:'string' for name in header if name.endswith(('_id','_ns','_us','_exact')) or name in ['day','track','policy','operational_mode','arithmetic_policy']}
    frame=pd.read_csv(path,dtype=dtype,float_precision='round_trip')
    # Empty textual CSV evidence is an empty string, not a pandas NA object.
    # Numeric missing prices/costs remain NaN; no row, flag or amount changes.
    frame[list(dtype)]=frame[list(dtype)].fillna('')
    return frame

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quantity',type=int,required=True,choices=[100,150,200,225,250]);a=parser.parse_args()
    protocol();started=time.monotonic();runner_sha=sha(Path(__file__))
    proof=json.loads((BASE/'software_validation.json').read_text());assert proof['passed'] and proof['failures']==proof['errors']==0
    for rel,wanted in proof['source_sha256'].items():assert sha(ROOT/rel)==wanted,rel
    source=BASE/'simulations'/f'Q{a.quantity}';m=verify(source)
    assert m['protocol_sha256']==PROTOCOL and m['quantity']==a.quantity and not (source/'failure.json').exists()
    frames=[]
    for rel,meta in m['tables'].items():
        if not rel.endswith('/outcomes.csv.gz'):continue
        p=source/rel;frame=read_outcome_csv(p);assert len(frame)==meta['rows']==477
        frames.append(frame)
    outcomes=pd.concat(frames,ignore_index=True);assert len(frames)==16 and len(outcomes)==7632
    expected={(mode,tr,float(a.quantity),0.,0.,T) for mode in ['strict_stop','segment_resume_same_run_epoch'] for tr in ['strict_history','discrete_snapshot'] for T in [300,600,900,1800]}
    assert set(outcomes[list(SCENARIO)].itertuples(index=False,name=None))==expected
    for _,g in outcomes.groupby(list(SCENARIO)):
        assert len(g)==477 and g.program_id.nunique()==53 and g.policy.nunique()==9 and g.day.nunique()==8
        assert g.groupby('program_id').policy.nunique().eq(9).all()
    target=BASE/'inference'/f'Q{a.quantity}';assert not target.exists();target.mkdir(parents=True,mode=0o700)
    print(json.dumps({'phase':'validated_exact_saved_outcomes','quantity':a.quantity,'outcomes':len(outcomes)}),flush=True)
    try:
        cfg=MinuteInferenceConfig();assert cfg.bootstrap_seed==20261115 and cfg.bootstrap_replicates==5000
        result=analyze_minute_purchasing(outcomes,config=cfg);table_info={}
        for name,table in result['tables'].items():
            table.to_csv(target/(name+'.csv.gz'),index=False)
            table_info[name]={'rows':len(table),'columns':list(table.columns)}
        protocol();assert sha(Path(__file__))==runner_sha
        for rel,wanted in proof['source_sha256'].items():assert sha(ROOT/rel)==wanted
        save(target/'parameters.json',clean({'protocol_sha256':PROTOCOL,'quantity':a.quantity,'software_validation_sha256':sha(BASE/'software_validation.json'),
            'inference':result['parameters'],'input_manifest_sha256':sha(source/'manifest.json'),'runner_sha256':runner_sha,
            'source_sha256':proof['source_sha256'],'no_policy_outcomes_altered':True,'no_new_fits':True}))
        artifacts={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(target.iterdir()) if p.is_file()}
        save(target/'manifest.json',{'status':'completed_minute_fastest_reference_inference','protocol_sha256':PROTOCOL,'quantity':a.quantity,
            'input_manifest_sha256':sha(source/'manifest.json'),'elapsed_seconds':time.monotonic()-started,'tables':table_info,'artifacts':artifacts})
        print(json.dumps({'status':'complete','quantity':a.quantity,'manifest_sha256':sha(target/'manifest.json'),'seconds':time.monotonic()-started}),flush=True)
    except BaseException as e:
        save(target/'failure.json',{'status':'failed','type':type(e).__name__,'message':str(e),'elapsed_seconds':time.monotonic()-started});raise

if __name__=='__main__':main()
