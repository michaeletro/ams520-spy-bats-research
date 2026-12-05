import os
from pathlib import Path
import sys,json,hashlib,datetime,secrets,dataclasses,joblib,platform
import numpy as np
import pandas as pd
ROOT=Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(ROOT/'research/liquidity_aware_hedging'))
sys.dont_write_bytecode=True
from orderbook.slope_chronology import load_chronological_cache
from orderbook.all_date_static_cost import run_all_date_static_cost
from orderbook.cost_slope_ablation import predict_ablation_curves
BASE=Path(__file__).resolve().parent
CACHE=BASE/'chronological-cache/6be7452817a0b71e-L10-step1-age5-Q100-77984c2c9b'
EXPECTED='d21eab5e0027c40de61eb8c494fb50f2769479ac27b9bbc965a985a7763f34d1'
PROTOCOL=BASE/'all-data-comparison-design-20261114.json'
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(PROTOCOL)=='409e1b798618585b03909995ac0e2896e66efcfd52c04c950c21e2e6fae5e074'
SOURCE_NAMES=['all_date_static_cost.py','cost_slope_ablation.py','cost_curve_models.py','cost_curve_data.py','cost_model_study.py','slope_chronology.py']
HASHES={name:sha(ROOT/'research/liquidity_aware_hedging/orderbook'/name) for name in SOURCE_NAMES}
OUT=BASE/'all-date-static-results'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+secrets.token_hex(3))
OUT.mkdir(parents=True,exist_ok=False)
(OUT/'source_code_sha256.json').write_text(json.dumps(HASHES,indent=2)+'\n')
(OUT/'pre_outcome_design.json').write_bytes(PROTOCOL.read_bytes())
cache=load_chronological_cache(CACHE,expected_fingerprint=EXPECTED)
def clean(v):
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,Path):return str(v)
 if dataclasses.is_dataclass(v):return dataclasses.asdict(v)
 raise TypeError(type(v).__name__)
def progress(item):
 item=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**item)
 with (OUT/'progress.jsonl').open('a') as stream:stream.write(json.dumps(item,default=clean)+'\n')
try:
 result=run_all_date_static_cost(cache['frames'],progress=progress)
 assert result['status']=='evaluated'
 rows={}
 for name,table in result['tables'].items():
  filename=name+('.csv.gz' if len(table)>10000 else '.csv')
  table.to_csv(OUT/filename,index=False)
  rows[filename]=len(table)
 for fold,arrays in result['prediction_arrays'].items():
  np.savez_compressed(OUT/(fold+'.npz'),**arrays)
 joblib.dump(result['models'],OUT/'fitted_static_models.joblib',compress=3)
 reloaded=joblib.load(OUT/'fitted_static_models.joblib')
 tests=[]
 for fold,model in reloaded.items():
  source=result['tables']['test_states'];probe=source[source.fold_id.eq(fold)].head(20)
  before=predict_ablation_curves(result['models'][fold],probe)
  after=predict_ablation_curves(model,probe)
  for name in before:
   error=float(np.max(np.abs(before[name]-after[name])))
   assert error==0
   tests.append(dict(fold_id=fold,model=name,origins=len(probe),maximum_absolute_difference=error))
 pd.DataFrame(tests).to_csv(OUT/'model_reload_checks.csv',index=False)
 params=dict(result['parameters'],dataset_audit=result['dataset_audit'],cache_fingerprint=EXPECTED,
  source_fingerprint=cache['metadata']['config']['source_fingerprint'],code_sha256=HASHES,
  original_protocol_sha256=sha(PROTOCOL),python=platform.python_version(),
  source_preservation='exact frozen cache hashes and original export stat identities; fresh native API unavailable')
 (OUT/'analysis_parameters.json').write_text(json.dumps(params,indent=2,default=clean)+'\n')
 (OUT/'chronology_provenance.json').write_text(json.dumps(cache['metadata'],indent=2,default=clean)+'\n')
 for name,wanted in HASHES.items():assert sha(ROOT/'research/liquidity_aware_hedging/orderbook'/name)==wanted
 checked=load_chronological_cache(CACHE,expected_fingerprint=EXPECTED)
 assert checked['metadata']['fingerprint']==EXPECTED
 artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir() if p.is_file() and p.name!='progress.jsonl'}
 (OUT/'manifest.json').write_text(json.dumps(dict(status='completed',artifacts=artifacts,row_counts=rows),indent=2)+'\n')
 print('SAVED_ALL_DATE_STATIC_RESULTS',OUT,flush=True)
 print(result['tables']['pooled_metrics'][['model','states','days','rmse_average_cost_bps']].to_json(orient='records'),flush=True)
except Exception:
 import traceback
 (OUT/'failure.txt').write_text(traceback.format_exc())
 raise
