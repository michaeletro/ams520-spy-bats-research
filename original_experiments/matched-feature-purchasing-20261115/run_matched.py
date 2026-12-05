"""Analyze only sealed saved outcomes after additive-engine fixtures pass."""
import os
from pathlib import Path
import argparse,json,hashlib,importlib.util,sys,time,shutil
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
PARENT=Path(os.environ.get('SPY_BATS_MINUTE_PACKAGE', BASE.parent/'SPY_BATS_Minute_Deadline_Purchasing_2026-11-15'))
PROTO='fa9c18b63fdaccd947a3fa0321a949c88e11356580f944b0e51bb795c876d2d4'
SOURCE='8c75bbfeca53b5691299f4b9dd78bc10dea0b6d88ce27c751c099798ad4595ab'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj);return obj
parser=argparse.ArgumentParser();parser.add_argument('--engine-sha256',required=True);parser.add_argument('--tests-proof',type=Path,required=True);parser.add_argument('--tests-sha256',required=True);a=parser.parse_args()
assert sha(BASE/'protocol.json')==PROTO and sha(BASE/'input_snapshot/manifest.json')==SOURCE
assert sha(BASE/'matched_engine.py')==a.engine_sha256 and sha(a.tests_proof)==a.tests_sha256
proof=json.loads(a.tests_proof.read_text());assert str(proof['status']).startswith('passed'),proof['status']
assert sha(PARENT/'study_index.json')=='d2e546b83cb7fa74fc63b48a3b247c5efe23c8fb5857d64a669a79322836530b'
assert sha(PARENT/'DELIVERY_MANIFEST.json')=='242a611eca480295d65b2ad54fcb16e5584c5302023d3171ecfb80fa6a3a069e'
software=json.loads((PARENT/'validation/software_validation.json').read_text());repo=Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[2]))
for rel,digest in software['source_sha256'].items():assert sha(repo/rel)==digest,rel
reader=module('matched_source_reader',BASE/'load_minute_study.py')
source=reader.SealedFolder(BASE/'input_snapshot',SOURCE)
data=source.table('all_started_cases');assert len(data)==38160
exact=reader.verify_exact_identities(data)
engine=module('matched_engine',BASE/'matched_engine.py')
print(json.dumps(dict(phase='sealed_source_and_software_verified',rows=len(data),source_sha256=SOURCE)),flush=True)
start=time.monotonic();tables=engine.analyze(data)
assert sha(BASE/'matched_engine.py')==a.engine_sha256
out=BASE/'results';assert not out.exists();out.mkdir();artifacts={};metatables={}
for name,frame in tables.items():
    p=out/(name+'.csv.gz');frame.to_csv(p,index=False,compression={'method':'gzip','mtime':0})
    artifacts[p.name]=dict(bytes=p.stat().st_size,sha256=sha(p));metatables[name]=dict(rows=len(frame),columns=list(frame.columns))
manifest=dict(status='complete_exact_matched_feature_purchasing_reanalysis',protocol_sha256=PROTO,source_snapshot_manifest_sha256=SOURCE,parent_index_sha256=sha(PARENT/'study_index.json'),implementation_sha256=a.engine_sha256,fixture_proof_sha256=a.tests_sha256,source_exact_validation=exact,source_rows=len(data),source_starts=53,source_dates=8,quantities=[100,150,200,225,250],deadlines_seconds=[300,600,900,1800],new_models=0,new_policy_replays=0,quality_checks_relaxed=False,elapsed_seconds=time.monotonic()-start,tables=metatables,artifacts=artifacts)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');shutil.copytree(out,B/'data/results')
print(json.dumps(dict(status=manifest['status'],results_manifest_sha256=sha(out/'manifest.json'),tables={k:v['rows'] for k,v in metatables.items()},elapsed_seconds=manifest['elapsed_seconds'])),flush=True)
