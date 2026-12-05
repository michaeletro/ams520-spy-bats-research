import os
from pathlib import Path
import hashlib,json,sys

ROOT=Path(os.environ.get("SPY_BATS_REPO_ROOT", Path(__file__).resolve().parents[2]))
BASE=Path(__file__).resolve().parent
PARENT=Path(os.environ.get('SPY_BATS_LONG_DEADLINE_PACKAGE', BASE.parent/'SPY_BATS_Long_Deadline_Purchasing_2026-11-15'))
OLD_BASE=BASE.parent/'long-deadline-purchasing-20261115'
PREPARED=BASE.parent/'gap-aware-purchasing-20261115/prepared'
PROTOCOL='06ac853c8674e4a7bbb6f372530381ac7d7f6da3c8da68960e9e68daa3cc1c4b'
OLD_PROTOCOL='3fdc512670c9ca2065412ed3075bcdad0aec20fd143ff778a6241c333aadc983'
MODEL_PROTOCOL='a18a62027279836aa93b8e64eb54e371ee386bebab16bcff2812b2d90318c47d'
EXPORT=BASE.parent/'daily-snapshot-matrix-20261115/exports'
EXPORT_SHA='6087d1fd1ce0d12b329c26ad496c15afe273347f712e8a01825869ff5ace04f3'
PARENT_INDEX_SHA='fb539edc5ffff2c5af68f7a5504479a11b16f929b510ee83e836c661be82e11c'
sys.path.insert(0,str(ROOT/'research/liquidity_aware_hedging'));sys.dont_write_bytecode=True
from orderbook import long_deadline_forecasts as forecasts
from orderbook.daily_gap_data import load_gap_daily_source
from orderbook.minute_source import build_minute_source_cohort
from orderbook.daily_gap_purchasing import _point

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name('.'+path.name+'.new');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)
def verify(folder,wanted=None):
    folder=Path(folder);digest=sha(folder/'manifest.json')
    if wanted is not None:assert digest==wanted,'Pinned package manifest changed'
    m=json.loads((folder/'manifest.json').read_text());assert str(m['status']).startswith('complete')
    for rel,a in m['artifacts'].items():
        p=folder/rel;assert p.resolve().is_relative_to(folder.resolve()) and not p.is_symlink()
        assert p.stat().st_size==a['bytes'] and sha(p)==a['sha256'],str(p)
    return m
def protocol():
    path=BASE/'design/frozen_protocol_v1.json';assert sha(path)==PROTOCOL
    p=json.loads(path.read_text());assert p['status']=='frozen_before_any_minute_policy_outcomes'
    for rel,d in p['source_module_sha256'].items():assert sha(ROOT/rel)==d,rel
    for rel,d in p['source']['old_tested_source_sha256'].items():assert sha(ROOT/rel)==d,rel
    assert sha(PARENT/'study_index.json')==PARENT_INDEX_SHA
    assert sha(PARENT/'DELIVERY_MANIFEST.json')==p['source']['previous_delivery_manifest_sha256']
    return p
def source_cohort():
    p=protocol();s=load_gap_daily_source(EXPORT,expected_manifest_sha256=EXPORT_SHA)
    c=build_minute_source_cohort(s['daily_frames'],sessions=s['sessions'])
    assert len(c['programs'])==p['cohort']['common_programs']==53
    assert list(c['parameters']['selected_counts_by_day'].values())==p['cohort']['per_day']
    assert c['parameters']['capture_route_id']==p['cohort']['capture_route_id']
    return s,c
def potential_points(programs):
    points={}
    for program in programs:
        for row in program['rows']:
            if not _point(row):continue
            identity=forecasts._identity(row);gid=identity['grid_id']
            assert gid not in points or points[gid]==identity
            points[gid]=identity
    return points

class MinuteForecastCache:
    """Pinned old surfaces plus a disjoint additive current-point cache."""
    def __init__(self,quantity,folder):
        self.quantity=float(quantity);folder=Path(folder);m=verify(folder)
        assert m['protocol_sha256']==PROTOCOL and m['quantity']==self.quantity
        assert m['new_fits']==m['policy_outcomes']==0
        assert m['actual_prediction_parity']['status']=='passed' and m['actual_prediction_parity']['all_arrays_exact']
        parent=OLD_BASE/'forecasts'/f'Q{int(quantity)}'/'cache'
        self.parent=forecasts.FrozenForecastCache(parent,expected_manifest_sha256=m['parent_cache_manifest_sha256'],protocol_sha256=OLD_PROTOCOL)
        self.supplement=forecasts.FrozenForecastCache(folder/'supplement',expected_manifest_sha256=m['supplement_manifest_sha256'],protocol_sha256=PROTOCOL) if m['supplement_manifest_sha256'] else None
        assert self.parent.quantity==self.quantity
        if self.supplement:
            assert self.supplement.quantity==self.quantity
            for tr in forecasts.TRACKS:
                assert not set(self.parent.points[tr]).intersection(self.supplement.points[tr]),'Caches must be disjoint'
        self.manifest_sha256=sha(folder/'manifest.json')
    def _cache(self,row,track,quantity):
        if float(quantity)!=self.quantity or track not in forecasts.TRACKS:raise ValueError('Frozen target/track changed')
        gid=str(row['grid_id'])
        if gid in self.parent.points[track]:return self.parent
        if self.supplement and gid in self.supplement.points[track]:return self.supplement
        raise ValueError('Current point was not prepared before replay: '+gid)
    def __call__(self,row,*,track,quantity):
        return self._cache(row,track,quantity)(row,track=track,quantity=quantity)
    def gate(self,row,*,track,quantity):
        return self._cache(row,track,quantity).gate(row,track=track,quantity=quantity)
