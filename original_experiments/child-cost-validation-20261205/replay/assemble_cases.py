
"""Verify the original path against sealed results and assemble matched case records."""
import os
from pathlib import Path
import hashlib
import json
import pandas as pd
from pandas.testing import assert_frame_equal

HERE=Path(__file__).resolve().parent
ARCHIVE=Path(os.environ.get("SPY_BATS_PRIVATE_STUDIES", Path.home() / "orderbook-analysis")) / "minute-deadline-purchasing-20261115/simulations/Q200"
ORIG='original_parent_increment'
TOUCH='child_from_touch'
MODES=('segment_resume_same_run_epoch','strict_stop')
TRACKS=('discrete_snapshot','strict_history')
DEADLINES=(300,600,900,1800)
CONTROL={'fastest_feasible','twap'}
KEY=['operational_mode','track','deadline_seconds','program_id','policy']
NATIVE_REQUIRED = [
    'day','start_grid_id','start_ns','deadline_ns','start_us','terminal_mark_grid_id','terminal_mark_ns',
    'terminal_mark_available','completed','executed_quantity_exact','remaining_quantity_exact','completion_rate',
    'research_cash_spent','research_cash_budget','executed_shortfall_bps','marked_shortfall_bps','unfinished_mark_bps',
    'unfilled_quantity_seconds_exact','unfilled_squared_quantity_seconds_exact','held_quantity_seconds_exact',
    'halted','halt_reason','timing_bps','spread_bps','walking_bps','adverse_bps','fees_bps',
    'model_active_decisions','model_eligible_decisions','fallback_decisions','pre_model_warmup_decisions',
    'total_decisions','cancellation_count','milestone_noop_decisions','planner_infeasible_decisions',
]
MARK_INVARIANTS=['day','start_grid_id','start_ns','deadline_ns','start_us','terminal_mark_grid_id',
    'terminal_mark_ns','qualified_terminal_quote_available','terminal_mark_available','terminal_midpoint',
    'research_cash_budget','halted','halt_reason']

def exact_read(path):
    colnames=pd.read_csv(path,nrows=0).columns
    dtype={col:'string' for col in colnames if col.endswith(('_id','_ns','_us','_exact')) or col in
           ('day','track','policy','operational_mode','arithmetic_policy','halt_reason')}
    result=pd.read_csv(path,dtype=dtype,float_precision='round_trip')
    result[list(dtype)]=result[list(dtype)].fillna('')
    return result

def get_batches(rule,d,m,t):
    folder=HERE/'batches'/str(rule)/str(d)/m/t
    files=sorted(folder.glob('*.csv.gz'))
    if not files:
        return pd.DataFrame()
    return pd.concat(map(exact_read,files),ignore_index=True)

def save(frame,name):
    out=HERE/name
    tmp=out.with_name('.'+out.name+'.partial')
    frame.to_csv(tmp,index=False,compression='gzip')
    tmp.replace(out)

def digest(path):
    with path.open('rb') as fh: return hashlib.file_digest(fh,'sha256').hexdigest()

def main():
    base_manifest=ARCHIVE/'manifest.json'
    manifest=json.loads(base_manifest.read_text())
    support=[]
    sealed, paired, samples=[], [], 0
    for mode in MODES:
        for track in TRACKS:
            for d in DEADLINES:
                rel=f'D{d}/{mode}/{track}/risk0_fee0/outcomes.csv.gz'
                out=ARCHIVE/rel
                assert digest(out)==manifest['artifacts'][rel]['sha256']
                baseline=exact_read(out)
                assert len(baseline)==477 and not baseline.duplicated(KEY).any()
                baseline['cost_rule']=ORIG
                sealed.append(baseline)
                sample=get_batches(ORIG,d,mode,track)
                if len(sample):
                    measured=sample.set_index(KEY).sort_index()
                    reference=baseline.set_index(KEY).loc[measured.index]
                    assert_frame_equal(measured[NATIVE_REQUIRED],reference[NATIVE_REQUIRED],check_exact=True)
                    samples+=len(sample)
                alt=get_batches(TOUCH,d,mode,track)
                if len(alt)!=371:
                    continue
                assert not alt.duplicated(KEY).any()
                controls=baseline[baseline.policy.isin(CONTROL)].assign(cost_rule=TOUCH)
                complete=pd.concat([alt,controls],ignore_index=True)
                assert len(complete)==len(baseline) and not complete.duplicated(KEY).any()
                a=complete.set_index(KEY).sort_index()[MARK_INVARIANTS]
                b=baseline.set_index(KEY).sort_index()[MARK_INVARIANTS]
                assert_frame_equal(a,b,check_exact=True)
                marked=baseline[baseline.terminal_mark_available]
                support.append(dict(mode=mode,track=track,deadline_seconds=d,
                    starts=int(baseline.program_id.nunique()),dates=int(baseline.day.nunique()),
                    marked_starts=int(marked.program_id.nunique()),marked_dates=int(marked.day.nunique())))
                paired.extend([baseline,complete])
    base_out=pd.concat(sealed,ignore_index=True)
    assert len(base_out)==7632 and not base_out.duplicated(KEY).any()
    save(base_out,'archived_original_cases.csv.gz')
    if paired:
        allpairs=pd.concat(paired,ignore_index=True)
        assert not allpairs.duplicated(KEY+['cost_rule']).any()
        save(allpairs,'cases.csv.gz')
    metadata={'verified_old_sample_rows':samples,'archive_manifest_sha256':digest(base_manifest),
              'complete_comparable_scenarios':len(support),'support':support}
    (HERE/'cases-status.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':
    main()
