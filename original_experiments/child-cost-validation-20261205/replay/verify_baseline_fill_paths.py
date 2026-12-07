
"""Check time, quantity, and price of archived positive fills for two active starts."""
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
from threadpoolctl import threadpool_limits
import run_replays as harness

BASE=harness.BASE
ARCHIVE=BASE/'simulations/Q200'
MODE='segment_resume_same_run_epoch'
TRACK='discrete_snapshot'
KEY=['program_id','policy','decision_grid_id','fill_grid_id','decision_ns','fill_ns']
VALUES=['requested_quantity_exact','filled_quantity_exact','remaining_quantity_exact',
    'proxy_price','research_notional','research_fee','timing_notional','spread_notional',
    'walking_notional','adverse_notional','fees_notional']
def main():
    with threadpool_limits(limits=1):
        _,cohort=harness.frozen.source_cohort()
        pids={}
        for program in cohort['programs']:
            meta=program['metadata']
            if meta['day'] in ('2026-10-20','2026-10-27'):
                pids.setdefault(meta['day'],program)
        keys={p['metadata']['program_id'] for p in pids.values()}
        assert len(keys)==2
        cache=harness.frozen.MinuteForecastCache(200.,BASE/'forecasts/Q200')
        count=0
        for deadline in harness.DEADLINES:
            path=ARCHIVE/f'D{deadline}/{MODE}/{TRACK}/risk0_fee0/fills.csv.gz'
            frame=pd.read_csv(path,usecols=KEY+VALUES+['filled_quantity'],float_precision='round_trip',
                dtype={col:'string' for col in KEY+VALUES if col.endswith(('_id','_ns','_exact'))})
            expected=frame[frame.program_id.isin(keys)&frame.filled_quantity.gt(0)]
            results=[]
            for pg in pids.values():
                pid=pg['metadata']['program_id']
                for policy in harness.replay.POLICIES:
                    cfg=harness.replay.MinuteDeadlineConfig(quantity=200.,deadline_seconds=deadline,operational_mode=MODE)
                    result=harness.replay.simulate_minute_program(pg['rows'],policy,cfg,track=TRACK,
                       forecast_provider=cache,program_id=pid,risk_bps=0.,fee_per_child=0.,
                       capture_route=pg['capture_route'])
                    results.extend(f for f in result['fills'] if f['filled_quantity']>0)
            actual=pd.DataFrame.from_records(results)
            seq=lambda x: x[KEY+VALUES].sort_values(KEY).reset_index(drop=True)
            assert_frame_equal(seq(actual),seq(expected),check_exact=True,check_dtype=False)
            count+=len(expected)
        print(f'{count} positive child fills exactly reproduced on two starts, across all four deadlines and nine policies.')

if __name__=='__main__':
    main()
