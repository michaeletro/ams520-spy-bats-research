"""Synthetic software fixtures only; no empirical findings or fabricated data."""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/liquidity_aware_hedging'), str(ROOT/'tools')]
from orderbook.daily_snapshot_matrix import (build_daily_snapshot_matrices,
    write_daily_snapshot_matrices, GAP_FIELDS)
from orderbook.python_data import DataError


def fixture(sid='1', *, count=4, start='2026-10-07T14:00:00Z', ns=2**53+1):
    start=pd.Timestamp(start)
    ask=[[str(Decimal('100.1000')+Decimal('.01')*i),
          '123.450000000000000000000000000001'] for i in range(10)]
    bid=[[str(Decimal('99.9000')-Decimal('.01')*i),
          '+234.5600E+0'] for i in range(10)]
    rows=[]
    for i in range(count):
        stamp=start+pd.Timedelta(seconds=i)
        rows.append(dict(grid_id=sid+':'+str(ns+i*10**9),session_id=sid,
            day=stamp.tz_convert('America/New_York').strftime('%Y-%m-%d'),
            decision_ns=str(ns+i*10**9),decision_us=str(stamp.value//1000),
            receipt_time=stamp.isoformat(),episode_id=sid+':episode1',
            generation='0',epoch='1',valid=True,quality='two_sided_unverified',
            clock_qualified=True,raw_watermarks_match=True,timing_eligible=True,
            levels=10,ask_ladder_json=json.dumps(ask),bid_ladder_json=json.dumps(bid),
            last_event_id=str(2**53+i+1),source_note='original',ask_depth=1234.5))
    return pd.DataFrame(rows)


def catalog(frames):
    rows=[]
    for sid,g in frames.groupby('session_id',sort=False):
        first=g.iloc[0]
        rows.append(dict(session_id=sid,recording_date=first.day,
            clock_qualified=True,raw_watermarks_match=True,timing_eligible=True,
            timing_reason='qualified',started_ms=str(int(first.decision_us)//1000),
            ended_ms=str(int(g.iloc[-1].decision_us)//1000),symbol='SPY'))
    return pd.DataFrame(rows)


def invalidate(frame,index):
    frame.loc[index,'valid']=False
    frame.loc[index,'quality']='unordered_rows'
    frame.loc[index,'episode_id']=''
    frame.loc[index:,'generation']=str(index+1)
    frame.loc[index+1:,'episode_id']=frame.loc[index+1:,'session_id']+':after'+str(index)
    frame.loc[index,['ask_ladder_json','bid_ladder_json']]=['malformed-invalid-book','']


class DailySnapshotMatrixTests(unittest.TestCase):
    def test_lossless_original_columns_and_exact_wide_tokens(self):
        f=fixture();s=catalog(f);before=f.copy(deep=True);sb=s.copy(deep=True)
        r=build_daily_snapshot_matrices(f,s)
        d=r['daily_frames']['2026-10-07']
        pd.testing.assert_frame_equal(f,before);pd.testing.assert_frame_equal(s,sb)
        pd.testing.assert_frame_equal(d[f.columns],f)
        self.assertEqual(d.ask_price_01.iloc[0],'100.1000')
        self.assertEqual(d.ask_size_01.iloc[0],'123.450000000000000000000000000001')
        self.assertEqual(d.bid_size_10.iloc[0],'+234.5600E+0')
        self.assertEqual(d.last_event_id.iloc[0],str(2**53+1))
        self.assertEqual(d.decision_ns.iloc[0],str(2**53+1))
        self.assertEqual(d.strict_continuity_from_previous.tolist(),[False,True,True,True])
        self.assertEqual(d.elapsed_us_from_previous_daily_row.tolist(),['','1000000','1000000','1000000'])
        self.assertEqual(len([c for c in d if c.startswith(('ask_price_','bid_price_','ask_size_','bid_size_'))]),40)
        self.assertTrue(d.static_usable.all());self.assertTrue(d.snapshot_rth_eligible.all())
        self.assertTrue(r['field_dictionary']['last_event_id']['original_field'])
        self.assertFalse(r['field_dictionary']['timeline_index']['original_field'])

    def test_invalid_snapshot_only_local_no_ladder_fill_or_day_failure(self):
        f=fixture(count=5);invalidate(f,2)
        r=build_daily_snapshot_matrices(f,catalog(f));d=r['daily_frames']['2026-10-07']
        self.assertEqual(len(d),5);self.assertEqual(int(d.static_usable.sum()),4)
        self.assertEqual(d.strict_continuity_from_previous.tolist(),[False,True,False,False,True])
        self.assertTrue(pd.isna(d.ask_price_01.iloc[2]));self.assertTrue(pd.isna(d.bid_size_10.iloc[2]))
        self.assertEqual(d.ask_ladder_json.iloc[2],'malformed-invalid-book')
        self.assertEqual(r['gap_ledger'].category.tolist(),['invalid_observed_snapshot']*2)
        self.assertEqual(r['coverage'].static_usable_rows.iloc[0],4)
        self.assertTrue(r['metadata']['original_fields_preserved'])

    def test_between_sample_invalid_generation_is_not_smoothed(self):
        f=fixture();f.loc[2:,'generation']='1';f.loc[2:,'episode_id']='1:episode2'
        r=build_daily_snapshot_matrices(f,catalog(f));d=r['daily_frames']['2026-10-07']
        self.assertTrue(d.static_usable.all())
        self.assertFalse(d.strict_continuity_from_previous.iloc[2])
        self.assertEqual(r['gap_ledger'].category.tolist(),['generation_change_between_valid_samples'])
        self.assertEqual(r['gap_ledger'].elapsed_us.iloc[0],'1000000')
        self.assertTrue(r['gap_ledger'].gap_duration_unknown.all())

    def test_capture_boundaries_have_elapsed_endpoints_not_fake_adjacency(self):
        f=pd.concat([fixture(count=2),fixture('2',count=2,start='2026-10-07T14:00:03Z',ns=10**9)],ignore_index=True)
        r=build_daily_snapshot_matrices(f,catalog(f));d=r['daily_frames']['2026-10-07']
        self.assertEqual(d.capture_boundary_before.tolist(),[False,False,True,False])
        self.assertEqual(d.first_snapshot_for_capture.tolist(),[True,False,True,False])
        self.assertEqual(d.strict_continuity_from_previous.tolist(),[False,True,False,True])
        self.assertEqual(r['gap_ledger'].category.tolist(),['recording_boundary'])
        self.assertEqual(r['gap_ledger'].elapsed_us.iloc[0],'2000000')

    def test_equal_timestamps_keep_both_captures_stable_order_and_flags(self):
        f=pd.concat([fixture('2',count=1),fixture('1',count=1,ns=10**9)],ignore_index=True)
        r=build_daily_snapshot_matrices(f,catalog(f));d=r['daily_frames']['2026-10-07']
        self.assertEqual(d.session_id.tolist(),['2','1'])
        self.assertTrue(d.same_timestamp_other_capture.all())
        self.assertTrue(d.overlap_with_other_capture_interval.all())
        self.assertEqual(d.snapshot_timestamp_multiplicity.tolist(),[2,2])
        self.assertEqual(d.observed_capture_intervals_active.tolist(),[2,2])
        self.assertFalse(d.strict_continuity_from_previous.any())
        self.assertEqual(r['gap_ledger'].elapsed_us.iloc[0],'0')

    def test_overlap_interleaving_preserves_original_source_continuity(self):
        f=pd.concat([fixture(count=3),fixture('2',count=2,start='2026-10-07T14:00:00.500000Z',ns=10**9)],ignore_index=True)
        r=build_daily_snapshot_matrices(f,catalog(f));d=r['daily_frames']['2026-10-07']
        self.assertEqual(d.session_id.tolist(),['1','2','1','2','1'])
        self.assertEqual(d.overlap_with_other_capture_interval.tolist(),[False,True,True,True,False])
        self.assertFalse(d.strict_continuity_from_previous.any())
        self.assertTrue(d.source_continuous_from_previous_row.iloc[2])
        self.assertFalse(d.same_timestamp_other_capture.any())

    def test_catalog_only_clock_blocked_dates_get_empty_schema_no_timed_rows(self):
        f=fixture(count=1);s=catalog(f)
        extra=dict(session_id='9',recording_date='2026-10-05',clock_qualified=False,
            raw_watermarks_match=False,timing_eligible=False,timing_reason='clock_audit_failed',
            started_ms='1791205715640',ended_ms='1791205786785',symbol='SPY')
        s=pd.concat([s,pd.DataFrame([extra])],ignore_index=True)
        r=build_daily_snapshot_matrices(f,s);d=r['daily_frames']['2026-10-05']
        self.assertEqual(len(d),0);self.assertIn('ask_size_10',d)
        row=r['coverage'].set_index('day').loc['2026-10-05']
        self.assertEqual(row.catalog_recordings,1);self.assertEqual(row.snapshot_rows,0)
        g=r['gap_ledger'].iloc[0]
        self.assertEqual(g.category,'catalog_recording_without_timed_rows')
        self.assertEqual(g.receipt_time,'');self.assertEqual(g.elapsed_us,'')
        self.assertEqual(g.timing_reason,'clock_audit_failed')
        self.assertEqual(g.capture_started_ms_metadata,'1791205715640')

    def test_different_days_never_become_intraday_gaps(self):
        f=pd.concat([fixture(count=1),fixture('2',count=1,start='2026-10-09T14:00:00Z')],ignore_index=True)
        r=build_daily_snapshot_matrices(f,catalog(f))
        self.assertEqual(len(r['gap_ledger']),0)
        for d in r['daily_frames'].values():
            self.assertEqual(d.elapsed_us_from_previous_daily_row.iloc[0],'')
            self.assertFalse(d.strict_continuity_from_previous.iloc[0])

    def test_off_hours_static_rows_retained_but_rth_mask_separate(self):
        f=fixture(count=2,start='2026-10-07T13:29:59Z')
        r=build_daily_snapshot_matrices(f,catalog(f));d=r['daily_frames']['2026-10-07']
        self.assertTrue(d.static_usable.all())
        self.assertEqual(d.snapshot_rth_eligible.tolist(),[False,True])
        self.assertEqual(len(d),2)

    def test_valid_ladder_contract_and_source_qualification_cannot_be_bypassed(self):
        for bad in ['[["100","0"]]',json.dumps([['100','10']]*10),
                    json.dumps([[str(100+i),'1e-13'] for i in range(10)]),'not-json']:
            f=fixture();f.loc[0,'ask_ladder_json']=bad
            with self.subTest(bad=bad),self.assertRaises(DataError):
                build_daily_snapshot_matrices(f,catalog(f))
        f=fixture();f.loc[0,'ask_ladder_json']=json.dumps([[str(99+i/100),'20'] for i in range(10)])
        with self.assertRaisesRegex(DataError,'locked or crossed'):
            build_daily_snapshot_matrices(f,catalog(f))
        f=fixture();s=catalog(f);s.loc[0,['clock_qualified','timing_eligible']]=[False,False]
        with self.assertRaisesRegex(DataError,'Untimed catalog'):
            build_daily_snapshot_matrices(f,s)
        f=fixture();f.loc[0,'raw_watermarks_match']=False
        with self.assertRaisesRegex(DataError,'contradict'):
            build_daily_snapshot_matrices(f,catalog(f))

    def test_missing_original_grid_clock_precision_and_metadata_fail_closed(self):
        for f in [fixture().drop(index=1),fixture().assign(decision_ns=1.5),fixture().assign(decision_us='123')]:
            with self.assertRaises(DataError):build_daily_snapshot_matrices(f,catalog(f))
        f=fixture();s=catalog(f)
        for bad in [pd.concat([s,s]),s.assign(session_id='2'),s.assign(recording_date='20261007'),s.assign(clock_qualified='True')]:
            with self.assertRaises(DataError):build_daily_snapshot_matrices(f,bad)
        with self.assertRaises(DataError):build_daily_snapshot_matrices(f,s,levels=True)
        with self.assertRaises(DataError):build_daily_snapshot_matrices(f,s,source_identity={'bad':float('nan')})

    def test_malformed_frame_schema_has_controlled_errors_before_catalog_access(self):
        f=fixture();s=catalog(f)
        variants=[f.drop(columns=[name]) for name in
                  ['session_id','clock_qualified','raw_watermarks_match','timing_eligible','generation']]
        variants.append(pd.concat([f,f[['session_id']]],axis=1))
        variants.append(f.assign(session_id=[['invalid']]*len(f)))
        for bad in variants:
            with self.subTest(columns=list(bad.columns)),self.assertRaises(DataError):
                build_daily_snapshot_matrices(bad,s)

    def test_writer_hashes_all_files_exact_lexical_roundtrip_and_no_overwrite(self):
        f=fixture(count=2);r=build_daily_snapshot_matrices(f,catalog(f),source_identity={'cache_manifest_sha256':'a'*64})
        with tempfile.TemporaryDirectory() as temp:
            target=write_daily_snapshot_matrices(r,Path(temp)/'new')
            m=json.loads((target/'manifest.json').read_text())
            self.assertEqual(m['snapshot_rows'],2)
            for relative,item in m['artifacts'].items():
                p=target/relative
                self.assertEqual(p.stat().st_size,item['bytes'])
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),item['sha256'])
            d=pd.read_csv(target/m['daily_files']['2026-10-07']['file'],dtype='string',keep_default_na=False)
            self.assertEqual(d.ask_size_01.iloc[0],f.ask_ladder_json.map(json.loads).iloc[0][0][1])
            self.assertEqual(d.decision_ns.iloc[0],str(2**53+1))
            with self.assertRaisesRegex(DataError,'already exists'):
                write_daily_snapshot_matrices(r,target)
            self.assertEqual(json.loads((target/'manifest.json').read_text()),m)
            self.assertFalse(any(p.name.startswith('.new-') for p in Path(temp).iterdir()))

    def test_loader_timestamp_dtype_is_preserved_and_metadata_is_iso_json(self):
        f=fixture(count=2)
        f['receipt_time']=pd.to_datetime(f.receipt_time,utc=True)
        before=f.copy(deep=True)
        r=build_daily_snapshot_matrices(f,catalog(f))
        d=r['daily_frames']['2026-10-07']
        pd.testing.assert_series_equal(d.receipt_time,f.receipt_time)
        pd.testing.assert_frame_equal(f,before)
        self.assertEqual(r['coverage'].first_snapshot_time.iloc[0],
                         f.receipt_time.iloc[0].isoformat())
        with tempfile.TemporaryDirectory() as temp:
            target=write_daily_snapshot_matrices(r,Path(temp)/'timestamps')
            metadata=json.loads((target/'snapshots/2026-10-07.metadata.json').read_text())
            self.assertEqual(metadata['first_snapshot_time'],
                             f.receipt_time.iloc[0].isoformat())
            self.assertEqual(metadata['last_snapshot_time'],
                             f.receipt_time.iloc[-1].isoformat())
            exported=pd.read_csv(target/'snapshots/2026-10-07.csv.gz')
            recovered=pd.to_datetime(exported.receipt_time,utc=True)
            pd.testing.assert_series_equal(recovered,f.receipt_time)
            dictionary=json.loads((target/'field_dictionary.json').read_text())
            self.assertEqual(dictionary['receipt_time']['dtype'],'datetime64[ns, UTC]')

    def test_empty_frames_with_catalog_write_empty_daily_csv_schema(self):
        f=fixture();s=catalog(f);f=f.iloc[:0]
        r=build_daily_snapshot_matrices(f,s)
        self.assertEqual(r['metadata']['snapshot_rows'],0)
        self.assertEqual(r['gap_ledger'].columns.tolist(),GAP_FIELDS)
        self.assertEqual(len(r['gap_ledger']),1)
        with tempfile.TemporaryDirectory() as temp:
            target=write_daily_snapshot_matrices(r,Path(temp)/'new')
            d=pd.read_csv(target/'snapshots/2026-10-07.csv.gz')
            self.assertEqual(len(d),0);self.assertIn('bid_price_10',d)


if __name__=='__main__':unittest.main()
