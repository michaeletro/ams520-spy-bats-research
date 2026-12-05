"""Offline matrix ingestion contract; synthetic software fixtures only."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/liquidity_aware_hedging"),
               str(ROOT / "tests/orderbook")]
from orderbook.daily_snapshot_matrix import (
    build_daily_snapshot_matrices, write_daily_snapshot_matrices)
from orderbook.daily_gap_data import load_gap_daily_source
from test_daily_snapshot_matrix import fixture, catalog, invalidate


class DailyGapDataTests(unittest.TestCase):
    def export(self, folder, frames=None, sessions=None):
        frames = fixture(count=5) if frames is None else frames
        sessions = catalog(frames) if sessions is None else sessions
        path = Path(folder) / "data"
        write_daily_snapshot_matrices(build_daily_snapshot_matrices(frames, sessions), path)
        digest = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
        return path, digest

    def test_actual_matrix_ingestion_preserves_invalid_rows_exact_clocks_and_tokens(self):
        frames = fixture(count=5)
        frames["receipt_time"] = pd.to_datetime(frames["receipt_time"], utc=True)
        invalidate(frames, 2)
        with tempfile.TemporaryDirectory() as folder:
            path, digest = self.export(folder, frames)
            result = load_gap_daily_source(path, expected_manifest_sha256=digest)
            actual = result["frames"]
            self.assertEqual(actual.grid_id.tolist(), frames.grid_id.tolist())
            self.assertEqual(actual.decision_ns.tolist(), frames.decision_ns.tolist())
            self.assertEqual(actual.last_event_id.tolist(), frames.last_event_id.tolist())
            self.assertEqual(actual.ask_ladder_json.tolist(), frames.ask_ladder_json.tolist())
            self.assertEqual(actual.valid.tolist(), [True, True, False, True, True])
            self.assertNotIn("static_usable", actual)
            self.assertIn("static_usable", result["daily_frames"])
            self.assertEqual(len(actual), 5)
            self.assertTrue(result["daily_frames"].loc[2, "ask_price_01"] is pd.NA)
            self.assertEqual(str(actual.receipt_time.dtype), "datetime64[ns, UTC]")

    def test_bad_catalog_segment_is_local_and_other_rows_survive(self):
        frames = fixture()
        sessions = catalog(frames)
        bad = sessions.iloc[0].copy()
        bad["session_id"] = "2"
        bad["clock_qualified"] = False
        bad["timing_eligible"] = False
        bad["timing_reason"] = "clock_audit_failed"
        sessions = pd.concat([sessions, bad.to_frame().T], ignore_index=True)
        for name in ("clock_qualified", "raw_watermarks_match", "timing_eligible"):
            sessions[name] = sessions[name].astype(bool)
        with tempfile.TemporaryDirectory() as folder:
            path, digest = self.export(folder, frames, sessions)
            result = load_gap_daily_source(path, expected_manifest_sha256=digest)
            self.assertEqual(len(result["frames"]), len(frames))
            self.assertEqual(len(result["sessions"]), 2)
            self.assertFalse(bool(result["sessions"].iloc[1].timing_eligible))
            self.assertTrue(result["frames"].valid.all())

    def test_tampered_matrix_is_refused_before_rows_returned(self):
        with tempfile.TemporaryDirectory() as folder:
            path, digest = self.export(folder)
            with (path / "snapshots/2026-10-07.csv.gz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_gap_daily_source(path, expected_manifest_sha256=digest)

    def test_unpinned_or_wrong_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path, digest = self.export(folder)
            for expected in (None, "", "wrong", "0" * 64):
                with self.subTest(expected=expected):
                    with self.assertRaises(ValueError):
                        load_gap_daily_source(path, expected_manifest_sha256=expected)


if __name__ == "__main__":
    unittest.main()
