"""Source-routing fixtures; no empirical purchasing or model fitting."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/liquidity_aware_hedging"), str(Path(__file__).parent)]
from orderbook.minute_source import build_minute_source_cohort, NS
from orderbook.python_data import DataError
from test_long_deadline_purchasing import fixture, invalid


def catalog(*groups):
    records = []
    for rows in groups:
        first, last = rows[0], rows[-1]
        records.append(dict(session_id=first["session_id"], source="ibkr_tws", symbol="SPY", venue="BATS",
            contract_id="756733", run_id=first["run_id"], recording_date=first["day"],
            started_ms=str(int(first["decision_us"]) // 1000),
            ended_ms=str(int(last["decision_us"]) // 1000),
            first_monotonic_ns=first["decision_ns"], last_monotonic_ns=last["decision_ns"],
            clock_qualified=True, raw_watermarks_match=True, timing_eligible=True))
    return pd.DataFrame(records)


class MinuteSourceTests(unittest.TestCase):
    def build(self, groups, **kwargs):
        return build_minute_source_cohort(pd.DataFrame(sum(groups, [])), sessions=catalog(*groups), **kwargs)

    def test_original_rows_invalids_and_exact_clocks_are_preserved(self):
        rows = fixture(8, ns=2**60 + 1)
        invalid(rows, 3)
        original = deepcopy(rows)
        result = self.build([rows], anchor_deadline_seconds=7)
        self.assertEqual(result["programs"][0]["rows"], original)
        self.assertEqual(rows, original)
        self.assertFalse(result["parameters"]["quality_rules_changed"])
        self.assertEqual(result["programs"][0]["metadata"]["start_ns"], str(2**60 + 1))

    def test_overlap_capture_is_excluded_whole_without_quality_routing(self):
        a = fixture(7, sid="1")
        invalid(a, 2)
        b = fixture(8, sid="2", start="2026-10-09T14:00:02Z", ns=int(a[2]["decision_ns"]))
        c = fixture(3, sid="3", start="2026-10-09T14:00:11Z", ns=int(a[0]["decision_ns"]) + 11*NS)
        result = self.build([a, b, c], anchor_deadline_seconds=20)
        actual = [r["grid_id"] for r in result["programs"][0]["rows"]]
        self.assertEqual(actual, [r["grid_id"] for r in a + c])
        excluded = [d for d in result["capture_route"] if not d["route_kept"]]
        self.assertEqual([d["session_id"] for d in excluded], ["2"])
        self.assertEqual(excluded[0]["overlap_with_locked_session_id"], "1")
        self.assertEqual(result["parameters"]["excluded_overlap_rows"], len(b))

    def test_original_lifecycle_tail_locks_even_without_observed_rows(self):
        a = fixture(2, sid="1")
        b = fixture(3, sid="2", start="2026-10-09T14:00:05Z", ns=int(a[0]["decision_ns"]) + 5*NS)
        meta = catalog(a, b)
        meta.loc[0, "ended_ms"] = str(int(a[0]["decision_us"])//1000 + 10_000)
        result = build_minute_source_cohort(pd.DataFrame(a + b), sessions=meta, anchor_deadline_seconds=20)
        self.assertEqual(result["parameters"]["excluded_overlap_captures"], 1)
        self.assertEqual(len(result["programs"][0]["rows"]), 2)

    def test_current_only_start_does_not_require_any_future_quote_or_fill(self):
        a = fixture(1)
        result = self.build([a])
        self.assertEqual(len(result["programs"]), 1)
        self.assertEqual(len(result["programs"][0]["rows"]), 1)
        self.assertFalse(result["parameters"]["model_or_policy_outcomes_used_for_selection"])

    def test_changing_future_book_does_not_change_first_current_start(self):
        a = fixture(8)
        b = deepcopy(a)
        for i in range(1, 8):
            invalid(b, i)
        one = self.build([a], anchor_deadline_seconds=20)
        two = self.build([b], anchor_deadline_seconds=20)
        self.assertEqual(one["programs"][0]["metadata"], two["programs"][0]["metadata"])

    def test_one_shared_max_deadline_phase_uses_fixed_1801_spacing(self):
        a = fixture(3604)
        result = self.build([a])
        starts = [int(p["metadata"]["start_ns"]) for p in result["programs"]]
        self.assertEqual(starts, [int(a[0]["decision_ns"]) + i*1801*NS for i in range(3)])
        self.assertEqual(result["parameters"]["selected_programs"], 3)
        self.assertIn("not the old 682-start cohort", result["parameters"]["limitation"])

    def test_daily_cap_uses_first_causal_starts_not_future_spaced_quantiles(self):
        a = fixture(20)
        result = self.build([a], anchor_deadline_seconds=3, max_programs_per_day=2)
        self.assertEqual([p["metadata"]["start_grid_id"] for p in result["programs"]],
            [a[0]["grid_id"], a[4]["grid_id"]])
        self.assertTrue(any(c["selection_reason"] == "daily_start_cap" for c in result["candidates"]))

    def test_catalog_only_bad_capture_is_retained_as_a_route_sentinel(self):
        a = fixture(2, sid="1")
        b = fixture(2, sid="3", start="2026-10-09T14:00:10Z", ns=int(a[0]["decision_ns"]) + 10*NS)
        missing = catalog(fixture(1, sid="2", start="2026-10-09T14:00:05Z", ns=int(a[0]["decision_ns"]) + 5*NS))
        missing.loc[0, "clock_qualified"] = False
        meta = pd.concat([catalog(a, b), missing], ignore_index=True)
        result = build_minute_source_cohort(pd.DataFrame(a+b), sessions=meta, anchor_deadline_seconds=20)
        route = result["programs"][0]["capture_route"]
        self.assertEqual([d["session_id"] for d in route], ["1", "2", "3"])
        self.assertEqual(route[1]["first_native_ns"], "")
        self.assertFalse(route[1]["whole_clock_raw_qualified"])

    def test_foreign_clock_remains_an_explicit_halt_sentinel(self):
        a = fixture(2, sid="1")
        b = fixture(5, sid="2", start="2026-10-09T14:00:05Z", ns=1)
        for r in b:
            r["run_id"] = "10"
        result = self.build([a, b], anchor_deadline_seconds=20)
        self.assertEqual(result["programs"][0]["rows"], a + b[:1])

    def test_duplicate_identity_or_missing_catalog_rejected(self):
        a = fixture(3)
        b = deepcopy(a)
        b[1]["grid_id"] = b[0]["grid_id"]
        with self.assertRaises(DataError):
            self.build([b])
        with self.assertRaises(DataError):
            build_minute_source_cohort(pd.DataFrame(a), sessions=catalog(a).iloc[:0])

    def test_timing_only_route_does_not_choose_the_valid_overlapping_book(self):
        a = fixture(4, sid="1")
        for i in range(len(a)):
            invalid(a, i)
        b = fixture(4, sid="2")
        result = self.build([a, b])
        self.assertEqual(result["programs"], [])
        self.assertEqual([d["session_id"] for d in result["capture_route"] if d["route_kept"]], ["1"])

    def test_same_lifecycle_tie_has_stable_identifier_order(self):
        a = fixture(4, sid="a")
        b = fixture(4, sid="b")
        first = self.build([b, a])
        second = self.build([a, b])
        self.assertEqual(first["parameters"]["capture_route_id"], second["parameters"]["capture_route_id"])
        self.assertEqual(first["programs"][0]["metadata"]["source_session_id"], "a")

    def test_original_start_parser_rejects_short_or_unordered_ladders(self):
        for kind in ("short", "unordered", "duplicate", "insufficient"):
            rows = fixture(1)
            ladder = json.loads(rows[0]["ask_ladder_json"])
            if kind == "short":
                ladder = ladder[:1]
            elif kind == "unordered":
                ladder[0], ladder[1] = ladder[1], ladder[0]
            elif kind == "duplicate":
                ladder[1][0] = ladder[0][0]
            else:
                for entry in ladder:
                    entry[1] = "1"
            rows[0]["ask_ladder_json"] = json.dumps(ladder)
            self.assertEqual(self.build([rows])["programs"], [], kind)


if __name__ == "__main__":
    unittest.main()
