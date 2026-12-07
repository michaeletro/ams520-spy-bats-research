"""Software fixtures for the arrival trigger and native switching seam."""
import math
from pathlib import Path
import sys
import unittest

import replay_challenger as study


sys.path.insert(0, str(study.RESEARCH.parent.parent / "tests/orderbook"))
from test_minute_deadline_purchasing import fixture, history_provider, route_for


def start(slope, best="40"):
    rows = fixture(601, best_size=best)
    rows[0]["ask_slope_quantity_bps_per_1000"] = slope
    return {"metadata": {"program_id": "synthetic"}, "rows": rows, "capture_route": route_for(rows)}


def without_display_ids(rows):
    return [dict((k, v) for k, v in row.items() if k != "policy") for row in rows]


class ChallengerFixtureTests(unittest.TestCase):
    def test_trigger_uses_strict_boundaries(self):
        args = study.UPPER_TERCILE
        self.assertFalse(study.trigger_metadata(start(args)["rows"][0])["triggered"])
        self.assertTrue(study.trigger_metadata(start(args + .1)["rows"][0])["triggered"])
        self.assertFalse(study.trigger_metadata(start(args + .1, "100")["rows"][0])["triggered"])

    def test_nontrigger_mirrors_controls(self):
        report = study.run_challenger(start(.1))
        self.assertFalse(report["meta"]["triggered"])
        a, b = report["outcomes"]
        self.assertEqual({k:v for k,v in a.items() if k != "policy"},
                         {k:v for k,v in b.items() if k != "policy"})

    def test_trigger_replays_unchanged_pre_switch_policy_and_exact_edge(self):
        program = start(2.)
        rows = program["rows"]
        provider = history_provider([rows])
        calls = []

        def native_provider(row, **kwargs):
            calls.append(int(row["decision_ns"]))
            return provider(row, **kwargs)

        result = study.run_challenger(program, forecast_provider=native_provider)
        a, b = result["outcomes"]
        initial_ns = int(b["start_ns"])
        switch_ns = initial_ns + study.SWITCH * study.frozen.NS
        self.assertTrue(calls)
        self.assertLess(max(calls), switch_ns)
        self.assertGreater(b["before_switch_active_model_decisions"], 0)
        self.assertGreater(b["before_switch_fallback_decisions"], 0)
        self.assertGreater(b["after_switch_fastest_decisions"], 0)
        original = study.frozen.simulate_minute_program(
            rows, study.LEARNED, study.CONFIG, track=study.TRACK,
            forecast_provider=provider, program_id=program["metadata"]["program_id"],
            capture_route=program["capture_route"], partition=a["partition"],
        )
        for key in ("decisions", "fills"):
            early = [row for row in result[key] if row["policy"] == study.CHALLENGER
                     and int(row["decision_ns"]) < switch_ns]
            comparison = [row for row in original[key] if int(row["decision_ns"]) < switch_ns]
            self.assertEqual(len(early), len(comparison))
            for left, right in zip(without_display_ids(early), without_display_ids(comparison)):
                self.assertEqual(left.keys(), right.keys())
                for name in left:
                    self.assertTrue(study.same(left[name], right[name]), name)
        at_switch, = [row for row in result["decisions"] if row["policy"] == study.CHALLENGER
                      and int(row["decision_ns"]) == switch_ns]
        self.assertEqual(at_switch["reason"], "fastest_feasible_same_caps")
        self.assertEqual(at_switch["requested_quantity_exact"], at_switch["current_cap_exact"])
        self.assertEqual(a["terminal_mark_grid_id"], b["terminal_mark_grid_id"])
        self.assertTrue(math.isfinite(a["marked_shortfall_bps"]))
        self.assertTrue(math.isfinite(b["marked_shortfall_bps"]))


if __name__ == "__main__":
    unittest.main()
