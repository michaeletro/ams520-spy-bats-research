import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from replay_empirical import read_kernel, pressure_cost, DEADLINE_MAX

SCHEMA = ["scenario", "test_day", "fit_through_day", "lag_seconds", "pressure_bp_per_1pct_top3", "fit_status"]


class TestReplayEmpirical(unittest.TestCase):
    def run_kernel(self, rows):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "kernel.csv"
            with f.open("w", newline="") as h:
                w = csv.writer(h)
                w.writerow(SCHEMA)
                w.writerows(rows)
            return read_kernel(f)

    def test_missing_and_zero_distinct(self):
        kernel, meta = self.run_kernel([
            ["main", "2026-10-07", "", "", "", "unavailable"],
            ["main", "2026-10-09", "2026-10-07", 1, 0, "available"],
        ])
        self.assertIsNone(kernel["main"]["2026-10-07"])
        self.assertTrue(np.all(kernel["main"]["2026-10-09"] == 0))
        self.assertEqual(len(kernel["main"]["2026-10-09"]), DEADLINE_MAX + 1)
        self.assertFalse(meta["main", "2026-10-09"]["nonzero"])

    def test_incomplete_requires_explicit_status(self):
        with self.assertRaises(ValueError):
            self.run_kernel([["main", "2026-10-09", "2026-10-07", 1, "", "available"]])

    def test_numeric_unavailable_disallowed(self):
        with self.assertRaises(ValueError):
            self.run_kernel([["main", "2026-10-09", "2026-10-07", 1, 0, "unavailable"]])

    def test_reject_contemporaneous_fit(self):
        with self.assertRaises(ValueError):
            self.run_kernel([["main", "2026-10-09", "2026-10-09", 1, 0.1, "available"]])

    def test_reject_negative_pressure(self):
        with self.assertRaises(ValueError):
            self.run_kernel([["main", "2026-10-09", "2026-10-07", 1, -0.1, "available"]])

    def test_interpolation_and_tail(self):
        kernel, _ = self.run_kernel([
            ["main", "2026-10-09", "2026-10-07", 0, 0.4, "available"],
            ["main", "2026-10-09", "2026-10-07", 2, 0.2, "available"],
        ])
        self.assertTrue(np.allclose(kernel["main"]["2026-10-09"][:4], [0, .3, .2, 0]))

    def test_pressure_crosses_gap_by_wall_seconds(self):
        k = np.zeros(DEADLINE_MAX + 1)
        k[3], k[8] = .3, .1
        fills = [(1, 2, 100, 1000, "a"), (4, 2, 200, 1000, "a"), (9, 2, 100, 1000, "b")]
        case = pressure_cost(fills, 3000, k)
        self.assertAlmostEqual(case, (2*.3 + 2*.1)/3)

    def test_zero_without_earlier_own_fill(self):
        self.assertEqual(pressure_cost([(1, 2, 100, 1000, "a")], 1000, np.ones(DEADLINE_MAX+1)), 0.)


if __name__ == "__main__":
    unittest.main()
