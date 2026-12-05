"""Regression checks for the published sensitivity and tail aggregates."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ams520_execution_sensitivities import sensitivity_checks
from ams520_summary import load_tables


class ExecutionSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.tables, _ = load_tables(ROOT / "submission_data")

    def test_public_sensitivity_tables_reconcile(self):
        checks = sensitivity_checks(self.tables)
        self.assertEqual(len(checks), 6)
        self.assertTrue(all(checks.values()), checks)

    def test_tail_component_must_reconcile_to_total(self):
        tail = self.tables["tail_attribution"]
        row = tail.index[tail.policy.eq("fastest_feasible")][0]
        tail.loc[row, "tail_timing_bps"] += 1
        checks = sensitivity_checks(self.tables)
        failures = [name for name, passed in checks.items() if not passed]
        self.assertEqual(failures, [
            "The same total-loss tail weights recover the published CVaR and tail counts"
        ])
