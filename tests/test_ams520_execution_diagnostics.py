from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ams520_execution_diagnostics import execution_diagnostics
from ams520_summary import load_tables


class ExecutionDiagnosticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, _ = load_tables(ROOT / "submission_data")

    def test_paired_ablation_keeps_base_and_exact_support(self):
        pairs = execution_diagnostics(self.tables)["paired"].set_index("model")
        self.assertEqual(len(pairs), 4)
        self.assertTrue(pairs.matched_cases.eq(14).all())
        self.assertTrue(pairs.holm_adjusted_p.eq(1).all())
        self.assertTrue(pairs.equal_date_delta_walking_bps.eq(0).all())
        self.assertAlmostEqual(
            pairs.loc["flex_slopes", "equal_date_delta_timing_bps"], -.112819447
        )

    def test_marked_cost_and_waiting_exposure_remain_separate(self):
        results = execution_diagnostics(self.tables)
        marked = results["marked"].set_index("policy")
        exposure = results["exposure"].set_index("policy")
        self.assertTrue(marked.common_case_count.eq(39).all())
        self.assertTrue(exposure.start_count.eq(53).all())
        self.assertEqual(exposure.completed_count.tolist(), [51, 41, 12])
        self.assertAlmostEqual(exposure.loc["twap", "exposure_multiple"], 6.40948654406, places=4)
        self.assertLess(marked.loc["twap", "own_mean_bp"], marked.loc["fastest_feasible", "own_mean_bp"])
        self.assertGreater(marked.loc["twap", "own_cvar95_bp"], marked.loc["fastest_feasible", "own_cvar95_bp"])

    def test_inconsistent_signed_cost_raises(self):
        modified = self.tables["unit_paired"].copy()
        modified.loc[0, "equal_date_delta_walking_bps"] += .001
        with self.assertRaisesRegex(ValueError, "does not reconcile"):
            execution_diagnostics({**self.tables, "unit_paired": modified})


if __name__ == "__main__":
    unittest.main()

