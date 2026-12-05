from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ams520_summary import (KAPPA, load_tables, matched_dollars, matched_rankings,
                            static_results, validate_evidence)

class SummaryReproductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.manifest = load_tables(ROOT / 'submission_data')

    def test_all_core_report_claims(self):
        checks = validate_evidence(self.tables)
        self.assertEqual(len(checks), 9)
        self.assertTrue(all(checks.values()), [name for name, passed in checks.items() if not passed])

    def test_matched_exception_compares_completions_with_same_denominator(self):
        frame = matched_dollars(self.tables['dollar'])
        row = frame.query('target_usd == 750_000 and deadline_min == 15').set_index('policy')
        self.assertEqual(row.loc['fastest_feasible', 'completed_on_same_marked_starts'], 33)
        self.assertEqual(row.loc['flex_slopes', 'completed_on_same_marked_starts'], 23)
        gap = row.loc['flex_slopes', 'cvar95_bp'] - row.loc['fastest_feasible', 'cvar95_bp']
        self.assertAlmostEqual(gap, -.20465522565787)
        self.assertAlmostEqual(gap * 750_000 / KAPPA, -15.3491419243)
        ranks = matched_rankings(frame)
        self.assertEqual(ranks.loc[~ranks.fastest_led_cvar, 'lowest_cvar'].tolist(), ['Monotone · levels'])

    def test_static_aggregates_reproduce(self):
        fit = static_results(self.tables['static'])
        self.assertAlmostEqual(fit.loc['Power', 'reduction_pct'], 8.300901780467129)
        self.assertAlmostEqual(fit.loc['Flexible', 'reduction_pct'], 13.983820770329181)

    def test_invalid_checksum_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            for path in (ROOT / 'submission_data').glob('*'):
                if path.is_file():
                    (target / path.name).write_bytes(path.read_bytes())
            path = target / 'static_cost_rmse.csv'
            path.write_bytes(path.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load_tables(target)

    def test_pressure_crossings_precise_anchors(self):
        rows = (self.tables['pressure_crossings'].query("depth == 'top3' and half_life_s == 30")
                .set_index('policy').cvar_first_cheaper_coefficient)
        self.assertAlmostEqual(rows['power_slope_changes'], .10578742913676963)
        self.assertAlmostEqual(rows['twap'], .1191619823275975)

    def test_matching_keys_cannot_be_duplicated(self):
        data = self.tables['dollar'].copy()
        pick = data.index[data.panel.eq('through_1250k_shared')][:2]
        data.loc[pick[1], 'policy'] = data.loc[pick[0], 'policy']
        with self.assertRaisesRegex(ValueError, 'cohort or dimensions'):
            matched_dollars(data)

if __name__ == '__main__':
    unittest.main()
