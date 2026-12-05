"""Regression tests for weighted VaR/CVaR and exact ranking intervals."""

import math
import unittest

import numpy as np

from risk import cvar_intervals, weighted_risk


class WeightedRiskTests(unittest.TestCase):
    def test_discrete_cdf_exact_boundary(self):
        mean, var, cvar = weighted_risk([0, 100], [95, 5])
        self.assertAlmostEqual(mean, 5)
        self.assertEqual(var, 0)
        self.assertAlmostEqual(cvar, 100)

    def test_fractional_cutoff(self):
        mean, var, cvar = weighted_risk([0, 5, 100], [.90, .08, .02])
        self.assertAlmostEqual(mean, 2.4)
        self.assertEqual(var, 5)
        self.assertAlmostEqual(cvar, 43)

    def test_zero_weight_outlier(self):
        mean, var, cvar = weighted_risk([1, 17, 300], [3, 1, 0])
        self.assertAlmostEqual(mean, 5)
        self.assertEqual(var, 17)
        self.assertAlmostEqual(cvar, 17)

    def test_negative_tail(self):
        self.assertEqual(weighted_risk([-5, -3], [1, 1]), (-4, -3, -3))

    def test_bad_input(self):
        for weights in ([0], [-1], [math.nan], [1, 1]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                weighted_risk([3], weights)
        with self.assertRaises(ValueError):
            weighted_risk([math.inf], [1])
        with self.assertRaises(ValueError):
            weighted_risk([3], [1], 1)


class BreakEvenTests(unittest.TestCase):
    def test_identical_reordered_lines(self):
        self.assertEqual(cvar_intervals([3, 2], [1, 2], [2, 3], [2, 1], [.5, .5], 100), [])

    def test_single_root(self):
        self.assertEqual(cvar_intervals([3], [1], [2], [2], [1], 3), [(1, 3)])
        self.assertEqual(cvar_intervals([2], [2], [3], [1], [1], 3), [(0, 1)])

    def test_tail_membership_switch_changes_crossing(self):
        # Fastest switches its worst loss at x=1.5; its CVaR then crosses paced at x=5/3.
        actual = cvar_intervals([1, 7], [3, 1], [2, 5], [4, 2], [.5, .5], 4)
        self.assertEqual(len(actual), 1)
        np.testing.assert_allclose(actual[0], (5 / 3, 4))

    def test_two_disjoint_favorable_intervals(self):
        # Fastest switches from a flat worst loss to its steeper loss at x=1.
        actual = cvar_intervals([0, 1], [3, 2], [2, -2], [0, 4], [.5, .5], 5)
        np.testing.assert_allclose(actual, [(0, .5), (2, 5)])

    def test_tie_at_single_interior_point_splits_intervals(self):
        actual = cvar_intervals([1, 1], [1, 1], [3, -1], [0, 2], [1, 1], 4)
        self.assertEqual(actual, [(0, 2), (2, 4)])

    def test_tie_at_both_domain_ends_has_no_improvement(self):
        actual = cvar_intervals([1], [1], [1], [1], [1], 0)
        self.assertEqual(actual, [])
        actual = cvar_intervals([1], [1], [2], [1], [1], 0)
        self.assertEqual(actual, [(0, 0)])

    def test_dense_queries_match_intervals_for_random_losses(self):
        rng = np.random.default_rng(306)
        for _ in range(30):
            a, b = rng.normal(size=(2, 12))
            g, h = rng.uniform(size=(2, 12))
            w = rng.uniform(size=12)
            intervals = cvar_intervals(a, g, b, h, w, 15)
            for point in np.linspace(0, 15, 80):
                delta = weighted_risk(a + g * point, w)[2] - weighted_risk(b + h * point, w)[2]
                if abs(delta) < 1e-10:
                    continue
                self.assertEqual(delta < 0, any(lo <= point <= hi for lo, hi in intervals))


if __name__ == "__main__":
    unittest.main()


