"""Unit tests for evaluation metrics (MAE, RMSE, Bland-Altman, etc.)."""

import unittest
from evaluation.metrics import (
    mae, rmse, mape, correlation, bland_altman, compare_vital,
    compare_all, paper_comparison_targets,
)


class TestMetrics(unittest.TestCase):

    def test_mae(self):
        self.assertAlmostEqual(mae([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertAlmostEqual(mae([1, 2, 3], [2, 2, 2]), 2 / 3)
        self.assertIsNone(mae([], []))

    def test_rmse(self):
        self.assertAlmostEqual(rmse([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertAlmostEqual(rmse([1, 2, 3], [2, 2, 2]),
                               ((1 + 0 + 1) / 3) ** 0.5)

    def test_mape(self):
        self.assertAlmostEqual(mape([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertAlmostEqual(mape([1, 2, 3], [2, 2, 2]),
                               (0.5 + 0.0 + 0.5) / 3 * 100)

    def test_correlation(self):
        self.assertAlmostEqual(correlation([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(correlation([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(correlation([1, 1, 1], [1, 2, 3]))

    def test_bland_altman(self):
        result = bland_altman([1, 2, 3], [1, 2, 3])
        self.assertEqual(result["mean_diff"], 0.0)
        self.assertEqual(result["std_diff"], 0.0)
        self.assertEqual(result["loa_lower"], 0.0)
        self.assertEqual(result["loa_upper"], 0.0)

    def test_compare_vital(self):
        result = compare_vital("HR", [80.0, 82.0, 78.0], [80.0, 82.0, 78.0])
        self.assertEqual(result.n_pairs, 3)
        self.assertEqual(result.mae, 0.0)
        self.assertEqual(result.valid_percentage, 100.0)

    def test_compare_vital_with_missing(self):
        result = compare_vital("HR", [80.0, None, 78.0], [80.0, 82.0, 78.0])
        self.assertEqual(result.n_pairs, 2)
        self.assertEqual(result.valid_percentage, 2 / 3 * 100)

    def test_paper_comparison_targets(self):
        targets = paper_comparison_targets()
        self.assertIn("HR", targets)
        self.assertIn("RR", targets)
        self.assertEqual(targets["HR"]["near_focus_mae_bpm"], 1.0)
        self.assertEqual(targets["HR"]["far_focus_mae_bpm"], 1.3)
        self.assertEqual(targets["RR"]["near_focus_mae_brpm"], 1.8)
        self.assertEqual(targets["RR"]["far_focus_mae_brpm"], 0.7)

    def test_compare_all(self):
        camera = {"HR": [80.0, 82.0], "RR": [16.0, 18.0]}
        reference = {"HR": [80.0, 82.0], "RR": [16.0, 18.0]}
        results = compare_all(camera, reference, vitals=["HR", "RR"])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].vital, "HR")
        self.assertEqual(results[1].vital, "RR")
