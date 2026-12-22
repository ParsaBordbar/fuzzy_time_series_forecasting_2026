"""Unit tests for the from-scratch regression metrics."""

from __future__ import annotations

import math
import unittest

import numpy as np
import ferrifuzz as ff

from fts_project import metrics


class TestMetrics(unittest.TestCase):
    def test_known_values(self) -> None:
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.0, 2.0, 4.0]
        self.assertAlmostEqual(metrics.rmse(y_true, y_pred), math.sqrt(1 / 3))
        self.assertAlmostEqual(metrics.mae(y_true, y_pred), 1 / 3)
        self.assertAlmostEqual(metrics.mape(y_true, y_pred), 100.0 / 9.0)
        self.assertAlmostEqual(metrics.r2_score(y_true, y_pred), 0.5)

    def test_perfect_prediction(self) -> None:
        y = [3.0, 1.0, 4.0, 1.5]
        self.assertEqual(metrics.rmse(y, y), 0.0)
        self.assertEqual(metrics.mae(y, y), 0.0)
        self.assertEqual(metrics.mape(y, y), 0.0)
        self.assertEqual(metrics.r2_score(y, y), 1.0)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            metrics.rmse([1.0, 2.0], [1.0])

    def test_mape_skips_zero_targets(self) -> None:
        # Second target is zero and must be ignored.
        self.assertAlmostEqual(metrics.mape([0.0, 10.0], [5.0, 8.0]), 20.0)

    def test_r2_constant_target_is_nan(self) -> None:
        self.assertTrue(math.isnan(metrics.r2_score([2.0, 2.0], [1.0, 3.0])))

    def test_matches_ferrifuzz_metrics(self) -> None:
        rng = np.random.default_rng(0)
        y_true = 5000 + 1000 * rng.random(200)
        y_pred = y_true + rng.normal(0, 120, size=200)
        ours = metrics.evaluate_all(y_true.tolist(), y_pred.tolist())
        theirs = ff.metrics.score(y_true.tolist(), y_pred.tolist())
        for key in ("rmse", "mae", "mape"):
            self.assertAlmostEqual(ours[key], theirs[key], places=10)


if __name__ == "__main__":
    unittest.main()
