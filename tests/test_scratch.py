"""Unit tests for the from-scratch FTS implementation."""

from __future__ import annotations

import unittest

import numpy as np

from fts_project.data import load_series
from fts_project.scratch import (
    BellMF,
    FTSModel,
    GaussianMF,
    TrapezoidalMF,
    TriangularMF,
    build_partitions,
)

TOY = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]


class TestMembershipFunctions(unittest.TestCase):
    def test_triangle(self) -> None:
        mf = TriangularMF(0.0, 5.0, 10.0)
        self.assertAlmostEqual(mf.membership(5.0), 1.0)
        self.assertAlmostEqual(mf.membership(0.0), 0.0)
        self.assertAlmostEqual(mf.membership(10.0), 0.0)
        self.assertAlmostEqual(mf.membership(2.5), 0.5)
        self.assertAlmostEqual(mf.membership(7.5), 0.5)
        self.assertEqual(mf.membership(-3.0), 0.0)
        self.assertEqual(mf.membership(13.0), 0.0)

    def test_trapezoid(self) -> None:
        mf = TrapezoidalMF(0.0, 2.0, 6.0, 10.0)
        self.assertAlmostEqual(mf.membership(1.0), 0.5)
        self.assertAlmostEqual(mf.membership(3.0), 1.0)
        self.assertAlmostEqual(mf.membership(8.0), 0.5)
        self.assertEqual(mf.membership(-1.0), 0.0)

    def test_gaussian_and_bell_peak_at_center(self) -> None:
        g = GaussianMF(mean=4.0, sigma=2.0)
        b = BellMF(center=4.0, width=2.0, slope=2.0)
        self.assertAlmostEqual(g.membership(4.0), 1.0)
        self.assertAlmostEqual(b.membership(4.0), 1.0)
        self.assertLess(g.membership(6.0), 1.0)
        self.assertLess(b.membership(6.0), 1.0)
        self.assertGreater(g.membership(5.0), g.membership(7.0))

    def test_vectorised_scalar_and_array_agree(self) -> None:
        mf = TriangularMF(0.0, 5.0, 10.0)
        xs = [0.0, 1.5, 5.0, 8.2, 10.0]
        arr = mf.membership(np.array(xs))
        for x, v in zip(xs, arr):
            self.assertAlmostEqual(v, mf.membership(x))

    def test_partitions_cover_universe_with_edge_clamping(self) -> None:
        parts = build_partitions(np.linspace(0, 10, 50), 5, "triangle")
        self.assertEqual([p.label for p in parts], ["A1", "A2", "A3", "A4", "A5"])
        self.assertEqual([p.center for p in parts], [0.0, 2.5, 5.0, 7.5, 10.0])
        # Edge sets are clamped shoulders: membership 1 at the universe bounds.
        self.assertAlmostEqual(parts[0].membership(0.0), 1.0)
        self.assertAlmostEqual(parts[-1].membership(10.0), 1.0)

    def test_equal_frequency_partitions_span_universe(self) -> None:
        rng = np.random.default_rng(1)
        values = rng.lognormal(mean=8.5, sigma=0.3, size=500)
        parts = build_partitions(values, 10, "triangle", strategy="equal_frequency")
        centers = np.array([p.center for p in parts])
        self.assertTrue(np.all(np.diff(centers) > 0))
        self.assertAlmostEqual(centers[0], values.min())
        self.assertAlmostEqual(centers[-1], values.max())


class TestRulesAndForecasting(unittest.TestCase):
    def test_rule_counts_order_1(self) -> None:
        model = FTSModel(n_partitions=2, order=1).fit(TOY)
        self.assertEqual([p.center for p in model.partitions_], [0.0, 1.0])
        self.assertEqual(model.rules_[(0,)], {0: 2, 1: 2})
        self.assertEqual(model.rules_[(1,)], {0: 1, 1: 4})

    def test_rule_counts_order_2(self) -> None:
        model = FTSModel(n_partitions=2, order=2).fit(TOY)
        self.assertEqual(model.rules_[(0, 0)], {1: 2})
        self.assertEqual(model.rules_[(0, 1)], {1: 2})
        self.assertEqual(model.rules_[(1, 1)], {1: 2, 0: 1})
        self.assertEqual(model.rules_[(1, 0)], {0: 1})

    def test_defuzzification_mean_of_consequent_centers(self) -> None:
        model = FTSModel(n_partitions=2, order=2).fit(TOY)
        # Antecedent (1, 1) has consequents {0: 1, 1: 2} -> centres {0, 1} -> mean 0.5
        prediction, level = model._predict_window(np.array([1, 1]))
        self.assertEqual(level, 2)
        self.assertAlmostEqual(prediction, 0.5)

    def test_frequency_weighted_defuzzification(self) -> None:
        model = FTSModel(n_partitions=2, order=2, defuzz="frequency").fit(TOY)
        # Consequents {1: 2, 0: 1} -> (1*2 + 0*1) / 3
        prediction, _ = model._predict_window(np.array([1, 1]))
        self.assertAlmostEqual(prediction, 2.0 / 3.0)

    def test_backoff_to_shorter_antecedent(self) -> None:
        model = FTSModel(n_partitions=2, order=3, fallback=True).fit(TOY)
        # Window (0, 0, 0) is unseen; its suffix (0, 0) maps to consequent {1}.
        history = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        result = model.forecast([0.2], history=history)
        self.assertEqual(int(result.backoff_levels[0]), 2)
        self.assertAlmostEqual(float(result.predictions[0]), 1.0)
        self.assertEqual(result.backoff_counts, {2: 1})

    def test_without_fallback_uses_last_partition_center(self) -> None:
        model = FTSModel(n_partitions=2, order=3, fallback=False).fit(TOY)
        history = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        result = model.forecast([0.2], history=history)
        self.assertEqual(int(result.backoff_levels[0]), 0)
        self.assertAlmostEqual(float(result.predictions[0]), 0.0)

    def test_last_resort_when_even_single_state_is_unseen(self) -> None:
        model = FTSModel(n_partitions=3, order=1).fit([0.0, 1.0, 0.0, 1.0, 0.0, 10.0])
        # Highest partition (centre 10) appeared only as a consequent, never as an antecedent.
        result = model.forecast([10.0], history=[0.0, 1.0, 0.0, 1.0, 0.0, 10.0])
        self.assertEqual(int(result.backoff_levels[0]), 0)
        self.assertAlmostEqual(float(result.predictions[0]), 10.0)

    def test_out_of_universe_values_are_clamped(self) -> None:
        train = np.linspace(0.0, 10.0, 101)
        model = FTSModel(n_partitions=5, order=1).fit(train)
        np.testing.assert_array_equal(model.fuzzify([-100.0, 100.0]), [0, 4])
        result = model.forecast([-50.0, 50.0], history=[5.0])
        self.assertEqual(result.n_clamped, 2)
        self.assertTrue(np.all(result.predictions >= 0.0))
        self.assertTrue(np.all(result.predictions <= 10.0))
        # Out-of-range readings map to the same state as the nearest universe bound.
        np.testing.assert_allclose(
            model.forecast([-50.0], history=[5.0]).predictions,
            model.forecast([0.0], history=[5.0]).predictions,
        )
        np.testing.assert_allclose(
            model.forecast([50.0], history=[5.0]).predictions,
            model.forecast([10.0], history=[5.0]).predictions,
        )
        # On a monotone ramp above the universe, A5 -> A5 is a real rule, so the
        # clamped reading after 9 MW forecasts the top centre (10 MW).
        top = model.forecast([50.0], history=[9.0])
        self.assertEqual(top.n_clamped, 1)
        self.assertAlmostEqual(float(top.predictions[0]), 10.0)

    def test_forecast_alignment_without_and_with_history(self) -> None:
        model = FTSModel(n_partitions=3, order=3).fit(TOY)
        result = model.forecast(TOY)
        self.assertEqual(len(result.predictions), len(TOY) - 3)
        np.testing.assert_allclose(result.targets, TOY[3:])

        test = np.array([0.4, 0.9, 0.1])
        result = model.forecast(test, history=TOY[-3:])
        self.assertEqual(len(result.predictions), len(test))
        np.testing.assert_allclose(result.targets, test)

    def test_no_lookahead_future_values_do_not_change_past_forecasts(self) -> None:
        model = FTSModel(n_partitions=3, order=2).fit(TOY)
        result_a = model.forecast([0.2, 0.8, 0.3, 1.0, 0.5], history=TOY[-2:])
        result_b = model.forecast([0.2, 0.8, 0.3, 0.0, 0.0], history=TOY[-2:])
        # Forecasts for the first three test points must not depend on later readings.
        np.testing.assert_allclose(result_a.predictions[:3], result_b.predictions[:3])

    def test_membership_shape_does_not_change_forecasts(self) -> None:
        train = load_series("daily", "train")["load_mw"].to_numpy()[:400]
        test = load_series("daily", "train")["load_mw"].to_numpy()[400:520]
        predictions = {}
        for mf_type in ("triangle", "trapezoid", "gaussian", "bell"):
            model = FTSModel(n_partitions=7, order=3, mf_type=mf_type).fit(train)
            predictions[mf_type] = model.forecast(test, history=train[-3:]).predictions
        for mf_type in ("trapezoid", "gaussian", "bell"):
            np.testing.assert_allclose(predictions[mf_type], predictions["triangle"], atol=1e-12)

    def test_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            FTSModel(n_partitions=1)
        with self.assertRaises(ValueError):
            FTSModel(order=0)
        with self.assertRaises(ValueError):
            FTSModel(mf_type="cosine")
        with self.assertRaises(ValueError):
            FTSModel(partitioner="kmeans")
        with self.assertRaises(ValueError):
            FTSModel(defuzz="weighted")
        with self.assertRaises(ValueError):
            FTSModel(order=5).fit([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            FTSModel().fit([1.0, float("nan"), 3.0])
        with self.assertRaises(RuntimeError):
            FTSModel().forecast([1.0, 2.0])

    def test_rule_table_labels(self) -> None:
        model = FTSModel(n_partitions=2, order=2).fit(TOY)
        rows = model.rules_table()
        rules = {row["rule"] for row in rows}
        self.assertIn("IF P(t-2) is A1 AND P(t-1) is A1 THEN P(t) is A2", rules)
        self.assertEqual(sum(int(r["count"]) for r in rows), len(TOY) - 2)


if __name__ == "__main__":
    unittest.main()
