"""Tests for the ferrifuzz-powered implementation and its equivalence to scratch."""

from __future__ import annotations

import unittest

import numpy as np

import ferrifuzz as ff

from fts_project.experiments import load_bundle
from fts_project.ferrifuzz_engine import FerrifuzzBackoffFTS, FerrifuzzEngine
from fts_project.scratch import FTSModel


class TestFerrifuzzEngine(unittest.TestCase):
    def test_forecast_is_aligned_with_test_set(self) -> None:
        bundle = load_bundle("daily")
        engine = FerrifuzzEngine(n_partitions=10, order=3).fit(bundle.train)
        result = engine.forecast(bundle.test, bundle.train)
        self.assertEqual(result.predictions.shape, bundle.test.shape)
        np.testing.assert_allclose(result.targets, bundle.test)
        self.assertTrue(np.all(np.isfinite(result.predictions)))

        # Same numbers as calling ferrifuzz directly with the training history prepended.
        model = ff.fts.FuzzyTimeSeries(n_partitions=10, order=3, margin=0.0).fit(bundle.train.tolist())
        direct = np.asarray(model.forecast(bundle.train[-3:].tolist() + bundle.test.tolist()))
        np.testing.assert_allclose(result.predictions, direct, atol=1e-9)

    def test_metrics_match_ferrifuzz_metrics_module(self) -> None:
        bundle = load_bundle("daily")
        result = FerrifuzzEngine(n_partitions=7, order=2).fit(bundle.train).forecast(bundle.test, bundle.train)
        ours = result.metrics()
        theirs = ff.metrics.score(result.targets.tolist(), result.predictions.tolist())
        for key in ("rmse", "mae", "mape"):
            self.assertAlmostEqual(ours[key], theirs[key], places=9)
        self.assertIn("r2", ours)

    def test_library_model_summary_and_partitions(self) -> None:
        bundle = load_bundle("daily")
        model = ff.fts.FuzzyTimeSeries(n_partitions=7, order=2, margin=0.0).fit(bundle.train.tolist())
        parts = model.get_partitions()
        self.assertEqual([p.label for p in parts], [f"A{i}" for i in range(1, 8)])
        self.assertAlmostEqual(parts[0].center, bundle.train.min())
        self.assertAlmostEqual(parts[-1].center, bundle.train.max())
        self.assertIn("FLRGs", model.summary())
        expected = FTSModel(n_partitions=7, order=2).fit(bundle.train)
        self.assertEqual(len(model.get_flrgs()), len(expected.rules_))

    def test_diagnostics_report_unmatched_rate(self) -> None:
        bundle = load_bundle("daily")
        engine = FerrifuzzEngine(n_partitions=30, order=15).fit(bundle.train)
        result = engine.forecast(bundle.test, bundle.train)
        # A 15-state antecedent over 30 sets almost never repeats: nearly all fall to level 0.
        self.assertGreater(result.fallback_rate(15), 0.9)
        self.assertTrue(np.all((result.backoff_levels == 0) | (result.backoff_levels == 15)))

    def test_invalid_usage(self) -> None:
        with self.assertRaises(RuntimeError):
            FerrifuzzEngine().forecast([1.0, 2.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            FerrifuzzEngine(n_partitions=1)


class TestEquivalenceWithFerrifuzz(unittest.TestCase):
    """Scratch (fallback off) must reproduce ferrifuzz's forecasts exactly."""

    def test_matches_ferrifuzz_for_grid_points(self) -> None:
        for resolution in ("daily", "hourly"):
            bundle = load_bundle(resolution)
            for mf_type in ("triangle", "gaussian"):
                for n_partitions in (10, 30):
                    for order in (1, 2, 3, 5, 10):
                        with self.subTest(resolution=resolution, mf_type=mf_type, n=n_partitions, k=order):
                            scratch = FTSModel(
                                n_partitions=n_partitions,
                                order=order,
                                mf_type=mf_type,
                                fallback=False,
                            ).fit(bundle.train)
                            library = FerrifuzzEngine(
                                n_partitions=n_partitions, order=order, mf_type=mf_type
                            ).fit(bundle.train)
                            a = scratch.forecast(bundle.test, history=bundle.train).predictions
                            b = library.forecast(bundle.test, bundle.train).predictions
                            np.testing.assert_allclose(a, b, atol=1e-8)

    def test_ferrifuzz_backoff_model_matches_scratch(self) -> None:
        for resolution, order, n_partitions in (("daily", 3, 10), ("daily", 10, 5), ("hourly", 5, 15)):
            with self.subTest(resolution=resolution, order=order, n=n_partitions):
                bundle = load_bundle(resolution)
                scratch = FTSModel(n_partitions=n_partitions, order=order).fit(bundle.train)
                mixed = FerrifuzzBackoffFTS(n_partitions=n_partitions, order=order).fit(bundle.train)
                a = scratch.forecast(bundle.test, history=bundle.train)
                b = mixed.forecast(bundle.test, history=bundle.train)
                np.testing.assert_allclose(a.predictions, b.predictions, atol=1e-9)
                np.testing.assert_array_equal(a.backoff_levels, b.backoff_levels)


if __name__ == "__main__":
    unittest.main()
