"""Unit tests for the dataset loader."""

from __future__ import annotations

import unittest

from fts_project.data import load_series


class TestData(unittest.TestCase):
    def test_shapes(self) -> None:
        expected = {
            ("hourly", "train"): 26304,
            ("hourly", "test"): 4344,
            ("daily", "train"): 1096,
            ("daily", "test"): 181,
        }
        for (resolution, split), n in expected.items():
            with self.subTest(resolution=resolution, split=split):
                df = load_series(resolution, split)
                self.assertEqual(len(df), n)
                self.assertEqual(list(df.columns), ["datetime", "load_mw"])

    def test_chronological_and_clean(self) -> None:
        for resolution in ("hourly", "daily"):
            for split in ("train", "test"):
                df = load_series(resolution, split)  # type: ignore[arg-type]
                self.assertTrue(df["datetime"].is_monotonic_increasing)
                self.assertFalse(df["load_mw"].isna().any())
                self.assertFalse(df["datetime"].isna().any())

    def test_train_precedes_test(self) -> None:
        for resolution in ("hourly", "daily"):
            train = load_series(resolution, "train")  # type: ignore[arg-type]
            test = load_series(resolution, "test")  # type: ignore[arg-type]
            self.assertLess(train["datetime"].iloc[-1], test["datetime"].iloc[0])
            self.assertEqual(train["datetime"].iloc[0].year, 2016)
            self.assertEqual(test["datetime"].iloc[0].strftime("%Y-%m"), "2019-01")
            self.assertEqual(test["datetime"].iloc[-1].strftime("%Y-%m"), "2019-06")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            load_series("weekly", "train")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            load_series("daily", "validation")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
