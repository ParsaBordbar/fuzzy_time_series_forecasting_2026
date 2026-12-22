"""Dataset loading helpers for the Austria national electricity-load series."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

Resolution = Literal["hourly", "daily"]
Split = Literal["train", "test"]


def data_path(resolution: Resolution, split: Split) -> Path:
    """Return the CSV path for a resolution/split pair."""
    if resolution not in ("hourly", "daily"):
        raise ValueError(f"resolution must be 'hourly' or 'daily', got {resolution!r}")
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    return DATA_DIR / f"austria_load_{resolution}_{split}.csv"


def load_series(resolution: Resolution, split: Split) -> pd.DataFrame:
    """Load one CSV with parsed ``datetime`` and float ``load_mw``.

    Rows are kept in their original chronological order (never shuffled).
    """
    df = pd.read_csv(data_path(resolution, split))
    expected = ["datetime", "load_mw"]
    if list(df.columns) != expected:
        raise ValueError(f"Unexpected columns {list(df.columns)}; expected {expected}")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["load_mw"] = df["load_mw"].astype(float)
    if df["load_mw"].isna().any():
        raise ValueError(f"Missing load_mw values in {resolution}/{split}")
    return df
