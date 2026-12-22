"""Regression metrics: R^2, RMSE, MAE and MAPE (all implemented from scratch)."""

from __future__ import annotations

import math
from typing import Sequence


def _pairs(y_true: Sequence[float], y_pred: Sequence[float]) -> list[tuple[float, float]]:
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)} values but y_pred has {len(y_pred)}"
        )
    return list(zip(y_true, y_pred))


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root mean squared error (MW)."""
    pairs = _pairs(y_true, y_pred)
    if not pairs:
        return float("nan")
    return math.sqrt(sum((t - p) ** 2 for t, p in pairs) / len(pairs))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute error (MW)."""
    pairs = _pairs(y_true, y_pred)
    if not pairs:
        return float("nan")
    return sum(abs(t - p) for t, p in pairs) / len(pairs)


def mape(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute percentage error in percent (zero targets are skipped)."""
    pairs = [(t, p) for t, p in _pairs(y_true, y_pred) if t != 0]
    if not pairs:
        return float("nan")
    return 100.0 * sum(abs((t - p) / t) for t, p in pairs) / len(pairs)


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Coefficient of determination: 1 - SS_res / SS_tot."""
    pairs = _pairs(y_true, y_pred)
    if not pairs:
        return float("nan")
    mean_true = sum(t for t, _ in pairs) / len(pairs)
    ss_res = sum((t - p) ** 2 for t, p in pairs)
    ss_tot = sum((t - mean_true) ** 2 for t, _ in pairs)
    if ss_tot == 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def evaluate_all(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Return all four metrics in one dictionary."""
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }
