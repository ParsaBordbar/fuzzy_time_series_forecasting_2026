"""Austria electricity-load fuzzy time series project (from-scratch + ferrifuzz)."""

from .data import load_series
from .metrics import evaluate_all

__all__ = ["load_series", "evaluate_all"]
