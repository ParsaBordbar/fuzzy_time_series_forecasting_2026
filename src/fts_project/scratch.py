"""From-scratch fuzzy time series (Chen 1996) — FOFTS and HOFTS.

This module implements the whole pipeline required by the assignment without any
pre-built fuzzy time-series package:

1. build a universe of discourse from the *training* data only,
2. partition it into ``n`` fuzzy sets with a chosen membership-function shape,
3. fuzzify every observation to its maximum-membership set,
4. mine fuzzy logical relationships (antecedent window -> consequent set),
5. forecast by averaging the centres of the matched consequent sets,
6. back off to shorter antecedents when a test window was never seen in training.

Everything is deterministic and vectorised with NumPy where it matters; the rule
base is a plain ``dict`` keyed by the antecedent tuple, so lookups are O(1) even
for ~26k hourly training points and order 15.

Example
-------
>>> from fts_project.data import load_series
>>> from fts_project.scratch import FTSModel
>>> train = load_series("daily", "train")["load_mw"].to_numpy()
>>> test = load_series("daily", "test")["load_mw"].to_numpy()
>>> model = FTSModel(n_partitions=10, order=2).fit(train)
>>> result = model.forecast(test, history=train)
>>> result.predictions.shape == test.shape
True
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .metrics import evaluate_all

# ---------------------------------------------------------------------------
# Membership functions
# ---------------------------------------------------------------------------

_EPS = 1e-12


class MembershipFunction:
    """Base class: a fuzzy set's membership function ``mu(x) in [0, 1]``.

    Subclasses implement :meth:`membership`, which accepts a scalar or a NumPy
    array and returns values of the same shape. ``__call__`` is a convenience
    alias so a partition's MF can be used like a function.
    """

    name: str = "mf"

    def membership(self, x: float | np.ndarray) -> float | np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, x: float | np.ndarray) -> float | np.ndarray:
        return self.membership(x)

    # Subclasses only need to implement ``_evaluate``; this wrapper guarantees
    # the result stays inside [0, 1] and keeps scalars scalar-ish.
    def _evaluate(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


@dataclass(frozen=True)
class TriangularMF(MembershipFunction):
    """Triangular fuzzy set with feet at ``a`` and ``c`` and peak at ``b``."""

    a: float
    b: float
    c: float
    name: str = "triangle"

    def membership(self, x):
        x = np.asarray(x, dtype=float)
        if self.b > self.a:
            left = (x - self.a) / (self.b - self.a)
        else:  # left shoulder: clamped edge reaches membership 1 at the bound
            left = 1.0
        if self.c > self.b:
            right = (self.c - x) / (self.c - self.b)
        else:  # right shoulder
            right = 1.0
        mu = np.clip(np.minimum(left, right), 0.0, 1.0)
        return float(mu) if mu.ndim == 0 else mu


@dataclass(frozen=True)
class TrapezoidalMF(MembershipFunction):
    """Trapezoidal fuzzy set with a flat top on ``[b, c]``."""

    a: float
    b: float
    c: float
    d: float
    name: str = "trapezoid"

    def membership(self, x):
        x = np.asarray(x, dtype=float)
        mu = np.zeros_like(x, dtype=float)
        mu = np.where((x > self.a) & (x < self.b), (x - self.a) / max(self.b - self.a, _EPS), mu)
        mu = np.where((x >= self.b) & (x <= self.c), 1.0, mu)
        mu = np.where((x > self.c) & (x < self.d), (self.d - x) / max(self.d - self.c, _EPS), mu)
        mu = np.clip(mu, 0.0, 1.0)
        return float(mu) if mu.ndim == 0 else mu


@dataclass(frozen=True)
class GaussianMF(MembershipFunction):
    """Gaussian fuzzy set centred at ``mean`` with standard deviation ``sigma``."""

    mean: float
    sigma: float
    name: str = "gaussian"

    def membership(self, x):
        x = np.asarray(x, dtype=float)
        mu = np.exp(-0.5 * ((x - self.mean) / max(self.sigma, _EPS)) ** 2)
        return float(mu) if mu.ndim == 0 else mu


@dataclass(frozen=True)
class BellMF(MembershipFunction):
    """Generalised bell: ``1 / (1 + |(x - center) / width| ** (2 * slope))``."""

    center: float
    width: float
    slope: float = 2.0
    name: str = "bell"

    def membership(self, x):
        x = np.asarray(x, dtype=float)
        mu = 1.0 / (1.0 + np.abs((x - self.center) / max(self.width, _EPS)) ** (2.0 * self.slope))
        return float(mu) if mu.ndim == 0 else mu


MF_TYPES = {
    "triangle": TriangularMF,
    "trapezoid": TrapezoidalMF,
    "gaussian": GaussianMF,
    "bell": BellMF,
}


def make_mf(
    mf_type: str,
    center: float,
    left: float,
    right: float,
    lo: float | None = None,
    hi: float | None = None,
) -> MembershipFunction:
    """Build the MF for a partition centred at ``center``.

    ``left``/``right`` are the neighbouring centres (mirrored at the edges so the
    outer sets get the same width as the inner ones). Every shape peaks at
    ``center`` and overlaps only its immediate neighbours, so the value with the
    highest membership is always the one closest to a partition centre.
    """
    lo = left if lo is None else lo
    hi = right if hi is None else hi
    if mf_type == "triangle":
        # Edge triangles are clamped to the universe: their feet sit on the bound.
        return TriangularMF(a=max(left, lo), b=center, c=min(right, hi))
    dl = max(center - left, _EPS)  # distance to the left neighbour
    dr = max(right - center, _EPS)
    if mf_type == "trapezoid":
        # Flat top of half-width 0.2*step, shoulders reaching 0.6*step from centre.
        return TrapezoidalMF(
            a=max(center - 0.6 * dl, lo),
            b=max(center - 0.2 * dl, lo),
            c=min(center + 0.2 * dr, hi),
            d=min(center + 0.6 * dr, hi),
        )
    if mf_type == "gaussian":
        sigma = max(0.5 * min(dl, dr), _EPS)  # same sigma = step/2 as ferrifuzz
        return GaussianMF(mean=center, sigma=sigma)
    if mf_type == "bell":
        width = max(0.5 * min(dl, dr), _EPS)
        return BellMF(center=center, width=width, slope=2.0)
    raise ValueError(f"unknown mf_type {mf_type!r}; choose from {sorted(MF_TYPES)}")


# ---------------------------------------------------------------------------
# Partitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Partition:
    """One linguistic term of the universe, e.g. ``A3`` with centre 6120 MW."""

    index: int
    label: str
    center: float
    mf: MembershipFunction

    def membership(self, x):
        return self.mf.membership(x)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Partition({self.label!r}, center={self.center:.1f})"


def _partition_centers(
    values: np.ndarray, n_partitions: int, strategy: str, lo: float, hi: float
) -> np.ndarray:
    """Return ``n_partitions`` strictly increasing centres over ``[lo, hi]``."""
    if not lo < hi:
        raise ValueError(f"training series is constant ({lo}); cannot build a universe")
    if strategy == "equal_width":
        return np.linspace(lo, hi, n_partitions)
    if strategy == "equal_frequency":
        # Mid-points of equal-count bins: each set covers ~1/n of the observations.
        edges = np.quantile(values, np.linspace(0.0, 1.0, n_partitions + 1))
        centers = 0.5 * (edges[:-1] + edges[1:])
        # The outer sets are widened to the universe bounds so the whole range is
        # covered by at least one fuzzy set.
        centers[0], centers[-1] = lo, hi
        # Guard against ties in discrete/degenerate data.
        if np.any(np.diff(centers) <= 0):
            centers = np.linspace(lo, hi, n_partitions)
        return centers
    raise ValueError(f"unknown partitioner {strategy!r}; choose 'equal_width' or 'equal_frequency'")


def build_partitions(
    values: Sequence[float] | np.ndarray,
    n_partitions: int,
    mf_type: str = "triangle",
    strategy: str = "equal_width",
    universe: tuple[float, float] | None = None,
) -> list[Partition]:
    """Create ``n_partitions`` fuzzy sets spanning the training universe."""
    if n_partitions < 2:
        raise ValueError("n_partitions must be >= 2")
    if mf_type not in MF_TYPES:
        raise ValueError(f"unknown mf_type {mf_type!r}; choose from {sorted(MF_TYPES)}")
    values = np.asarray(values, dtype=float)
    lo, hi = (float(values.min()), float(values.max())) if universe is None else universe
    centers = _partition_centers(values, n_partitions, strategy, lo, hi)
    centers = np.asarray(centers, dtype=float)

    step_lo = centers[1] - centers[0]
    step_hi = centers[-1] - centers[-2]
    partitions: list[Partition] = []
    for i, center in enumerate(centers):
        # Neighbour positions are mirrored at both ends so edge sets keep full width.
        left = centers[i - 1] if i > 0 else centers[0] - step_lo
        right = centers[i + 1] if i < len(centers) - 1 else centers[-1] + step_hi
        mf = make_mf(mf_type, float(center), float(left), float(right), lo, hi)
        partitions.append(Partition(index=i, label=f"A{i + 1}", center=float(center), mf=mf))
    return partitions


# ---------------------------------------------------------------------------
# Forecast container
# ---------------------------------------------------------------------------


@dataclass
class ForecastResult:
    """One-step-ahead forecasts plus diagnostics used in the report.

    Attributes
    ----------
    predictions:
        Crisp forecasts, aligned with ``targets``.
    targets:
        The observed values being predicted (never used as inputs).
    backoff_levels:
        For every forecast, the antecedent length actually used (``order`` means
        the full window matched, ``1`` means the model backed off to FOFTS,
        ``0`` means no rule matched at all and the last partition centre was used).
    n_clamped:
        Number of input readings outside the training universe (edge-clamped).
    """

    predictions: np.ndarray
    targets: np.ndarray
    backoff_levels: np.ndarray
    n_clamped: int

    def metrics(self) -> dict[str, float]:
        return evaluate_all(self.targets.tolist(), self.predictions.tolist())

    @property
    def backoff_counts(self) -> dict[int, int]:
        return {int(k): int(v) for k, v in sorted(Counter(self.backoff_levels.tolist()).items())}

    def fallback_rate(self, order: int) -> float:
        """Fraction of forecasts that needed *any* backoff (level < ``order``)."""
        if len(self.backoff_levels) == 0:
            return float("nan")
        return float(np.mean(self.backoff_levels < order))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class FTSModel:
    """Chen-style fuzzy time series model of arbitrary order.

    Parameters
    ----------
    n_partitions:
        Number of fuzzy sets ``n`` in the universe (>= 2).
    order:
        Antecedent length ``k``. ``1`` is FOFTS; ``>= 2`` is HOFTS.
    mf_type:
        ``"triangle"``, ``"trapezoid"``, ``"gaussian"`` or ``"bell"``.
    partitioner:
        ``"equal_width"`` (uniform grid) or ``"equal_frequency"`` (quantile bins).
    margin:
        Fraction of the training range added on each side of the universe.
        Default ``0.0``: the universe is exactly ``[min(train), max(train)]``.
    defuzz:
        ``"mean"`` (classic Chen: average of consequent centres) or
        ``"frequency"`` (weight consequents by how often they followed).
    fallback:
        If True, unmatched windows back off to shorter antecedents (k-1, ..., 1).
        If False, an unmatched window immediately uses the centre of its last
        partition, which is exactly what ``ferrifuzz.fts.FuzzyTimeSeries`` does.
    """

    def __init__(
        self,
        n_partitions: int = 7,
        order: int = 1,
        mf_type: str = "triangle",
        partitioner: str = "equal_width",
        margin: float = 0.0,
        defuzz: str = "mean",
        fallback: bool = True,
    ) -> None:
        if n_partitions < 2:
            raise ValueError("n_partitions must be >= 2")
        if order < 1:
            raise ValueError("order must be >= 1")
        if mf_type not in MF_TYPES:
            raise ValueError(f"unknown mf_type {mf_type!r}; choose from {sorted(MF_TYPES)}")
        if partitioner not in ("equal_width", "equal_frequency"):
            raise ValueError(
                f"unknown partitioner {partitioner!r}; choose 'equal_width' or 'equal_frequency'"
            )
        if defuzz not in ("mean", "frequency"):
            raise ValueError(f"unknown defuzz {defuzz!r}; choose 'mean' or 'frequency'")
        if margin < 0:
            raise ValueError("margin must be >= 0")

        self.n_partitions = n_partitions
        self.order = order
        self.mf_type = mf_type
        self.partitioner = partitioner
        self.margin = margin
        self.defuzz = defuzz
        self.fallback = fallback

        self.universe_: tuple[float, float] | None = None
        self.partitions_: list[Partition] = []
        self.centers_: np.ndarray | None = None
        self.rules_: dict[tuple[int, ...], dict[int, int]] = {}
        # One FLRG dictionary per antecedent length 1..order, so that an unmatched
        # order-k window can back off to order k-1, ..., 1 in O(1) per level.
        self.rules_by_order_: dict[int, dict[tuple[int, ...], dict[int, int]]] = {}

    # -- fitting ---------------------------------------------------------

    def fit(self, series: Sequence[float] | np.ndarray) -> "FTSModel":
        """Learn the universe, the partitions and the FLRG rule base."""
        values = np.asarray(series, dtype=float).ravel()
        if values.size <= self.order:
            raise ValueError(
                f"training series length ({values.size}) must be > order ({self.order})"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("training series contains NaN or infinite values")

        lo, hi = float(values.min()), float(values.max())
        pad = (hi - lo) * self.margin
        self.universe_ = (lo - pad, hi + pad)

        # Partitions are built from the *training* range only -> no test leakage.
        self.partitions_ = build_partitions(
            values,
            self.n_partitions,
            self.mf_type,
            self.partitioner,
            universe=self.universe_,
        )
        self.centers_ = np.array([p.center for p in self.partitions_], dtype=float)

        fuzzified = self.fuzzify(values)
        self._fit_rule_bases(fuzzified)
        return self

    def _fit_rule_bases(self, fuzzified: np.ndarray) -> None:
        """Build the FLRG dictionaries (one per back-off level) from fuzzy states."""
        if self.fallback:
            # Every order 1..k gets a rule base so the back-off search can query
            # the shorter antecedents directly in O(1).
            self.rules_by_order_ = {
                level: self._build_rules(fuzzified, level)
                for level in range(1, self.order + 1)
            }
        else:
            self.rules_by_order_ = {self.order: self._build_rules(fuzzified, self.order)}
        self.rules_ = self.rules_by_order_[self.order]

    def _build_rules(
        self, fuzzified: np.ndarray, order: int | None = None
    ) -> dict[tuple[int, ...], dict[int, int]]:
        """Mine antecedent -> consequent transitions from the fuzzified training data.

        The rule base is a dict keyed by the antecedent tuple, so retrieval is O(1)
        instead of scanning all historical windows (the assignment's efficiency
        requirement). Consequent counts are kept so the same structure supports
        both plain averaging and frequency-weighted defuzzification.
        """
        rules: dict[tuple[int, ...], dict[int, int]] = {}
        k = self.order if order is None else order
        for t in range(k, len(fuzzified)):
            key = tuple(int(v) for v in fuzzified[t - k : t])
            bucket = rules.get(key)
            if bucket is None:
                rules[key] = {int(fuzzified[t]): 1}
            else:
                consequent = int(fuzzified[t])
                bucket[consequent] = bucket.get(consequent, 0) + 1
        return rules

    # -- fuzzification ---------------------------------------------------

    def fuzzify(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        """Map crisp values to the index of their maximum-membership fuzzy set.

        Values outside the training universe are clamped to the nearest edge
        (assignment edge case 4.2), so every reading always has a set.
        """
        if self.centers_ is None or self.universe_ is None:
            raise RuntimeError("model is not fitted; call fit() first")
        x = np.asarray(values, dtype=float).ravel()
        lo, hi = self.universe_
        x = np.clip(x, lo, hi)
        memberships = np.column_stack([p.membership(x) for p in self.partitions_])
        return np.argmax(memberships, axis=1)

    # -- forecasting -----------------------------------------------------

    def _predict_window(self, window: np.ndarray) -> tuple[float, int]:
        """Forecast from a fuzzified window; returns ``(crisp_value, level_used)``.

        ``level_used == order`` when the full antecedent matched. Otherwise the
        oldest state is dropped and the shorter antecedent is retried, down to a
        single state. Level 0 means nothing matched and the last partition's
        centre is used as a last resort.
        """
        if self.centers_ is None:
            raise RuntimeError("model is not fitted; call fit() first")
        window = [int(v) for v in window]

        levels = range(len(window), 0, -1) if self.fallback else (len(window),)
        for level in levels:
            key = tuple(window[-level:])
            consequents = self.rules_by_order_.get(level, {}).get(key)
            if consequents:
                centers = np.array([self.centers_[c] for c in consequents], dtype=float)
                if self.defuzz == "frequency":
                    weights = np.array(list(consequents.values()), dtype=float)
                    return float(np.dot(centers, weights) / weights.sum()), level
                return float(centers.mean()), level

        # Last resort: the centre of the most recent fuzzy state.
        return float(self.centers_[window[-1]]), 0

    def predict(self, window: Sequence[float]) -> float:
        """One-step forecast from the last ``order`` crisp readings."""
        if len(window) < self.order:
            raise ValueError(f"need at least order={self.order} values, got {len(window)}")
        values = np.asarray(window, dtype=float)[-self.order :]
        return self._predict_window(self.fuzzify(values))[0]

    def forecast(
        self,
        series: Sequence[float] | np.ndarray,
        history: Sequence[float] | np.ndarray | None = None,
    ) -> ForecastResult:
        """One-step-ahead forecasts over ``series`` using only past values.

        Without ``history`` the first ``order`` values of ``series`` warm the model
        up and predictions cover ``series[order:]`` (the ``ferrifuzz`` convention).
        With ``history`` (the last ``order`` training readings) predictions cover
        every value of ``series``, which is what test-set scoring needs.
        """
        if self.centers_ is None or self.universe_ is None:
            raise RuntimeError("model is not fitted; call fit() first")

        series = np.asarray(series, dtype=float).ravel()
        if history is None:
            if series.size <= self.order:
                raise ValueError("series must be longer than the model order")
            warmup = series[: self.order]
            rest = series[self.order :]
        else:
            warmup = np.asarray(history, dtype=float).ravel()[-self.order :]
            if warmup.size < self.order:
                raise ValueError(f"history must contain at least order={self.order} values")
            rest = series

        lo, hi = self.universe_
        n_clamped = int(np.sum((rest < lo) | (rest > hi)))

        combined = np.concatenate([warmup, rest])
        fuzzified = self.fuzzify(combined)

        predictions = np.empty(rest.size, dtype=float)
        levels = np.empty(rest.size, dtype=int)
        start = warmup.size
        for i in range(rest.size):
            t = start + i
            predictions[i], levels[i] = self._predict_window(fuzzified[t - self.order : t])

        return ForecastResult(
            predictions=predictions,
            targets=rest.copy(),
            backoff_levels=levels,
            n_clamped=n_clamped,
        )

    def evaluate(
        self,
        series: Sequence[float] | np.ndarray,
        history: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, float]:
        """Return R^2 / RMSE / MAE / MAPE of the one-step forecasts."""
        return self.forecast(series, history).metrics()

    # -- inspection ------------------------------------------------------

    def rule_label(self, key: Iterable[int], consequent: int) -> str:
        lhs = " AND ".join(f"P(t-{len(tuple(key)) - i}) is {self.partitions_[k].label}" for i, k in enumerate(key))
        return f"IF {lhs} THEN P(t) is {self.partitions_[consequent].label}"

    def rules_table(self, max_rows: int | None = None) -> list[dict[str, object]]:
        """Human-readable rule list (antecedent labels, consequent label, counts)."""
        rows: list[dict[str, object]] = []
        for key, consequents in self.rules_.items():
            for consequent, count in consequents.items():
                rows.append(
                    {
                        "antecedent": " AND ".join(self.partitions_[k].label for k in key),
                        "consequent": self.partitions_[consequent].label,
                        "count": count,
                        "rule": self.rule_label(key, consequent),
                    }
                )
        rows.sort(key=lambda r: (-int(r["count"]), str(r["rule"])))
        return rows[:max_rows] if max_rows is not None else rows

    def summary(self) -> str:
        """Multi-line description used in notebooks and the report."""
        if self.centers_ is None:
            return "FTSModel(not fitted)"
        lo, hi = self.universe_
        return "\n".join(
            [
                f"FTSModel(order={self.order}, n_partitions={self.n_partitions}, "
                f"mf={self.mf_type}, partitioner={self.partitioner}, defuzz={self.defuzz})",
                f"  Universe   : [{lo:.2f}, {hi:.2f}] MW",
                f"  Partitions : {self.n_partitions}",
                f"  Rules      : {len(self.rules_)} antecedents, "
                f"{sum(len(v) for v in self.rules_.values())} IF-THEN rules",
                f"  Fallback   : {'backoff k -> 1' if self.fallback else 'last partition centre only'}",
            ]
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        status = "fitted" if self.centers_ is not None else "not fitted"
        return (
            f"FTSModel(n_partitions={self.n_partitions}, order={self.order}, "
            f"mf_type={self.mf_type!r}, {status})"
        )
