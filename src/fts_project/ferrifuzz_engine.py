"""Ferrifuzz-powered fuzzy time series — the same forecasting task using the library.

This module intentionally contains two levels, so students can see both what the
library gives them for free and where the assignment's extra safeguards need a
little glue code:

``FerrifuzzEngine``
    The canonical way to use ferrifuzz: construct
    ``ferrifuzz.fts.FuzzyTimeSeries(n_partitions=..., order=...)``, call
    ``fit(train)``, then ``forecast(history + test)``. One line of model
    construction, one line of fitting, one line of prediction. Its behaviour is
    fixed: equal-width triangular/Gaussian partitions, mean-of-consequent-centres
    defuzzification, and an unmatched window falls back to the centre of its last
    partition (no intermediate back-off).

``FerrifuzzBackoffFTS``
    Reuses ferrifuzz's partitions and membership functions (``Partition.mf`` and
    ``Partition.membership``) but adds the assignment's back-off fallback. Because
    the fuzzy sets themselves come from ferrifuzz, comparing it with
    :class:`fts_project.scratch.FTSModel` validates the from-scratch implementation
    against the library (they agree exactly when ``fallback=False``).

Both use the same ``margin=0.0`` universe as the from-scratch model
(``[min(train), max(train)]``) so results are directly comparable.

Throughout this project the library is imported with the alias ``ff``::

    import ferrifuzz as ff

    model = ff.fts.FuzzyTimeSeries(n_partitions=10, order=3, margin=0.0).fit(train)
    y_pred = model.forecast(train[-3:] + test)
    scores = ff.metrics.score(test, y_pred)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import ferrifuzz as ff

from .scratch import FTSModel, ForecastResult

DEFAULT_MARGIN = 0.0


class FerrifuzzEngine:
    """Wrapper around ``ferrifuzz.fts.FuzzyTimeSeries`` for the assignment grid.

    Parameters mirror the library constructor. ``order=1`` is FOFTS, ``order>=2``
    is HOFTS. ``mf_type`` is ``"triangle"`` or ``"gaussian"`` (the two shapes
    ferrifuzz's FTS supports; as the docs note, both peak at the same centres so
    they produce identical forecasts).
    """

    def __init__(
        self,
        n_partitions: int = 7,
        order: int = 1,
        mf_type: str = "triangle",
        margin: float = DEFAULT_MARGIN,
        universe: tuple[float, float] | None = None,
    ) -> None:
        if n_partitions < 2:
            raise ValueError("n_partitions must be >= 2")
        if order < 1:
            raise ValueError("order must be >= 1")
        if mf_type not in ("triangle", "gaussian"):
            raise ValueError(f"unknown mf_type {mf_type!r}; choose 'triangle' or 'gaussian'")
        if margin < 0:
            raise ValueError("margin must be >= 0")
        self.n_partitions = n_partitions
        self.order = order
        self.mf_type = mf_type
        self.margin = margin
        self.universe = universe
        self.model: ff.fts.FuzzyTimeSeries | None = None

    # -- training / forecasting -----------------------------------------

    def fit(self, train: Sequence[float]) -> "FerrifuzzEngine":
        """Build the library model and learn its FLRGs from the training series."""
        self.model = ff.fts.FuzzyTimeSeries(
            n_partitions=self.n_partitions,
            order=self.order,
            mf_type=self.mf_type,
            margin=self.margin,
            universe=self.universe,
        ).fit([float(v) for v in train])
        # Convenience views so diagnostics and the experiment driver can treat
        # both engines uniformly.
        centers = [p.center for p in self.model.get_partitions()]
        self.universe_ = (float(centers[0]), float(centers[-1]))
        self.rules_ = {flrg.antecedent: flrg.consequents for flrg in self.model.get_flrgs()}
        return self

    def forecast(
        self,
        test: Sequence[float],
        train: Sequence[float] | None = None,
        history: Sequence[float] | None = None,
    ) -> ForecastResult:
        """Forecast every test point one step ahead.

        ``FuzzyTimeSeries.forecast(series)`` predicts ``series[order:]`` from the
        preceding ``order`` readings, so we prepend the last ``order`` training
        values. That gives exactly ``len(test)`` forecasts aligned with the test
        set, without any look-ahead. ``train`` (full training series) or
        ``history`` (just its last ``order`` values) may be passed; ``history`` is
        accepted so the signature matches the from-scratch model.
        """
        if self.model is None:
            raise RuntimeError("engine is not fitted; call fit(train) first")
        if train is None and history is None:
            raise ValueError("pass either train or history")
        if history is not None:
            history_list = list(map(float, history))[-self.order :]
        else:
            history_list = list(map(float, train))[-self.order :]  # type: ignore[arg-type]
        train = list(map(float, train)) if train is not None else history_list
        test = list(map(float, test))
        predictions = np.asarray(self.model.forecast(history_list + test), dtype=float)
        levels, n_clamped = self._diagnostics(train, test)
        return ForecastResult(
            predictions=predictions,
            targets=np.asarray(test, dtype=float),
            backoff_levels=levels,
            n_clamped=n_clamped,
        )

    # -- diagnostics (computed from the fitted model's public API) ------

    def _diagnostics(self, train: list[float], test: list[float]) -> tuple[np.ndarray, int]:
        """Per-forecast antecedent level used and count of out-of-universe readings.

        ``FuzzyTimeSeries`` does not report *why* it used the fallback, so we
        recompute it from the public ``get_partitions()`` / ``get_flrgs()`` API:
        a window is matched when its fuzzy antecedent is an FLRG key (level
        ``order``), otherwise the library fell back to the last partition centre
        (level 0 — no intermediate back-off).
        """
        assert self.model is not None
        partitions = self.model.get_partitions()
        centers = np.array([p.center for p in partitions], dtype=float)
        lo, hi = centers[0], centers[-1]

        test_arr = np.asarray(test, dtype=float)
        n_clamped = int(np.sum((test_arr < lo) | (test_arr > hi)))

        history = train[-self.order :]
        window_values = np.asarray(history + test, dtype=float)
        clipped = np.clip(window_values, lo, hi)
        memberships = np.column_stack([p.mf.membership(clipped) for p in partitions])
        fuzz = np.argmax(memberships, axis=1)

        antigens = {flrg.antecedent for flrg in self.model.get_flrgs()}
        levels = np.zeros(len(test_arr), dtype=int)
        for i in range(len(test_arr)):
            t = len(history) + i
            key = tuple(int(v) for v in fuzz[t - self.order : t])
            levels[i] = self.order if key in antigens else 0
        return levels, n_clamped

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"FerrifuzzEngine(n_partitions={self.n_partitions}, order={self.order}, "
            f"mf_type={self.mf_type!r}, fitted={self.model is not None})"
        )


class FerrifuzzBackoffFTS(FTSModel):
    """From-scratch HOFTS back-off built on ferrifuzz's fuzzy sets.

    Partitions and membership functions come straight from
    ``ff.fts.FuzzyTimeSeries.get_partitions()``; rule mining, the O(1) lookup
    table and the back-off fallback are inherited from :class:`FTSModel`.
    With ``fallback=False`` its forecasts are identical to ``FerrifuzzEngine``
    (tested in ``tests/test_ferrifuzz_engine.py``), which cross-checks our
    fuzzification and defuzzification against the library.
    """

    def __init__(
        self,
        n_partitions: int = 7,
        order: int = 1,
        mf_type: str = "triangle",
        margin: float = DEFAULT_MARGIN,
        defuzz: str = "mean",
        fallback: bool = True,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            order=order,
            mf_type=mf_type,
            partitioner="equal_width",
            margin=margin,
            defuzz=defuzz,
            fallback=fallback,
        )
        self._library: ff.fts.FuzzyTimeSeries | None = None

    def fit(self, series: Sequence[float] | np.ndarray) -> "FerrifuzzBackoffFTS":
        values = np.asarray(series, dtype=float).ravel()
        if values.size <= self.order:
            raise ValueError(f"training series length ({values.size}) must be > order ({self.order})")
        if not np.all(np.isfinite(values)):
            raise ValueError("training series contains NaN or infinite values")

        # ferrifuzz builds the universe, partitions and MFs for us.
        self._library = ff.fts.FuzzyTimeSeries(
            n_partitions=self.n_partitions,
            order=self.order,
            mf_type=self.mf_type,
            margin=self.margin,
        ).fit([float(v) for v in values])
        self.partitions_ = self._library.get_partitions()
        self.centers_ = np.array([p.center for p in self.partitions_], dtype=float)
        self.universe_ = (float(self.centers_[0]), float(self.centers_[-1]))
        self._fit_rule_bases(self.fuzzify(values))
        return self

    def fuzzify(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        """Fuzzify with ferrifuzz's membership functions (max membership wins)."""
        if self.centers_ is None or self.universe_ is None:
            raise RuntimeError("model is not fitted; call fit() first")
        x = np.clip(np.asarray(values, dtype=float).ravel(), *self.universe_)
        memberships = np.column_stack([p.mf.membership(x) for p in self.partitions_])
        idx = np.argmax(memberships, axis=1)
        # Mirror the library: if every degree is zero, take the nearest centre.
        empty = memberships.max(axis=1) <= 0.0
        if np.any(empty):
            distances = np.abs(x[empty, None] - self.centers_[None, :])
            idx[empty] = np.argmin(distances, axis=1)
        return idx


def ferrifuzz_demo(train: Sequence[float], test: Sequence[float], n_partitions: int = 10, order: int = 1) -> dict[str, object]:
    """Short library-native example used in the report/notebooks."""
    model = ff.fts.FuzzyTimeSeries(n_partitions=n_partitions, order=order, margin=DEFAULT_MARGIN).fit(
        [float(v) for v in train]
    )
    engine = FerrifuzzEngine(n_partitions=n_partitions, order=order).fit(train)
    result = engine.forecast(test, train)
    return {
        "model": model,
        "summary": model.summary(),
        "flrgs": model.get_flrgs(),
        "metrics": result.metrics(),
        "predictions": result.predictions,
    }
