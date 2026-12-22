"""Experiment driver: the parameter grid from the assignment, for both engines.

Runs every combination of order ``k`` and partition count ``n`` on the hourly and
daily series with

* ``scratch``    — :class:`fts_project.scratch.FTSModel` (back-off fallback on),
* ``ferrifuzz``  — :class:`fts_project.ferrifuzz_engine.FerrifuzzEngine`
  (library-native behaviour: no intermediate back-off).

Results are stored as a tidy DataFrame and written to ``results/``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .data import load_series
from .ferrifuzz_engine import FerrifuzzBackoffFTS, FerrifuzzEngine
from .metrics import evaluate_all
from .scratch import FTSModel, ForecastResult

ORDERS: tuple[int, ...] = (1, 2, 3, 4, 5, 10, 15)
PARTITIONS: tuple[int, ...] = (5, 7, 10, 15, 20, 30)
RESOLUTIONS: tuple[str, ...] = ("hourly", "daily")
ENGINES: tuple[str, ...] = ("scratch", "ferrifuzz")

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"


@dataclass
class SeriesBundle:
    """Train/test arrays plus timestamps for one resolution."""

    resolution: str
    train: np.ndarray
    test: np.ndarray
    test_datetime: pd.Series


def load_bundle(resolution: str) -> SeriesBundle:
    train_df = load_series(resolution, "train")
    test_df = load_series(resolution, "test")
    return SeriesBundle(
        resolution=resolution,
        train=train_df["load_mw"].to_numpy(dtype=float),
        test=test_df["load_mw"].to_numpy(dtype=float),
        test_datetime=test_df["datetime"],
    )


def build_model(
    engine: str,
    order: int,
    n_partitions: int,
    mf_type: str = "triangle",
    margin: float = 0.0,
    fallback: bool = True,
    **extra: object,
) -> FTSModel | FerrifuzzEngine:
    """Instantiate an unfitted model for the requested engine.

    ``extra`` is forwarded to :class:`FTSModel` for scratch-only options such as
    ``partitioner`` and ``defuzz``.
    """
    if engine == "scratch":
        return FTSModel(
            n_partitions=n_partitions,
            order=order,
            mf_type=mf_type,
            margin=margin,
            fallback=fallback,
            **extra,  # type: ignore[arg-type]
        )
    if engine == "ferrifuzz":
        return FerrifuzzEngine(n_partitions=n_partitions, order=order, mf_type=mf_type, margin=margin)
    raise ValueError(f"unknown engine {engine!r}; choose from {ENGINES}")


def run_single(
    bundle: SeriesBundle,
    engine: str,
    order: int,
    n_partitions: int,
    mf_type: str = "triangle",
    margin: float = 0.0,
    fallback: bool = True,
    **extra: object,
) -> tuple[dict[str, object], ForecastResult]:
    """Fit one configuration, forecast the test set and return a result row."""
    model = build_model(engine, order, n_partitions, mf_type, margin, fallback, **extra)

    t0 = time.perf_counter()
    model.fit(bundle.train)
    fit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    result = model.forecast(bundle.test, history=bundle.train)
    forecast_seconds = time.perf_counter() - t0

    metrics = evaluate_all(result.targets.tolist(), result.predictions.tolist())
    lo, hi = model.universe_  # type: ignore[misc]
    n_forecasts = len(result.predictions)

    row: dict[str, object] = {
        "resolution": bundle.resolution,
        "engine": engine,
        "order": order,
        "n_partitions": n_partitions,
        "mf_type": mf_type,
        "margin": margin,
        **metrics,
        "n_train": len(bundle.train),
        "n_test": len(bundle.test),
        "n_rules": len(model.rules_),  # type: ignore[attr-defined]
        "universe_lo": float(lo),
        "universe_hi": float(hi),
        "backoff_rate": float(np.mean(result.backoff_levels < order)),
        "last_resort_rate": float(np.mean(result.backoff_levels == 0)),
        "clamped_rate": result.n_clamped / n_forecasts if n_forecasts else float("nan"),
        "fit_seconds": fit_seconds,
        "forecast_seconds": forecast_seconds,
    }
    return row, result


def run_grid(
    resolutions: Iterable[str] = RESOLUTIONS,
    engines: Iterable[str] = ENGINES,
    orders: Iterable[int] = ORDERS,
    partitions: Iterable[int] = PARTITIONS,
    mf_type: str = "triangle",
    margin: float = 0.0,
    progress: Callable[[str], None] | None = print,
) -> pd.DataFrame:
    """Evaluate the full order x partition grid on both resolutions."""
    rows: list[dict[str, object]] = []
    for resolution in resolutions:
        bundle = load_bundle(resolution)
        for engine in engines:
            for order in orders:
                for n_partitions in partitions:
                    row, _ = run_single(bundle, engine, order, n_partitions, mf_type, margin)
                    rows.append(row)
                    if progress is not None:
                        progress(
                            f"{resolution:>6} | {engine:>9} | k={order:>2} | n={n_partitions:>2} "
                            f"| R2={row['r2']:6.3f} RMSE={row['rmse']:7.1f} "
                            f"| backoff={row['backoff_rate']:5.1%}"
                        )
    df = pd.DataFrame(rows)
    return df.sort_values(["resolution", "engine", "order", "n_partitions"]).reset_index(drop=True)


def best_rows(df: pd.DataFrame, metric: str = "rmse") -> pd.DataFrame:
    """Best configuration per resolution and engine (lowest ``metric``)."""
    idx = df.groupby(["resolution", "engine"])[metric].idxmin()
    return df.loc[idx].sort_values(["resolution", "engine"]).reset_index(drop=True)


def run_baselines(resolutions: Iterable[str] = RESOLUTIONS) -> pd.DataFrame:
    """Persistence and seasonal-naive references for context.

    ``naive`` repeats the previous reading; ``seasonal_naive`` repeats the reading
    one cycle back (24 h for hourly data, 7 days for daily data).
    """
    rows: list[dict[str, object]] = []
    for resolution in resolutions:
        bundle = load_bundle(resolution)
        season = 24 if resolution == "hourly" else 7
        for name, lag in (("naive", 1), ("seasonal_naive", season)):
            history = bundle.train[-lag:]
            combined = np.concatenate([history, bundle.test])
            preds = combined[:-lag][-len(bundle.test) :]
            metrics = evaluate_all(bundle.test.tolist(), preds.tolist())
            rows.append(
                {
                    "resolution": resolution,
                    "engine": name,
                    "order": lag,
                    "n_partitions": 0,
                    **metrics,
                    "n_test": len(bundle.test),
                }
            )
    return pd.DataFrame(rows)


def save_best_predictions(
    df: pd.DataFrame,
    metric: str = "rmse",
    fallback: bool = True,
) -> dict[str, dict[str, object]]:
    """Re-run the best configuration per resolution/engine and save its forecasts."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    best = best_rows(df, metric)
    saved: dict[str, dict[str, object]] = {}

    for _, row in best.iterrows():
        resolution, engine = str(row["resolution"]), str(row["engine"])
        bundle = load_bundle(resolution)
        _, result = run_single(
            bundle,
            engine,
            int(row["order"]),
            int(row["n_partitions"]),
            mf_type=str(row["mf_type"]),
            margin=float(row["margin"]),
            fallback=fallback,
        )
        out = pd.DataFrame(
            {
                "datetime": bundle.test_datetime.to_numpy(),
                "actual": result.targets,
                "predicted": result.predictions,
                "backoff_level": result.backoff_levels,
            }
        )
        path = PREDICTIONS_DIR / f"{resolution}_{engine}_best.csv"
        out.to_csv(path, index=False)
        saved[f"{resolution}_{engine}"] = {
            "path": str(path),
            "order": int(row["order"]),
            "n_partitions": int(row["n_partitions"]),
            "metrics": evaluate_all(result.targets.tolist(), result.predictions.tolist()),
            "backoff_counts": result.backoff_counts,
        }
    return saved


def run_fallback_ablation(
    best: pd.DataFrame,
    resolutions: Iterable[str] = RESOLUTIONS,
) -> pd.DataFrame:
    """Compare the best scratch configuration with and without back-off."""
    rows: list[dict[str, object]] = []
    for resolution in resolutions:
        subset = best[(best["resolution"] == resolution) & (best["engine"] == "scratch")]
        if subset.empty:
            continue
        row = subset.iloc[0]
        bundle = load_bundle(resolution)
        for fallback in (True, False):
            result_row, result = run_single(
                bundle,
                "scratch",
                int(row["order"]),
                int(row["n_partitions"]),
                mf_type=str(row["mf_type"]),
                margin=float(row["margin"]),
                fallback=fallback,
            )
            rows.append(
                {
                    "resolution": resolution,
                    "order": int(row["order"]),
                    "n_partitions": int(row["n_partitions"]),
                    "fallback": fallback,
                    **{k: result_row[k] for k in ("r2", "rmse", "mae", "mape", "backoff_rate", "last_resort_rate")},
                    "backoff_counts": json.dumps(result.backoff_counts),
                }
            )
    return pd.DataFrame(rows)


def run_fallback_comparison(
    resolutions: Iterable[str] = RESOLUTIONS,
    orders: Iterable[int] = ORDERS,
    partitions: Iterable[int] = PARTITIONS,
    mf_type: str = "triangle",
    margin: float = 0.0,
) -> pd.DataFrame:
    """Ablation over the whole grid: scratch engine with vs. without back-off.

    ``rmse_gain = rmse_without - rmse_with``; positive values mean back-off helped.
    """
    rows: list[dict[str, object]] = []
    for resolution in resolutions:
        bundle = load_bundle(resolution)
        for order in orders:
            for n_partitions in partitions:
                on, _ = run_single(bundle, "scratch", order, n_partitions, mf_type, margin, fallback=True)
                off, _ = run_single(bundle, "scratch", order, n_partitions, mf_type, margin, fallback=False)
                rows.append(
                    {
                        "resolution": resolution,
                        "order": order,
                        "n_partitions": n_partitions,
                        "r2_backoff_on": on["r2"],
                        "rmse_backoff_on": on["rmse"],
                        "r2_backoff_off": off["r2"],
                        "rmse_backoff_off": off["rmse"],
                        "rmse_gain": off["rmse"] - on["rmse"],
                        "backoff_rate": on["backoff_rate"],
                        "last_resort_rate_off": off["last_resort_rate"],
                    }
                )
    return pd.DataFrame(rows)


def run_design_ablation(best: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity of the best scratch config to the modelling choices.

    Varies membership-function shape, partitioning strategy, defuzzification rule
    and universe margin one at a time around the best configuration.
    """
    rows: list[dict[str, object]] = []
    for resolution in RESOLUTIONS:
        subset = best[(best["resolution"] == resolution) & (best["engine"] == "scratch")]
        if subset.empty:
            continue
        row = subset.iloc[0]
        order, n_partitions = int(row["order"]), int(row["n_partitions"])
        bundle = load_bundle(resolution)

        variants: list[tuple[str, dict[str, object]]] = [
            ("baseline (triangle, equal_width, mean, margin=0)", {}),
            ("mf = trapezoid", {"mf_type": "trapezoid"}),
            ("mf = gaussian", {"mf_type": "gaussian"}),
            ("mf = bell", {"mf_type": "bell"}),
            ("partitioner = equal_frequency", {"partitioner": "equal_frequency"}),
            ("defuzz = frequency-weighted", {"defuzz": "frequency"}),
            ("margin = 0.1", {"margin": 0.1}),
        ]
        baseline_pred: np.ndarray | None = None
        for label, kwargs in variants:
            params: dict[str, object] = {"mf_type": "triangle", "margin": 0.0}
            params.update(kwargs)
            result_row, result = run_single(
                bundle, "scratch", order, n_partitions, fallback=True, **params
            )
            if baseline_pred is None:
                baseline_pred = result.predictions
            rows.append(
                {
                    "resolution": resolution,
                    "order": order,
                    "n_partitions": n_partitions,
                    "variant": label,
                    "r2": result_row["r2"],
                    "rmse": result_row["rmse"],
                    "mae": result_row["mae"],
                    "mape": result_row["mape"],
                    "max_abs_change_vs_baseline": float(
                        np.max(np.abs(result.predictions - baseline_pred))
                    ),
                }
            )
    return pd.DataFrame(rows)


def save_grid(df: pd.DataFrame, name: str = "grid_all") -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_summary(
    df: pd.DataFrame,
    baselines: pd.DataFrame,
    ablation: pd.DataFrame,
    design: pd.DataFrame | None = None,
) -> Path:
    """Write the machine-readable summary used by the report builder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best = best_rows(df)
    payload = {
        "best": best.to_dict(orient="records"),
        "baselines": baselines.to_dict(orient="records"),
        "fallback_ablation": ablation.to_dict(orient="records"),
        "design_ablation": [] if design is None else design.to_dict(orient="records"),
        "grid_size": len(df),
    }
    path = RESULTS_DIR / "best_configs.json"
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path
