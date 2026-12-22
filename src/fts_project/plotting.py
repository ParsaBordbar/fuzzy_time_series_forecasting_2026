"""Figures for the report (matplotlib, headless).

Every function saves a PNG under ``results/figures/`` and returns its path.
Run directly to regenerate all figures from the saved CSV tables:

    .venv/bin/python -m fts_project.plotting
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiments import (
    FIGURES_DIR,
    ORDERS,
    PARTITIONS,
    PREDICTIONS_DIR,
    RESOLUTIONS,
    SeriesBundle,
    best_rows,
    load_bundle,
)
from .scratch import FTSModel

RESULTS_DIR = FIGURES_DIR.parent

# Consistent, readable defaults for every figure.
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.autolayout": True,
    }
)

RES_COLORS = {"hourly": "#1f77b4", "daily": "#d62728"}
ENGINE_COLORS = {"scratch": "#1f77b4", "ferrifuzz": "#ff7f0e"}


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Data overview
# ---------------------------------------------------------------------------


def plot_data_overview() -> Path:
    """Train/test timelines for both resolutions."""
    from .data import load_series

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2))
    for ax, resolution in zip(axes, RESOLUTIONS):
        train_df = load_series(resolution, "train")
        test_df = load_series(resolution, "test")
        lw_train, lw_test = (0.5, 0.7) if resolution == "hourly" else (1.0, 1.3)
        ax.plot(train_df["datetime"], train_df["load_mw"], color="#4c72b0", lw=lw_train, label=f"train (n={len(train_df):,})")
        ax.plot(test_df["datetime"], test_df["load_mw"], color="#c44e52", lw=lw_test, label=f"test (n={len(test_df):,})")
        ax.axvline(test_df["datetime"].iloc[0], color="black", ls="--", lw=0.9, alpha=0.7)
        ax.set_title(f"{resolution.capitalize()} Austrian electricity load (MW)")
        ax.set_ylabel("Load (MW)")
        ax.legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Datetime (UTC)")
    return _save(fig, "data_overview.png")


# ---------------------------------------------------------------------------
# Membership functions (Appendix C)
# ---------------------------------------------------------------------------


def plot_membership_functions(
    model: FTSModel,
    resolution: str,
    save_name: str,
    train_values: np.ndarray | None = None,
) -> Path:
    """Plot every partition's MF over the universe, with the training histogram."""
    assert model.universe_ is not None
    lo, hi = model.universe_
    span = hi - lo
    x = np.linspace(lo - 0.04 * span, hi + 0.04 * span, 1200)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    if train_values is not None:
        ax_hist = ax.twinx()
        ax_hist.hist(train_values, bins=70, color="0.82", alpha=0.75, zorder=0, density=True)
        ax_hist.set_ylabel("Training density (histogram)")
        ax_hist.set_yticks([])
        ax_hist.grid(False)
        ax_hist.spines["top"].set_visible(False)
        ax.set_zorder(ax_hist.get_zorder() + 1)
        ax.patch.set_visible(False)

    cmap = plt.get_cmap("turbo" if model.n_partitions > 10 else "tab10")
    for i, part in enumerate(model.partitions_):
        mu = np.asarray(part.mf.membership(x), dtype=float)
        color = cmap(i / max(model.n_partitions - 1, 1)) if model.n_partitions > 10 else cmap(i % 10)
        ax.plot(x, mu, lw=1.5, color=color)
        if model.n_partitions <= 15 or i % 2 == 0 or i == model.n_partitions - 1:
            ax.annotate(
                part.label,
                xy=(part.center, 1.0),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=color,
            )

    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-0.02, 1.14)
    ax.set_xlabel("Load (MW)")
    ax.set_ylabel(r"Membership degree $\mu(x)$")
    ax.set_title(
        f"{resolution.capitalize()} membership functions — best scratch model "
        f"(k={model.order}, n={model.n_partitions}, {model.mf_type}, equal width)"
    )
    return _save(fig, save_name)


# ---------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------


def _load_predictions(resolution: str, engine: str) -> pd.DataFrame:
    path = PREDICTIONS_DIR / f"{resolution}_{engine}_best.csv"
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def plot_actual_vs_predicted(resolution: str, zoom_days: int | None = None) -> Path:
    """Actual vs predicted test series for both engines' best configurations."""
    scratch = _load_predictions(resolution, "scratch")
    ferrifuzz = _load_predictions(resolution, "ferrifuzz")
    frame = scratch.copy()
    frame["ferrifuzz"] = ferrifuzz["predicted"].to_numpy()

    if zoom_days is not None:
        frame = frame.iloc[: zoom_days * (24 if resolution == "hourly" else 1)].copy()
        save_name = f"{resolution}_zoom_{zoom_days}days.png"
        title_suffix = f" — first {zoom_days} days of the test set"
        lw = 1.6
    else:
        save_name = f"{resolution}_test_forecast.png"
        title_suffix = " — full test set"
        lw = 0.7 if resolution == "hourly" else 1.3

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.plot(frame["datetime"], frame["actual"], color="black", lw=lw * 0.9, label="actual", zorder=3)
    ax.plot(frame["datetime"], frame["predicted"], color=ENGINE_COLORS["scratch"], lw=lw, label="scratch best", zorder=4)
    ax.plot(frame["datetime"], frame["ferrifuzz"], color=ENGINE_COLORS["ferrifuzz"], lw=lw * 0.9, ls="--", label="ferrifuzz best", zorder=5)
    ax.set_title(f"{resolution.capitalize()} load: actual vs one-step forecasts{title_suffix}")
    ax.set_ylabel("Load (MW)")
    ax.set_xlabel("Datetime (UTC)")
    ax.legend(loc="upper right", ncol=3)
    return _save(fig, save_name)


def plot_hourly_error_by_hour() -> Path:
    """Mean absolute forecast error by hour of day for the best hourly models."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    hours = np.arange(24)
    for engine in ("scratch", "ferrifuzz"):
        df = _load_predictions("hourly", engine)
        df["hour"] = df["datetime"].dt.hour
        mae_by_hour = df.groupby("hour").apply(lambda g: np.mean(np.abs(g["actual"] - g["predicted"])), include_groups=False)
        ax.plot(hours, mae_by_hour.to_numpy(), marker="o", ms=4, lw=1.8, color=ENGINE_COLORS[engine], label=f"{engine} best")
    ax.set_xticks(hours)
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_ylabel("MAE (MW)")
    ax.set_title("Hourly test error by hour of day")
    ax.legend()
    return _save(fig, "hourly_error_by_hour.png")


# ---------------------------------------------------------------------------
# Parameter sensitivity
# ---------------------------------------------------------------------------


def _heatmap_panel(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    title: str,
    cmap: str,
    fmt: str,
    best_cell: tuple[int, int] | None = None,
) -> None:
    values = pivot.to_numpy(dtype=float)
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    span = max(hi - lo, 1e-12)
    im = ax.imshow(values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), labels=[str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), labels=[str(i) for i in pivot.index])
    ax.set_xlabel("Number of partitions n")
    ax.set_ylabel("Order k")
    ax.set_title(title)
    ax.grid(False)
    diverging = cmap.endswith("RdBu") or cmap.endswith("coolwarm")
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            norm_val = (values[r, c] - lo) / span
            if diverging:
                text_color = "white" if abs(norm_val - 0.5) > 0.34 else "black"
            else:
                text_color = "white" if norm_val < 0.55 else "black"
            ax.text(c, r, format(values[r, c], fmt), ha="center", va="center", fontsize=7.1, color=text_color)
            if best_cell == (r, c):
                ax.add_patch(
                    plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#ff2d2d", lw=2.0)
                )
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


def plot_parameter_heatmaps(metric: str) -> list[Path]:
    """Two-panel heatmaps (scratch vs ferrifuzz) per resolution for ``metric``."""
    grid = pd.read_csv(RESULTS_DIR / "grid_all.csv")
    paths: list[Path] = []
    for resolution in RESOLUTIONS:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for ax, engine in zip(axes, ("scratch", "ferrifuzz")):
            sub = grid[(grid["resolution"] == resolution) & (grid["engine"] == engine)]
            pivot = sub.pivot(index="order", columns="n_partitions", values=metric).reindex(
                index=list(ORDERS), columns=list(PARTITIONS)
            )
            best = best_rows(sub, "rmse")
            best_cell = None
            if not best.empty:
                best_cell = (
                    list(pivot.index).index(int(best.iloc[0]["order"])),
                    list(pivot.columns).index(int(best.iloc[0]["n_partitions"])),
                )
            cmap = "viridis_r" if metric in ("rmse", "mae", "mape") else "viridis"
            fmt = ".3f" if metric == "r2" else (".1f" if metric == "rmse" else ".2f")
            label = {"r2": "R²", "rmse": "RMSE", "mae": "MAE", "mape": "MAPE"}.get(metric, metric.upper())
            _heatmap_panel(
                ax,
                pivot,
                f"{resolution.capitalize()} — {engine} ({label})",
                cmap,
                fmt,
                best_cell,
            )
        fig.suptitle(
            f"Parameter grid: {label} by order k and partition count n (red box = best RMSE)",
            fontsize=11.5,
            fontweight="bold",
        )
        paths.append(_save(fig, f"heatmap_{metric}_{resolution}.png"))
    return paths


def plot_order_sensitivity() -> Path:
    """R² vs order k for each partition count: 2x2 panels (resolution x engine)."""
    grid = pd.read_csv(RESULTS_DIR / "grid_all.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0), sharex=True, sharey=True)
    positions = {k: i for i, k in enumerate(ORDERS)}
    cmap = plt.get_cmap("viridis")
    for r, resolution in enumerate(RESOLUTIONS):
        for c, engine in enumerate(("scratch", "ferrifuzz")):
            ax = axes[r, c]
            sub = grid[(grid["resolution"] == resolution) & (grid["engine"] == engine)]
            for j, n_partitions in enumerate(PARTITIONS):
                line = sub[sub["n_partitions"] == n_partitions].sort_values("order")
                ax.plot(
                    [positions[k] for k in line["order"]],
                    line["r2"],
                    marker="o",
                    ms=4,
                    lw=1.5,
                    color=cmap(j / (len(PARTITIONS) - 1)),
                    label=f"n={n_partitions}",
                )
            ax.set_title(f"{resolution.capitalize()} — {engine}")
            ax.set_xticks(list(positions.values()), labels=[str(k) for k in ORDERS])
            if r == 1:
                ax.set_xlabel("Order k")
            if c == 0:
                ax.set_ylabel(r"Test $R^2$")
    axes[0, 1].legend(loc="lower right", ncol=2, fontsize=8)
    fig.suptitle("Sensitivity of test R² to order k, for each partition count n", fontsize=12, fontweight="bold")
    return _save(fig, "order_sensitivity.png")


def plot_backoff_gain() -> Path:
    """Heatmaps of RMSE improvement (without − with back-off) on the scratch grid."""
    fc = pd.read_csv(RESULTS_DIR / "fallback_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, resolution in zip(axes, RESOLUTIONS):
        sub = fc[fc["resolution"] == resolution]
        pivot = sub.pivot(index="order", columns="n_partitions", values="rmse_gain").reindex(
            index=list(ORDERS), columns=list(PARTITIONS)
        )
        _heatmap_panel(
            ax,
            pivot,
            f"{resolution.capitalize()} — RMSE gain from back-off (MW)",
            "RdBu",
            ".1f",
        )
    fig.suptitle(
        "Back-off fallback: RMSE without back-off minus RMSE with back-off (positive = back-off helps)",
        fontsize=11.5,
        fontweight="bold",
    )
    return _save(fig, "backoff_gain.png")


def make_all_figures() -> list[Path]:
    """Regenerate every report figure from the saved grid and best predictions."""
    paths: list[Path] = [plot_data_overview()]
    grid = pd.read_csv(RESULTS_DIR / "grid_all.csv")
    best = best_rows(grid)

    for resolution in RESOLUTIONS:
        bundle: SeriesBundle = load_bundle(resolution)
        row = best[(best["resolution"] == resolution) & (best["engine"] == "scratch")].iloc[0]
        model = FTSModel(
            n_partitions=int(row["n_partitions"]),
            order=int(row["order"]),
            mf_type="triangle",
            margin=float(row["margin"]),
        ).fit(bundle.train)
        paths.append(plot_membership_functions(model, resolution, f"mf_{resolution}.png", bundle.train))
        paths.append(plot_actual_vs_predicted(resolution))
    paths.append(plot_actual_vs_predicted("hourly", zoom_days=14))
    paths.append(plot_hourly_error_by_hour())
    paths.extend(plot_parameter_heatmaps("r2"))
    paths.extend(plot_parameter_heatmaps("rmse"))
    paths.append(plot_order_sensitivity())
    paths.append(plot_backoff_gain())
    return paths


if __name__ == "__main__":
    for p in make_all_figures():
        print("wrote", p)
