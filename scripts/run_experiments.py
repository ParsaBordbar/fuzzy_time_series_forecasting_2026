"""Run the full parameter grid and save all tables to ``results/``.

Usage:
    .venv/bin/python scripts/run_experiments.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fts_project.experiments import (  # noqa: E402
    best_rows,
    run_baselines,
    run_design_ablation,
    run_fallback_ablation,
    run_fallback_comparison,
    run_grid,
    save_best_predictions,
    save_grid,
    save_summary,
)


def main() -> None:
    print("Running order x partition grid for scratch and ferrifuzz engines...")
    grid = run_grid()
    save_grid(grid, "grid_all")
    for resolution in ("hourly", "daily"):
        save_grid(grid[grid["resolution"] == resolution], f"grid_{resolution}")

    baselines = run_baselines()
    save_grid(baselines, "baselines")

    fallback_cmp = run_fallback_comparison()
    save_grid(fallback_cmp, "fallback_comparison")

    best = best_rows(grid)
    ablation = run_fallback_ablation(best)
    save_grid(ablation, "fallback_ablation")
    design = run_design_ablation(best)
    save_grid(design, "design_ablation")
    saved = save_best_predictions(grid)
    summary_path = save_summary(grid, baselines, ablation, design)

    print("\nBest configuration per resolution and engine (by RMSE):")
    print(
        best[["resolution", "engine", "order", "n_partitions", "r2", "rmse", "mae", "mape"]]
        .round(4)
        .to_string(index=False)
    )
    print("\nBaselines:")
    print(baselines.round(4).to_string(index=False))
    print("\nFallback ablation (best scratch config):")
    print(ablation.round(4).to_string(index=False))
    print("\nDesign-choice ablation (best scratch config):")
    print(design.round(4).to_string(index=False))
    print(f"\nSaved predictions: {list(saved)}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
