# Fuzzy Time Series Forecasting on Austrian National Electricity Load

Shiraz University — Fall 2026, Project 1.

First-order (FOFTS) and high-order (HOFTS) Chen-style fuzzy time series
forecasting on the pre-split Austrian national electricity load dataset, built
around the [`ferrifuzz`](https://ferrifuzz.ir/docs/python-api/fts/) library.

The project contains:

- `FerrifuzzEngine` — a thin wrapper around `ferrifuzz.fts.FuzzyTimeSeries`
  that adds aligned test-set forecasting and per-forecast match/fallback
  diagnostics.
- `FerrifuzzBackoffFTS` — a ferrifuzz-backed model that reuses the library's
  fuzzy sets and adds hierarchical suffix back-off (`k → k−1 → … → 1`).
- A reference `FTSModel` implementation (`src/fts_project/scratch.py`) used to
  validate the ferrifuzz forecasts and to run the fallback/design ablations.

Both hourly (26,304 train / 4,344 test) and daily (1,096 / 181) series are
evaluated over the full grid `k ∈ {1, 2, 3, 4, 5, 10, 15}` ×
`n ∈ {5, 7, 10, 15, 20, 30}` (168 model fits), with R², RMSE, MAE and MAPE.

## Results at a glance

Best configurations per resolution and engine (by test RMSE):

| Resolution | Engine | Best model | n | R² | RMSE (MW) | MAE (MW) | MAPE (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| hourly | scratch | HOFTS (k=5) | 30 | 0.9813 | 191.1 | 143.1 | 2.00 |
| hourly | ferrifuzz | HOFTS (k=4) | 30 | 0.9777 | 208.5 | 157.1 | 2.19 |
| daily | scratch | HOFTS (k=10) | 5 | 0.7442 | 495.6 | 369.4 | 5.13 |
| daily | ferrifuzz | HOFTS (k=3) | 15 | 0.7263 | 512.6 | 377.2 | 5.39 |

Reference baselines and first-order models:

| Resolution | Reference | R² | RMSE (MW) | MAE (MW) | MAPE (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| hourly | persistence (naive) | 0.9317 | 365.1 | 265.5 | 3.68 |
| hourly | seasonal naive (lag 24) | 0.6008 | 882.9 | 585.7 | 8.10 |
| hourly | best FOFTS (scratch, n=30) | 0.8915 | 460.4 | 389.8 | 5.65 |
| daily | persistence (naive) | 0.3690 | 778.3 | 550.8 | 7.83 |
| daily | seasonal naive (lag 7) | 0.7177 | 520.6 | 337.4 | 4.69 |
| daily | best FOFTS (scratch, n=30) | 0.4777 | 708.1 | 576.0 | 8.22 |

Key findings (details and figures in `report/report.md`):

- **HOFTS clearly beats FOFTS** when long antecedents still match often enough
  in training.
- **Hourly load is highly predictable** from fuzzy states (R² ≈ 0.98); daily
  load is much harder (R² ≈ 0.74) and only slightly beats seasonal naive.
- **Membership-function shape is cosmetic** under max-membership fuzzification:
  triangle, trapezoid, Gaussian and bell sets with the same centres give
  identical forecasts. Equal-width partitions beat equal-frequency.
- **Hierarchical suffix back-off** strongly improves sparse high-order
  configurations (up to 172.7 MW RMSE gain hourly, 270.8 MW daily).
- **Scratch == ferrifuzz** to numerical precision (max difference `1.8e-12` MW)
  when both use the same universe and fallback disabled.

## Repository structure

```text
.
├── data/                                  pre-split input CSVs
├── src/fts_project/
│   ├── __init__.py
│   ├── data.py                            CSV loaders and path helpers
│   ├── metrics.py                         R², RMSE, MAE, MAPE
│   ├── scratch.py                         reference FTSModel and MFs
│   ├── ferrifuzz_engine.py                FerrifuzzEngine, FerrifuzzBackoffFTS, demo
│   ├── experiments.py                     grid, baselines, ablations
│   ├── plotting.py                        report figures
│   └── report.py                          Markdown report builder
├── scripts/
│   └── run_experiments.py                 runs the pipeline and writes results/
├── notebooks/
│   ├── 01_fts_from_scratch.ipynb          reference implementation tutorial
│   └── 02_fts_with_ferrifuzz.ipynb        ferrifuzz tutorial and comparison
├── tests/                                 unittest suite (36 tests)
├── results/
│   ├── grid_*.csv                         full 168-row grid
│   ├── baselines.csv                      persistence / seasonal naive
│   ├── fallback_*.csv, design_ablation.csv
│   ├── best_configs.json                  best configs and ablations
│   ├── partitions_best_*.csv              partitions of best models
│   ├── rules_best_*.csv                   rule tables of best models
│   ├── predictions/                       best-model test forecasts
│   └── figures/                           report figures
├── report/
│   ├── report.md                          report source
│   ├── report.html                        self-contained HTML report
│   └── report.css                         stylesheet for HTML report
├── pyproject.toml                         package metadata and dependencies
└── README.md
```

## Run locally

Requires Python 3.10+ (tested with Python 3.12).

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the package and dependencies
pip install -e ".[notebooks]"
# without notebooks: pip install -e .

# Alternatively, with uv:
# uv venv .venv
# uv pip install --python .venv/bin/python -e ".[notebooks]"
```

Run the pipeline and tests from the project root:

```bash
# Full grid, baselines, ablations (~40 s)
python scripts/run_experiments.py

# Regenerate figures and report
python -m fts_project.plotting
python -m fts_project.report

# Run the test suite
python -m unittest discover -s tests -v

# Open the tutorial notebooks
jupyter lab notebooks/
```

To rebuild the self-contained HTML report from Markdown, install
[pandoc](https://pandoc.org/) and run:

```bash
cd report
pandoc report.md -o report.html --standalone --embed-resources --css report.css \
  --metadata pagetitle="Project 1: Fuzzy Time Series Forecasting on Austrian National Electricity Load"
```

`report/report.html` is already built and can be opened directly in a browser.

## Using the implementations

With `ferrifuzz` (the library is always imported as `import ferrifuzz as ff`):

```python
import ferrifuzz as ff
from fts_project.data import load_series

train = load_series("daily", "train")["load_mw"].to_numpy().tolist()
test = load_series("daily", "test")["load_mw"].to_numpy().tolist()

model = ff.fts.FuzzyTimeSeries(n_partitions=10, order=3, margin=0.0).fit(train)
y_pred = model.forecast(train[-3:] + test)
print(ff.metrics.score(test, y_pred))
print(model.summary(), model.get_partitions(), model.get_flrgs())
```

For grid evaluation with uniform diagnostics, use `FerrifuzzEngine`:

```python
from fts_project.data import load_series
from fts_project.ferrifuzz_engine import FerrifuzzEngine

train = load_series("daily", "train")["load_mw"].to_numpy()
test = load_series("daily", "test")["load_mw"].to_numpy()

result = FerrifuzzEngine(n_partitions=10, order=3).fit(train).forecast(test, train)
print(result.metrics())
print(result.backoff_counts, result.n_clamped)
```

Reference implementation (used for comparison and ablations):

```python
from fts_project.data import load_series
from fts_project.scratch import FTSModel

train = load_series("daily", "train")["load_mw"].to_numpy()
test = load_series("daily", "test")["load_mw"].to_numpy()

result = FTSModel(n_partitions=10, order=3).fit(train).forecast(test, history=train)
print(result.metrics(), result.backoff_counts, result.n_clamped)
```

## Implementation notes

- **No leakage:** the universe `U = [min(train), max(train)]` (`margin=0`),
  partitions and rules are built from training data only. Timestamps are used
  only for plotting. Rows are never shuffled.
- **One-step-ahead alignment:** every test point uses the `order` actual
  preceding readings (training tail for the first points), never future values.
- **Efficient lookup:** rules are stored in a `dict` keyed by the antecedent
  tuple, so lookup is O(1) at every back-off level.
- **Edge cases:** out-of-universe readings are clamped to `[lo, hi]`;
  unmatched `k`-state antecedents back off to their longest matching suffix
  `k−1, …, 1`; if even a single state was never an antecedent, the forecast is
  the centre of the most recent partition (level `0`). Counts are tracked in
  `ForecastResult.backoff_levels`.
- **Defuzzification:** classic Chen mean of matched consequent centres by
  default; `defuzz="frequency"` weights centres by training counts as an
  extension.

## References

- Chen, S.-M. (1996). *Forecasting enrollments based on fuzzy time series.*
  Fuzzy Sets and Systems, 81(3), 311–319.
- ferrifuzz documentation — <https://ferrifuzz.ir/docs/python-api/fts/> and
  <https://ferrifuzz.ir/docs/python-api/metrics/>
- Dataset: *Energy Weather Data from 2015 to 2020*, Kaggle (ENTSO-E
  Transparency Platform, `AT_load_actual_entsoe_transparency`).
