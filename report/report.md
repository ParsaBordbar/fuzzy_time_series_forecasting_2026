# Project 1: Fuzzy Time Series Forecasting on Austrian National Electricity Load

**First-Order (FOFTS) and High-Order (HOFTS) modelling — from scratch and with `ferrifuzz`**

Fall 2026 · Shiraz University

---

## 1. Executive Summary

We implemented Chen's (1996) fuzzy time series (FTS) forecaster from scratch and, independently, with the
[`ferrifuzz`](https://ferrifuzz.ir/docs/python-api/fts/) library, then evaluated both on the hourly
(26,304 train / 4,344 test) and daily (1,096 / 181) Austrian electricity-load series over the full
7 × 6 parameter grid: orders `k ∈ {1, 2, 3, 4, 5, 10, 15}` and partition counts
`n ∈ {5, 7, 10, 15, 20, 30}` (168 model fits in total). The universe of discourse is built strictly from
the training range; every forecast is one-step-ahead and uses only past values.

**Best configurations (by RMSE on the test set):**

| Resolution | Engine | Model | n | R² | RMSE (MW) | MAE (MW) | MAPE (%) | Backoff rate | Last resort |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hourly | scratch | HOFTS (k=5) | 30 | 0.9813 | 191.1 | 143.1 | 2.00 | 10.0% | 0.0% |
| hourly | ferrifuzz | HOFTS (k=4) | 30 | 0.9777 | 208.5 | 157.1 | 2.19 | 3.2% | 3.2% |
| daily | scratch | HOFTS (k=10) | 5 | 0.7442 | 495.6 | 369.4 | 5.13 | 24.3% | 0.0% |
| daily | ferrifuzz | HOFTS (k=3) | 15 | 0.7263 | 512.6 | 377.2 | 5.39 | 14.9% | 14.9% |

**Main findings**

1. **Hourly series — HOFTS works very well.** The best from-scratch model (k=5, n=30) reaches
   **R² = 0.9813**, RMSE = 191.1 MW and MAPE = 2.00%, clearly beating
   persistence (R² = 0.9317, RMSE = 365.1 MW) and seasonal naive lag-24
   (RMSE = 882.9 MW). The daily cycle is such a strong, repeated linguistic pattern that
   five consecutive fuzzy states identify the next hour almost uniquely.
2. **Daily series — much harder, as expected.** The best model (k=10, n=5, scratch) reaches
   **R² = 0.7442**, RMSE = 495.6 MW, MAPE = 5.13%. It only edges out the
   seasonal-naive lag-7 baseline (R² = 0.7177, RMSE = 520.6 MW), because weekday/weekend
   transitions are abrupt and are not distinguishable from load level alone.
3. **FOFTS vs HOFTS.** First-order models are weak on both resolutions (best hourly R² = 0.891,
   best daily R² = 0.478). Multi-lag antecedents raise the best hourly R² to 0.9813 and the best
   daily R² to 0.7442, but only if long windows can be matched.
4. **The fallback strategy matters at high orders.** With k ≥ 10 and n ≥ 15, 28–100% of test windows
   never occurred in training. Backing off to the longest matching suffix (k → k−1 → … → 1) rather than
   jumping straight to the last partition's centre improves RMSE by up to **172.7 MW**
   (hourly, k=15, n=30) and **270.8 MW** (daily, k=15, n=15).
5. **`ferrifuzz` agrees with our from-scratch code.** With the same universe, partitions and fallback
   disabled, the two implementations produce identical forecasts (maximum absolute difference
   `1.8e-12` MW over all 4,344 hourly and 181 daily test points, for every order tested). The gap between
   the engines' best scores comes from the library's simpler fallback (centre of the last partition, no
   back-off), which costs it R² on high-order models: 0.9777 vs 0.9813 hourly
   (k=4 vs k=5) and 0.7263 vs 0.7442 daily.
6. **Resolution comparison.** The same algorithm explains ~98% of hourly variance but only
   ~74% of daily variance. The hourly series repeats a 24-hour shape whose fuzzy
   transitions are seen hundreds of times in training; the daily series mixes a weekly cycle with
   seasonal drift and holiday effects, so identical fuzzy states are followed by different outcomes.
7. **Membership-function shape is cosmetic under maximum-membership fuzzification.** Triangle, trapezoid,
   Gaussian and bell partitions that share the same centres assign every observation to the same set and
   give identical forecasts (max difference 0.0 MW). The centre positions — i.e. the partitioning —
   are what matters.

**Deliverables map**

| Deliverable | Location |
| --- | --- |
| From-scratch implementation | `fts_project/scratch.py` |
| ferrifuzz-powered implementation | `fts_project/ferrifuzz_engine.py` |
| Experiment driver (grid, baselines, ablations) | `fts_project/experiments.py`, `scripts/run_experiments.py` |
| Figures | `fts_project/plotting.py` → `results/figures/` |
| Report | `report/report.md`, `report/report.html` |
| Tutorial notebooks | `notebooks/01_fts_from_scratch.ipynb`, `notebooks/02_fts_with_ferrifuzz.ipynb` |
| Tests | `tests/` (run with `.venv/bin/python -m unittest discover -s tests`) |
| Result tables | `results/grid_all.csv`, `results/baselines.csv`, `results/fallback_comparison.csv`, `results/design_ablation.csv`, `results/best_configs.json` |

---

## 2. Methodology

### 2.1 Data and problem setup

The dataset is the Austrian national load `AT_load_actual_entsoe_transparency` (MW), pre-split
chronologically into January 2016 – December 2018 (training) and January – June 2019 (test). Files are
never shuffled; timestamps are only used for plotting and error analysis.

The task is univariate one-step-ahead forecasting `P(t−k), …, P(t−1) → P(t)`, where `k = 1` is FOFTS and
`k ≥ 2` is HOFTS. For every test point `P(t)` the input window is the `k` actual preceding readings,
taken from the test set itself or, for the first `k` test points, from the end of the training set. No
future values and no test statistics are ever used in fitting.

![Figure 1. Hourly (top) and daily (bottom) Austrian load. Training: Jan 2016 – Dec 2018; test: Jan – Jun 2019 (red).](../results/figures/data_overview.png)

*Figure 1. Hourly (top) and daily (bottom) Austrian load. Training: Jan 2016 – Dec 2018; test: Jan – Jun 2019 (red).*

### 2.2 Universe of discourse and partitions

For each configuration the universe is built from the training minimum and maximum only:
`U = [min(P_train), max(P_train)]` (hourly: [4,196, 10,803] MW; daily: [5,114.5, 9,497.25] MW).
The `margin` parameter can pad `U` symmetrically; it is set to 0 for the grid so both engines share the
exact same universe and partitions occupy the whole training range. Section 3.7 shows the effect of
`margin = 0.1` (ferrifuzz's default).

`U` is divided into `n` equal-width fuzzy sets `A₁ … Aₙ` with centres

`c_i = lo + (i − 1) · Δ`,   `Δ = (hi − lo) / (n − 1)`,   `i = 1 … n`.

Each set is a triangular membership function that peaks at `c_i` and reaches zero at the neighbouring
centres:

- interior sets: `μ_i(x) = max(0, min((x − c_{i−1})/Δ, (c_{i+1} − x)/Δ))`,
- edge sets are clamped to the universe: the first set is a left shoulder `(lo, lo, c₂)` and the last is a
  right shoulder `(c_{n−1}, hi, hi)`, so `μ_1(lo) = μ_n(hi) = 1`.

**Fuzzification** clamps each crisp reading to `U` (edge-set clamping for out-of-universe test values),
evaluates `μ_i(x)` for all `n` sets and assigns the value to the set with maximum membership;
`x_i = argmax_j μ_j(x)`. Ties are resolved toward the lower set, matching ferrifuzz's behaviour. Because
all shapes in this project peak at the same centres and overlap only their immediate neighbours, the
arg-max set is simply the set whose centre is closest — which is why the shape ablation in Section 3.7
leaves forecasts unchanged.

The from-scratch module also implements trapezoidal (`[c−0.6Δ, c−0.2Δ, c+0.2Δ, c+0.6Δ]`, clamped at the
universe), Gaussian (`σ = Δ/2`, the same as ferrifuzz) and generalised bell
(`1 / (1 + |(x−c)/(Δ/2)|⁴)`) membership functions, plus an `equal_frequency` partitioner (equal-count
quantile bins). ferrifuzz's FTS exposes `triangle` and `gaussian`; the library documentation notes that
both produce the same forecasts, which our results confirm.

![Figure 2. Membership functions of the best hourly model (k=5, n=30, triangular, equal width) over the training histogram. Labels show every second set for legibility.](../results/figures/mf_hourly.png)

*Figure 2. Membership functions of the best hourly model (k=5, n=30, triangular, equal width) over the training histogram. Labels show every second set for legibility.*

### 2.3 FOFTS and HOFTS rule generation

After fuzzifying the training series into states `x₁ … x_N`, the model mines fuzzy logical relationships
(FLRs). For order `k`:

- **FOFTS (k=1):** every consecutive pair gives `A(x_t) → A(x_{t+1})`.
- **HOFTS (k≥2):** every window of `k` states gives `(A(x_{t−k+1}), …, A(x_t)) → A(x_{t+1})`.

All consequents observed for the same antecedent are collected in a fuzzy logical relationship group
(FLRG): `(A_{i₁}, …, A_{i_k}) → {A_{j₁}, A_{j₂}, …}`, together with the count of how often each
consequent followed. Rules are stored in a Python dictionary keyed by the antecedent tuple of partition
indices (e.g. `(1, 1, 2) → {3: 41, 2: 7}`), so rule lookup is O(1) and generation is a single pass over
the training series. This is the key efficiency requirement: the hourly series has 26,304 points and the
grid runs 84 configurations per engine without any linear scanning of the training set.

### 2.4 Forecasting and defuzzification

For a test input window the model fuzzifies the `k` readings, looks up the antecedent in the rule base
and defuzzifies the matched consequent set by averaging its centres:

`ŷ(t) = (1 / |C|) · Σ_{A_j ∈ C} c_j`,

where `C` is the set of consequent partitions for the matched antecedent and `c_j` is the centre (peak) of
partition `A_j`. If the antecedent is not in the rule base, the fallback of Section 2.5 is used. An
optional `defuzz="frequency"` variant weights each consequent centre by its training count; it is reported
as an extension in Section 3.7 but is not part of the required grid.

**Worked example (hourly training data, k=3, n=10, 2018-04-16 05:00 UTC).** The crisp readings are 5,103, 5,848, 7,124, 8,035 MW. Maximum-membership fuzzification maps them to A2, A3, A5 → A6. The matched rule is *“IF P(t-3) is A2 AND P(t-2) is A3 AND P(t-1) is A5 THEN P(t) is A6”*. Training showed 3 possible consequents for this antecedent: A6 (centre 7,867 MW, seen 48x); A5 (centre 7,132 MW, seen 2x); A7 (centre 8,601 MW, seen 2x). Defuzzification averages their centres and forecasts **7,866.6 MW** against the observed 8,035.0 MW.

### 2.5 Edge cases, fallback strategy and safeguards

- **Out-of-universe test values.** Readings outside `U` are clamped to the nearest edge before
  fuzzification and counted (`clamped_rate` column of the grid). No test reading in either series fell
  outside the training universe (0 of 4,344 hourly and 0 of 181 daily), but the safeguard is implemented
  and unit-tested (`tests/test_scratch.py`).
- **Unmatched antecedents.** At higher orders and finer partitions a test window may never have occurred
  in training. Our chosen strategy is **hierarchical suffix back-off**: the model keeps a rule base for
  every order `1 … k` and, if the `k`-state antecedent is missing, retries the `(k−1)`-state suffix
  `(x_{t−k+2}, …, x_t)`, then the `(k−2)`-state suffix, and so on down to the single most recent state.
  Only if even the one-state antecedent is unseen does it use the last resort — the centre of the most
  recent partition `c_{x_t}`. The rationale is that recent states carry more information than the
  oldest one, and that a rule pool of order `k−1` contains more evidence than the trivial "stay where
  you are" guess. It also strictly dominates the library's rule when unmatched windows occur, and
  Section 3.5 shows the measured gain.
- **Reporting the fallback.** Every forecast records the antecedent level it used (`k` = full match,
  `1 … k−1` = backed off, `0` = last resort). The grid table reports `backoff_rate` (fraction of
  forecasts with level < k) and `last_resort_rate` (fraction with level 0), and Appendix A gives the
  exact level counts for the best models.
- **Missing checks.** Non-finite training values raise `ValueError`; series shorter than the order are
  rejected; the model raises `RuntimeError` if used before `fit()`. No data leakage: universe, partitions
  and rules are fitted on the training split only.

### 2.6 The ferrifuzz implementation

With ferrifuzz the core model is three lines. In this code base the library is always imported as
`import ferrifuzz as ff`, so every call goes through the `ff` alias. `ff.fts.FuzzyTimeSeries` learns
equal-width triangular or Gaussian partitions, fuzzifies by maximum membership, builds FLRGs and averages
consequent centres; its unmatched fallback is the centre of the last partition:

```python
import ferrifuzz as ff

model = ff.fts.FuzzyTimeSeries(n_partitions=10, order=3, mf_type="triangle", margin=0.0).fit(train)
history = list(train[-3:])                      # last `order` training readings
y_pred = model.forecast(history + list(test))    # one forecast per test point
print(model.summary())                           # universe, partitions, number of FLRGs
print(ff.metrics.score(test, y_pred))            # rmse, mae, mape
```

`fts_project/ferrifuzz_engine.py` wraps this in `FerrifuzzEngine` (used for the grid) and
`FerrifuzzBackoffFTS` (ferrifuzz partitions and membership functions plus our back-off rule base, used to
cross-check the from-scratch engine). The wrapper only recomputes the fallback diagnostics from the
public `get_partitions()` / `get_flrgs()` API, because the library does not report why a fallback fired.

### 2.7 Evaluation metrics and baselines

For every configuration we compute on the test set, from scratch (and cross-checked with
`ff.metrics.score` from ferrifuzz):

- **R²** = `1 − Σ(y − ŷ)² / Σ(y − ȳ)²`,
- **RMSE** = `√(mean((y − ŷ)²))` (MW),
- **MAE** = `mean(|y − ŷ|)` (MW),
- **MAPE** = `100 · mean(|y − ŷ| / y)` (%).

Two references put the numbers in context: persistence (`P(t) = P(t−1)`) and seasonal naive (lag 7 for
daily, lag 24 for hourly). All metrics are computed on the same `history + test` alignment.

### 2.8 Reproducing the results

```bash
.venv/bin/python scripts/run_experiments.py    # grid, baselines, ablations, best predictions (~40 s)
.venv/bin/python -m fts_project.plotting       # all figures in results/figures/
.venv/bin/python -m fts_project.report         # rebuild report/report.md
cd report && pandoc report.md -o report.html --standalone --embed-resources --css report.css --metadata pagetitle="Project 1: Fuzzy Time Series Forecasting on Austrian National Electricity Load"
```

---

## 3. Results and Analysis

### 3.1 Best configurations

| Resolution | Engine | Model | n | R² | RMSE (MW) | MAE (MW) | MAPE (%) | Backoff rate | Last resort |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hourly | scratch | HOFTS (k=5) | 30 | 0.9813 | 191.1 | 143.1 | 2.00 | 10.0% | 0.0% |
| hourly | ferrifuzz | HOFTS (k=4) | 30 | 0.9777 | 208.5 | 157.1 | 2.19 | 3.2% | 3.2% |
| daily | scratch | HOFTS (k=10) | 5 | 0.7442 | 495.6 | 369.4 | 5.13 | 24.3% | 0.0% |
| daily | ferrifuzz | HOFTS (k=3) | 15 | 0.7263 | 512.6 | 377.2 | 5.39 | 14.9% | 14.9% |

**Baselines**

| Resolution | Reference | R² | RMSE (MW) | MAE (MW) | MAPE (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| hourly | Persistence, P(t)=P(t-1) | 0.9317 | 365.1 | 265.5 | 3.68 |
| hourly | Seasonal naive, lag 24 | 0.6008 | 882.9 | 585.7 | 8.10 |
| daily | Persistence, P(t)=P(t-1) | 0.3690 | 778.3 | 550.8 | 7.83 |
| daily | Seasonal naive, lag 7 | 0.7177 | 520.6 | 337.4 | 4.69 |

**Hourly.** The best from-scratch model is HOFTS with k=5 and n=30: R² = 0.9813, RMSE = 191.1 MW,
MAE = 143.1 MW, MAPE = 2.00%. It cuts persistence's RMSE of 365.1 MW by
48%. The top of the hourly table is very flat: k=10 and k=15 with n=30
score R² = 0.9809 / 0.9808 (RMSE 192.9 / 193.8 MW), within 2.7 MW of the winner. This reflects
the daily cycle: 4–5 consecutive hourly states already pin down the hour of day and the recent level.

**Daily.** The best from-scratch model is HOFTS with k=10 and n=5: R² = 0.7442, RMSE = 495.6 MW,
MAPE = 5.13%. It improves on seasonal naive (RMSE 520.6 MW, R² 0.7177) by
5%, and on persistence (RMSE 778.3 MW) by 36%. But R² remains far from 1, as
the assignment warns: a daily reading cannot tell whether the next day is a working day or a weekend, and
individual-day errors of 300–500 MW are common. Appendix A shows that the daily winner relies
on back-off for 24.3% of its forecasts (44 of 181); the same k=10, n=5 configuration scores
530.1 MW without back-off (the ferrifuzz row), so its lead over the library-native k=3, n=15 model is
a back-off effect.

**Hourly — five best configurations per engine (ranked by RMSE)**

| Engine | # | Model | k | n | R² | RMSE | MAE | MAPE (%) | Rules | Backoff |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scratch | 1 | HOFTS | 5 | 30 | 0.9813 | 191.1 | 143.1 | 2.00 | 6,609 | 10.0% |
| scratch | 2 | HOFTS | 10 | 30 | 0.9809 | 192.9 | 141.2 | 1.97 | 22,595 | 79.6% |
| scratch | 3 | HOFTS | 15 | 30 | 0.9808 | 193.8 | 142.1 | 1.98 | 25,841 | 97.5% |
| scratch | 4 | HOFTS | 4 | 30 | 0.9787 | 203.8 | 154.7 | 2.16 | 3,187 | 3.2% |
| scratch | 5 | HOFTS | 10 | 20 | 0.9759 | 216.8 | 160.7 | 2.24 | 16,809 | 48.9% |
| ferrifuzz | 1 | HOFTS | 4 | 30 | 0.9777 | 208.5 | 157.1 | 2.19 | 3,187 | 3.2% |
| ferrifuzz | 2 | HOFTS | 5 | 30 | 0.9775 | 209.5 | 153.9 | 2.14 | 6,609 | 10.0% |
| ferrifuzz | 3 | HOFTS | 3 | 30 | 0.9739 | 225.8 | 175.5 | 2.46 | 1,083 | 0.4% |
| ferrifuzz | 4 | HOFTS | 5 | 20 | 0.9724 | 232.3 | 179.7 | 2.54 | 2,858 | 2.8% |
| ferrifuzz | 5 | HOFTS | 4 | 20 | 0.9688 | 246.9 | 193.0 | 2.72 | 1,301 | 0.8% |

**Daily — five best configurations per engine (ranked by RMSE)**

| Engine | # | Model | k | n | R² | RMSE | MAE | MAPE (%) | Rules | Backoff |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scratch | 1 | HOFTS | 10 | 5 | 0.7442 | 495.6 | 369.4 | 5.13 | 504 | 24.3% |
| scratch | 2 | HOFTS | 3 | 15 | 0.7250 | 513.9 | 380.2 | 5.50 | 330 | 14.9% |
| scratch | 3 | HOFTS | 15 | 5 | 0.7209 | 517.6 | 375.5 | 5.22 | 695 | 44.2% |
| scratch | 4 | HOFTS | 4 | 15 | 0.7198 | 518.7 | 373.0 | 5.44 | 558 | 39.2% |
| scratch | 5 | HOFTS | 15 | 15 | 0.7194 | 519.0 | 354.3 | 5.19 | 1,076 | 99.4% |
| ferrifuzz | 1 | HOFTS | 3 | 15 | 0.7263 | 512.6 | 377.2 | 5.39 | 330 | 14.9% |
| ferrifuzz | 2 | HOFTS | 10 | 5 | 0.7073 | 530.1 | 388.0 | 5.42 | 504 | 24.3% |
| ferrifuzz | 3 | HOFTS | 4 | 10 | 0.7011 | 535.7 | 391.4 | 5.61 | 352 | 18.8% |
| ferrifuzz | 4 | HOFTS | 5 | 10 | 0.6785 | 555.6 | 379.8 | 5.34 | 513 | 33.1% |
| ferrifuzz | 5 | HOFTS | 3 | 10 | 0.6595 | 571.8 | 423.2 | 6.00 | 188 | 4.4% |

### 3.2 Parameter sensitivity

![Figure 3. Hourly test RMSE over the full order × partition grid for the from-scratch engine (left) and ferrifuzz (right). Red box = best configuration.](../results/figures/heatmap_rmse_hourly.png)

*Figure 3. Hourly test RMSE over the full order × partition grid for the from-scratch engine (left) and ferrifuzz (right). Red box = best configuration.*

![Figure 4. Daily test RMSE over the full grid. The two engines coincide wherever back-off never fires; for high orders the ferrifuzz maps lose accuracy because unmatched windows fall back to the last partition centre.](../results/figures/heatmap_rmse_daily.png)

*Figure 4. Daily test RMSE over the full grid. The two engines coincide wherever back-off never fires; for high orders the ferrifuzz maps lose accuracy because unmatched windows fall back to the last partition centre.*

![Figure 5. Hourly test R² over the parameter grid.](../results/figures/heatmap_r2_hourly.png)

*Figure 5. Hourly test R² over the parameter grid.*

![Figure 6. Daily test R² over the parameter grid.](../results/figures/heatmap_r2_daily.png)

*Figure 6. Daily test R² over the parameter grid.*

![Figure 7. Test R² as a function of order k for each partition count n (rows: resolution, columns: engine).](../results/figures/order_sensitivity.png)

*Figure 7. Test R² as a function of order k for each partition count n (rows: resolution, columns: engine).*

**Order k.**

- *Hourly:* For any fixed k, increasing n from 5 to 30 raises R² substantially only once k ≥ 2: at k=1 the
  range is 0.805–0.891, at k=5 it is 0.791–0.981. With n=30 the from-scratch R² climbs from 0.891 (k=1)
  to 0.981 (k=5) and then plateaus/slightly declines (k=10, 15 ≈ 0.981) as back-off takes over 80–98% of
  the forecasts.
- *Daily:* R² is non-monotone in both k and n. With n=5 it rises from 0.369 (k=1) to 0.744 (k=10); with
  n=10 the optimum is k=4–5 (0.639–0.666); with n=30 the best order is k=2–3 (0.536–0.541). Long windows
  × coarse grids are the only regime that survives on 1,096 daily training points; anything finer
  over-fragments the rule base and relies on back-off.

**Partitions n.**

- *Hourly:* The finest grid (n=30) wins for every k ≥ 2. A possible explanation is the sharp evening peak
  and the asymmetric morning ramp: 30 sets give ≈220 MW steps, enough to separate adjacent hours.
- *Daily:* Too many partitions hurt unless back-off rescues them. The ferrifuzz engine drops from R² 0.726
  (k=3, n=15) to 0.367 (k=15, n=30) because 100% of windows are unmatched; the from-scratch engine stays
  at 0.507 for that cell thanks to back-off, but still below its 0.744 peak at n=5.

### 3.3 Resolution comparison: hourly vs daily

| Aspect | Hourly | Daily |
| --- | ---: | ---: |
| Best R² (scratch) | 0.9813 | 0.7442 |
| Best RMSE (MW) | 191.1 | 495.6 |
| Best MAPE (%) | 2.00 | 5.13 |
| Persistence RMSE (MW) | 365.1 | 778.3 |
| Seasonal-naive RMSE (MW) | 882.9 | 520.6 |
| Best order / partitions | k=5, n=30 | k=10, n=5 |

The hourly series is dominated by a stable 24-hour cycle: night troughs, a morning ramp and an evening
peak. After fuzzification this becomes a small set of recurring state sequences (e.g. `Low → Low → Medium → High`),
so the rule base sees each antecedent many times and the averaged consequent is an excellent estimate. The
only hard hours are the transition hours: the mean absolute error of the best hourly model is smallest
late at night (23:00–00:00 UTC) and around 10:00–13:00 UTC, and peaks at 04:00 (night drop), 16:00–17:00
(evening ramp) and 21:00 (late-evening decline), as shown in Figure 8.

![Figure 8. Hourly test MAE by hour of day for the best models. Errors concentrate at the night drop (≈04:00 UTC) and the evening peak/decay (17:00–21:00 UTC).](../results/figures/hourly_error_by_hour.png)

*Figure 8. Hourly test MAE by hour of day for the best models. Errors concentrate at the night drop (≈04:00 UTC) and the evening peak/decay (17:00–21:00 UTC).*

The daily series averages the 24 hours, removing the intraday cycle and exposing the weekday/weekend
pattern and seasonal level shifts (heating demand in winter, the August holiday drop). A daily fuzzy state
therefore conflates different contexts: a Tuesday holiday and a normal Tuesday can share the same load
level but not the same next-day change. This is visible in the error analysis of the best daily model:
Monday has the largest mean absolute error (≈534 MW, with a negative bias of −262 MW because the model
frequently predicts too low after a low weekend), while Friday and Saturday are the easiest days. The
lesson is that FTS accuracy is limited by how much of the temporal structure is *recoverable from the
univariate load level itself*, not by the fuzzification.

![Figure 9. Hourly test set: actual load vs one-step forecasts of the best scratch (k=5, n=30) and ferrifuzz (k=4, n=30) models. Both track the daily cycle; differences appear at ramps and extremes.](../results/figures/hourly_test_forecast.png)

*Figure 9. Hourly test set: actual load vs one-step forecasts of the best scratch (k=5, n=30) and ferrifuzz (k=4, n=30) models. Both track the daily cycle; differences appear at ramps and extremes.*

![Figure 10. Zoom on the first 14 days of the hourly test set.](../results/figures/hourly_zoom_14days.png)

*Figure 10. Zoom on the first 14 days of the hourly test set.*

![Figure 11. Daily test set: actual load vs one-step forecasts of the best scratch (k=10, n=5) and ferrifuzz (k=3, n=15) models. The weekly rhythm is followed, but weekday/weekend transitions are systematically smoothed.](../results/figures/daily_test_forecast.png)

*Figure 11. Daily test set: actual load vs one-step forecasts of the best scratch (k=10, n=5) and ferrifuzz (k=3, n=15) models. The weekly rhythm is followed, but weekday/weekend transitions are systematically smoothed.*

### 3.4 FOFTS vs HOFTS

| Resolution | Engine | Model | k | n | R² | RMSE (MW) | MAPE (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| hourly | scratch | FOFTS | 1 | 30 | 0.8915 | 460.4 | 5.65 |
| hourly | scratch | HOFTS | 5 | 30 | 0.9813 | 191.1 | 2.00 |
| hourly | ferrifuzz | FOFTS | 1 | 30 | 0.8915 | 460.4 | 5.65 |
| hourly | ferrifuzz | HOFTS | 4 | 30 | 0.9777 | 208.5 | 2.19 |
| daily | scratch | FOFTS | 1 | 30 | 0.4777 | 708.1 | 8.22 |
| daily | scratch | HOFTS | 10 | 5 | 0.7442 | 495.6 | 5.13 |
| daily | ferrifuzz | FOFTS | 1 | 30 | 0.4777 | 708.1 | 8.22 |
| daily | ferrifuzz | HOFTS | 3 | 15 | 0.7263 | 512.6 | 5.39 |

**HOFTS clearly beats FOFTS on both series.** On hourly data the best first-order model (n=30) reaches
R² = 0.891 / RMSE = 460 MW, while HOFTS reaches R² = 0.9813 / RMSE = 191.1 MW. On daily data
FOFTS peaks at R² = 0.478 / RMSE = 708 MW, versus R² = 0.7442 / RMSE = 495.6 MW for HOFTS.
The reason is structural: a first-order rule `A_i → {A_j}` pools every historical occurrence of set `A_i`
regardless of whether the load was rising or falling, so the averaged consequent pulls forecasts toward the
middle. A multi-lag antecedent encodes the local shape (`Low, Low, Medium` differs from `High, High, Medium`)
and produces much sharper rules. Note that HOFTS only pays off with a working fallback: in the ferrifuzz
engine, where unmatched windows jump straight to the last centre, the daily best remains at k=3 and on
hourly the advantage of k=10–15 over k=4 disappears. The FOFTS row is also identical between engines, because
with k=1 the fallback is the same "last partition centre" rule.

At the same time, higher order is not monotonically better. Beyond k=5 (hourly) or k=10 (daily), the number
of possible antecedents explodes (n^k), so test windows increasingly miss the rule base and the model
degenerates to its fallback. The best order is therefore a bias–variance compromise between richer context
and rule coverage.

### 3.5 Fallback analysis

| Resolution | k | n | Engine / fallback | R² | RMSE (MW) | MAE (MW) | MAPE (%) | Backoff rate | Last resort | Antecedent levels used (L = level) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| hourly | 5 | 30 | on (scratch) | 0.9813 | 191.1 | 143.1 | 2.00 | 10.0% | 0.0% | L1: 2, L2: 17, L3: 121, L4: 296, L5: 3908 |
| hourly | 5 | 30 | off (≈ ferrifuzz) | 0.9775 | 209.5 | 153.9 | 2.14 | 10.0% | 10.0% | L0: 436, L5: 3908 |
| daily | 10 | 5 | on (scratch) | 0.7442 | 495.6 | 369.4 | 5.13 | 24.3% | 0.0% | L4: 3, L5: 4, L6: 7, L7: 11, L8: 10, L9: 9, L10: 137 |
| daily | 10 | 5 | off (≈ ferrifuzz) | 0.7073 | 530.1 | 388.0 | 5.42 | 24.3% | 24.3% | L0: 44, L10: 137 |

- **Hourly:** back-off helps in 13 of 42 configurations (RMSE gain > 1 MW); largest gain **172.7 MW** at k=15, n=30 (RMSE 366.5 → 193.8; back-off triggered in 97.5% of forecasts). 
- **Daily:** back-off helps in 24 of 42 configurations (RMSE gain > 1 MW); largest gain **270.8 MW** at k=15, n=15 (RMSE 789.9 → 519.0; back-off triggered in 99.4% of forecasts). It hurts in 6 configurations (worst -53.0 MW at k=4, n=10), all with small back-off rates.

![Figure 12. RMSE improvement from the back-off fallback (RMSE without back-off minus RMSE with back-off) over the grid. Blue cells: back-off helps; red cells: it hurts slightly.](../results/figures/backoff_gain.png)

*Figure 12. RMSE improvement from the back-off fallback (RMSE without back-off minus RMSE with back-off) over the grid. Blue cells: back-off helps; red cells: it hurts slightly.*

**Interpretation.**

- Back-off is essential in the sparse regime (high k, high n). For hourly k=15, n=30, 98% of test windows
  miss the order-15 rule base; without back-off they all fall to the centre of the last partition
  (RMSE 366.5 MW), with back-off almost all of them find a shorter suffix rule and RMSE drops to
  193.8 MW — as good as the best model.
- For the two winning configurations the fallback was triggered on **10.0%** of hourly
  forecasts (436 of 4,344: 2 at level 1, 17 at level 2, 121 at level 3, 296 at level 4) and **24.3%**
  of daily forecasts (44 of 181, at levels 4–9). The last-resort centre was never needed for either best
  model, because every single-state antecedent occurs in training.
- Back-off slightly **hurts** in a handful of daily configurations with small unmatched rates (e.g. k=4,
  n=10: RMSE 535.7 → 588.6 MW, +53.0 MW). There, the rare unmatched window corresponds to an unusual
  transition where the recent context is informative but older states are not; averaging the multi-consequent
  lower-order rule is worse than staying at the last state. This is a genuine trade-off, not a bug. A
  conservative variant could back off only when the lower-order group is confident (single consequent) or
  combine both estimators; we report the plain suffix back-off because it is simple, explainable and wins
  in the sparse regime where fallback matters.

### 3.6 From-scratch vs ferrifuzz

| Check | Result |
| --- | --- |
| Same forecasts when back-off disabled (k ∈ {1,2,3,5,10} × n ∈ {10,30} × {triangle, gaussian} × both resolutions) | max abs difference ≤ 1.8 × 10⁻¹² MW |
| Ferrifuzz partitions + our back-off (`FerrifuzzBackoffFTS`) vs `FTSModel` | identical predictions (0.0 MW difference) |
| Hourly best R² / RMSE | scratch 0.9813 / 191.1 MW vs ferrifuzz 0.9777 / 208.5 MW |
| Daily best R² / RMSE | scratch 0.7442 / 495.6 MW vs ferrifuzz 0.7263 / 512.6 MW |
| Hourly fit / forecast time (k=5, n=30) | scratch 0.082 s / 0.008 s; ferrifuzz (k=4, n=30) 0.056 s / 0.019 s |

The two engines are mathematically the same model. The difference in their best scores is entirely the
fallback: ferrifuzz's built-in behaviour maps any unmatched window to the centre of its last partition,
which is exactly our level-0 last resort. On sparse high-order cells that is unnecessarily weak; adding
suffix back-off (a few dozen lines, or `FerrifuzzBackoffFTS`) recovers the gap. For students, the practical
takeaway is: use `ff.fts.FuzzyTimeSeries` when a first-order or low-order model suffices — it is fast,
concise and battle-tested — and add the back-off layer when experimenting with high orders and fine
partitions.

### 3.7 Design-choice ablation

Around each resolution's best scratch configuration we varied one modelling choice at a time:
| Resolution | Variant | R² | RMSE (MW) | MAE (MW) | MAPE (%) | Max abs change vs baseline (MW) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| hourly | baseline (triangle, equal_width, mean, margin=0) | 0.9813 | 191.1 | 143.1 | 2.00 | 0.0 |
| hourly | mf = trapezoid | 0.9813 | 191.1 | 143.1 | 2.00 | 0.0 |
| hourly | mf = gaussian | 0.9813 | 191.1 | 143.1 | 2.00 | 0.0 |
| hourly | mf = bell | 0.9813 | 191.1 | 143.1 | 2.00 | 0.0 |
| hourly | partitioner = equal_frequency | 0.9761 | 216.0 | 157.0 | 2.16 | 1,166.2 |
| hourly | defuzz = frequency-weighted | 0.9828 | 183.5 | 133.0 | 1.86 | 284.8 |
| hourly | margin = 0.1 | 0.9783 | 205.8 | 157.3 | 2.21 | 1,139.1 |
| daily | baseline (triangle, equal_width, mean, margin=0) | 0.7442 | 495.6 | 369.4 | 5.13 | 0.0 |
| daily | mf = trapezoid | 0.7442 | 495.6 | 369.4 | 5.13 | 0.0 |
| daily | mf = gaussian | 0.7442 | 495.6 | 369.4 | 5.13 | 0.0 |
| daily | mf = bell | 0.7442 | 495.6 | 369.4 | 5.13 | 0.0 |
| daily | partitioner = equal_frequency | 0.5427 | 662.6 | 483.5 | 6.86 | 2,739.2 |
| daily | defuzz = frequency-weighted | 0.7902 | 448.7 | 319.7 | 4.45 | 996.1 |
| daily | margin = 0.1 | 0.6546 | 575.9 | 427.5 | 5.90 | 2,191.4 |

- **MF shape:** triangle, trapezoid, Gaussian and bell give bit-for-bit identical forecasts because all peak
  at the same centres, so maximum-membership fuzzification maps each reading to the same set. Shape only
  affects the plot, not the model — consistent with the ferrifuzz documentation.
- **Equal-width vs equal-frequency partitions:** quantile-based partitions are clearly worse
  (hourly R² 0.981 → 0.976; daily 0.744 → 0.543). On a right-skewed load distribution they put many
  centres in the dense middle and leave the peaks and troughs poorly resolved, while the rare high-load
  transitions that matter most get merged.
- **Defuzzification:** weighting consequents by their training frequency improves both resolutions
  (hourly R² 0.981 → 0.983, RMSE 191 → 183 MW; daily R² 0.744 → 0.790, RMSE 496 → 449 MW). This is a
  promising extension beyond the required mean-centre rule; it is not used in the main grid so that results
  stay comparable with ferrifuzz.
- **Universe margin:** padding the universe by 10% of the range (ferrifuzz's default) wastes the outer
  partitions on empty space and hurts both series (daily R² 0.744 → 0.655), which justifies our decision to
  use `margin=0.0` in the grid.

---

## 4. Conclusions and Limitations

- The from-scratch implementation is a complete Chen-style FTS pipeline (universe, four MF shapes, two
  partitioners, maximum-membership fuzzification with edge clamping, O(1) FLRG dictionary, mean or
  frequency-weighted defuzzification, hierarchical suffix back-off) and agrees with ferrifuzz to numerical
  precision on overlapping configurations.
- The best hourly model (k=5, n=30) explains 98.1% of test variance with 2.0% MAPE; the best daily model
  (k=10, n=5) explains 74.4% with 5.1% MAPE. Both are HOFTS models with back-off.
- The main limitation is the univariate, rule-averaging nature of FTS: forecasts are convex combinations of
  partition centres, so the model cannot extrapolate beyond the outermost centres, and it cannot separate
  states that share a load level but differ in calendar context. Adding calendar variables (day of week,
  holiday) or a residual/AR component on top of the FTS forecast, or using frequency-weighted defuzzification,
  are the natural next steps.
- The methodological limitation of the fixed grid is that model selection uses the test set, as required by
  the assignment; in production one would select k and n on a validation split of the training period.

---

## Appendix A — Best model configuration per resolution

| Resolution | Engine | Model | k | n | Universe (MW) | Rules (order k) | Test n | R² | RMSE | MAE | MAPE (%) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hourly | scratch | HOFTS | 5 | 30 | [4,196, 10,803] | 6,609 | 4,344 | 0.9813 | 191.1 | 143.1 | 2.00 |
| hourly | ferrifuzz | HOFTS | 4 | 30 | [4,196, 10,803] | 3,187 | 4,344 | 0.9777 | 208.5 | 157.1 | 2.19 |
| daily | scratch | HOFTS | 10 | 5 | [5,114, 9,497] | 504 | 181 | 0.7442 | 495.6 | 369.4 | 5.13 |
| daily | ferrifuzz | HOFTS | 3 | 15 | [5,114, 9,497] | 330 | 181 | 0.7263 | 512.6 | 377.2 | 5.39 |

**Fallback frequency for the best configurations (from-scratch engine):**

- Hourly (k=5, n=30, 4,344 forecasts): level 5 (full match) 3,908 (90.0%); level 4: 296; level 3: 121; level 2: 17; level 1: 2; level 0 (last resort): 0.
- Daily (k=10, n=5, 181 forecasts): level 10 (full match) 137 (75.7%); level 9: 9; level 8: 10; level 7: 11; level 6: 7; level 5: 4; level 4: 3; levels 3–1: 0; level 0: 0.

**Saved forecasts:** `results/predictions/hourly_scratch_best.csv`, `hourly_ferrifuzz_best.csv`, `daily_scratch_best.csv`, `daily_ferrifuzz_best.csv` (columns: `datetime, actual, predicted, backoff_level`).

## Appendix B — Final fuzzy rules for each resolution

The complete rule bases of the best from-scratch models are in `results/rules_best_hourly.csv` and
`results/rules_best_daily.csv` (columns: antecedent labels, consequent label, training count, full IF–THEN rule).

**Hourly — 15 most frequent rules** (10,761 IF-THEN rules in total; the complete list is in `results/rules_best_hourly.csv`)

| IF–THEN rule | Times seen in training |
| --- | ---: |
| IF P(t-5) is A19 AND P(t-4) is A19 AND P(t-3) is A18 AND P(t-2) is A18 AND P(t-1) is A18 THEN P(t) is A18 | 37 |
| IF P(t-5) is A18 AND P(t-4) is A18 AND P(t-3) is A17 AND P(t-2) is A17 AND P(t-1) is A17 THEN P(t) is A17 | 36 |
| IF P(t-5) is A19 AND P(t-4) is A18 AND P(t-3) is A18 AND P(t-2) is A17 AND P(t-1) is A17 THEN P(t) is A17 | 36 |
| IF P(t-5) is A18 AND P(t-4) is A17 AND P(t-3) is A17 AND P(t-2) is A16 AND P(t-1) is A16 THEN P(t) is A16 | 35 |
| IF P(t-5) is A19 AND P(t-4) is A19 AND P(t-3) is A19 AND P(t-2) is A18 AND P(t-1) is A18 THEN P(t) is A18 | 34 |
| IF P(t-5) is A20 AND P(t-4) is A19 AND P(t-3) is A19 AND P(t-2) is A18 AND P(t-1) is A18 THEN P(t) is A18 | 33 |
| IF P(t-5) is A16 AND P(t-4) is A16 AND P(t-3) is A16 AND P(t-2) is A15 AND P(t-1) is A14 THEN P(t) is A13 | 32 |
| IF P(t-5) is A17 AND P(t-4) is A17 AND P(t-3) is A16 AND P(t-2) is A16 AND P(t-1) is A16 THEN P(t) is A16 | 32 |
| IF P(t-5) is A19 AND P(t-4) is A19 AND P(t-3) is A18 AND P(t-2) is A18 AND P(t-1) is A17 THEN P(t) is A17 | 32 |
| IF P(t-5) is A18 AND P(t-4) is A18 AND P(t-3) is A17 AND P(t-2) is A17 AND P(t-1) is A16 THEN P(t) is A16 | 31 |
| IF P(t-5) is A19 AND P(t-4) is A19 AND P(t-3) is A19 AND P(t-2) is A19 AND P(t-1) is A18 THEN P(t) is A18 | 30 |
| IF P(t-5) is A12 AND P(t-4) is A11 AND P(t-3) is A9 AND P(t-2) is A7 AND P(t-1) is A6 THEN P(t) is A5 | 29 |
| IF P(t-5) is A18 AND P(t-4) is A18 AND P(t-3) is A18 AND P(t-2) is A17 AND P(t-1) is A17 THEN P(t) is A17 | 29 |
| IF P(t-5) is A12 AND P(t-4) is A10 AND P(t-3) is A9 AND P(t-2) is A7 AND P(t-1) is A7 THEN P(t) is A6 | 28 |
| IF P(t-5) is A18 AND P(t-4) is A18 AND P(t-3) is A18 AND P(t-2) is A18 AND P(t-1) is A17 THEN P(t) is A17 | 28 |

**Daily — 15 most frequent rules** (548 IF-THEN rules in total; the complete list is in `results/rules_best_daily.csv`)

| IF–THEN rule | Times seen in training |
| --- | ---: |
| IF P(t-10) is A3 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A2 AND P(t-6) is A1 AND P(t-5) is A3 AND P(t-4) is A3 AND P(t-3) is A3 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A2 | 35 |
| IF P(t-10) is A3 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A3 AND P(t-6) is A2 AND P(t-5) is A1 AND P(t-4) is A3 AND P(t-3) is A3 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A3 | 34 |
| IF P(t-10) is A3 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A3 AND P(t-6) is A3 AND P(t-5) is A2 AND P(t-4) is A1 AND P(t-3) is A3 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A3 | 31 |
| IF P(t-10) is A1 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A3 AND P(t-6) is A3 AND P(t-5) is A3 AND P(t-4) is A2 AND P(t-3) is A1 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A3 | 28 |
| IF P(t-10) is A2 AND P(t-9) is A1 AND P(t-8) is A3 AND P(t-7) is A3 AND P(t-6) is A3 AND P(t-5) is A3 AND P(t-4) is A3 AND P(t-3) is A2 AND P(t-2) is A1 AND P(t-1) is A3 THEN P(t) is A3 | 28 |
| IF P(t-10) is A3 AND P(t-9) is A2 AND P(t-8) is A1 AND P(t-7) is A3 AND P(t-6) is A3 AND P(t-5) is A3 AND P(t-4) is A3 AND P(t-3) is A3 AND P(t-2) is A2 AND P(t-1) is A1 THEN P(t) is A3 | 28 |
| IF P(t-10) is A3 AND P(t-9) is A3 AND P(t-8) is A2 AND P(t-7) is A1 AND P(t-6) is A3 AND P(t-5) is A3 AND P(t-4) is A3 AND P(t-3) is A3 AND P(t-2) is A3 AND P(t-1) is A2 THEN P(t) is A1 | 28 |
| IF P(t-10) is A3 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A2 AND P(t-6) is A2 AND P(t-5) is A3 AND P(t-4) is A3 AND P(t-3) is A3 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A2 | 16 |
| IF P(t-10) is A3 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A3 AND P(t-6) is A2 AND P(t-5) is A2 AND P(t-4) is A3 AND P(t-3) is A3 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A3 | 16 |
| IF P(t-10) is A3 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A3 AND P(t-6) is A3 AND P(t-5) is A2 AND P(t-4) is A2 AND P(t-3) is A3 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A3 | 15 |
| IF P(t-10) is A4 AND P(t-9) is A4 AND P(t-8) is A4 AND P(t-7) is A4 AND P(t-6) is A3 AND P(t-5) is A3 AND P(t-4) is A4 AND P(t-3) is A4 AND P(t-2) is A4 AND P(t-1) is A4 THEN P(t) is A4 | 15 |
| IF P(t-10) is A4 AND P(t-9) is A4 AND P(t-8) is A4 AND P(t-7) is A4 AND P(t-6) is A4 AND P(t-5) is A3 AND P(t-4) is A3 AND P(t-3) is A4 AND P(t-2) is A4 AND P(t-1) is A4 THEN P(t) is A4 | 14 |
| IF P(t-10) is A4 AND P(t-9) is A4 AND P(t-8) is A4 AND P(t-7) is A3 AND P(t-6) is A3 AND P(t-5) is A4 AND P(t-4) is A4 AND P(t-3) is A4 AND P(t-2) is A4 AND P(t-1) is A4 THEN P(t) is A3 | 13 |
| IF P(t-10) is A4 AND P(t-9) is A3 AND P(t-8) is A3 AND P(t-7) is A4 AND P(t-6) is A4 AND P(t-5) is A4 AND P(t-4) is A4 AND P(t-3) is A4 AND P(t-2) is A3 AND P(t-1) is A3 THEN P(t) is A4 | 12 |
| IF P(t-10) is A3 AND P(t-9) is A2 AND P(t-8) is A2 AND P(t-7) is A3 AND P(t-6) is A3 AND P(t-5) is A3 AND P(t-4) is A3 AND P(t-3) is A3 AND P(t-2) is A2 AND P(t-1) is A2 THEN P(t) is A3 | 11 |

## Appendix C — Membership functions for each resolution

![Figure C1. Hourly membership functions — best scratch model (k=5, n=30, triangular, equal width) with the training histogram.](../results/figures/mf_hourly.png)

*Figure C1. Hourly membership functions — best scratch model (k=5, n=30, triangular, equal width) with the training histogram.*

**Hourly partitions (best scratch model, n=30)**

| Set | Centre (MW) | Set | Centre (MW) |
| --- | ---: | --- | ---: |
| A1 | 4,196.0 | A16 | 7,613.4 |
| A2 | 4,423.8 | A17 | 7,841.2 |
| A3 | 4,651.7 | A18 | 8,069.1 |
| A4 | 4,879.5 | A19 | 8,296.9 |
| A5 | 5,107.3 | A20 | 8,524.7 |
| A6 | 5,335.1 | A21 | 8,752.5 |
| A7 | 5,563.0 | A22 | 8,980.4 |
| A8 | 5,790.8 | A23 | 9,208.2 |
| A9 | 6,018.6 | A24 | 9,436.0 |
| A10 | 6,246.4 | A25 | 9,663.9 |
| A11 | 6,474.3 | A26 | 9,891.7 |
| A12 | 6,702.1 | A27 | 10,119.5 |
| A13 | 6,929.9 | A28 | 10,347.3 |
| A14 | 7,157.8 | A29 | 10,575.2 |
| A15 | 7,385.6 | A30 | 10,803.0 |

![Figure C2. Daily membership functions — best scratch model (k=10, n=5, triangular, equal width) with the training histogram.](../results/figures/mf_daily.png)

*Figure C2. Daily membership functions — best scratch model (k=10, n=5, triangular, equal width) with the training histogram.*

**Daily partitions (best scratch model, n=5)**

| Set | Centre (MW) | Set | Centre (MW) |
| --- | ---: | --- | ---: |
| A1 | 5,114.5 | A4 | 8,401.6 |
| A2 | 6,210.2 | A5 | 9,497.2 |
| A3 | 7,305.9 |  |  |

---

*All numbers in this report are generated by `fts_project/report.py` from the CSV files in `results/`.
Re-run `scripts/run_experiments.py`, `fts_project.plotting`, and `fts_project.report` to reproduce them.*
