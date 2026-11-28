# Project Plan — CMPE 255 Part 1

> **Scope:** Part 1 only. Two datasets (one tabular, one time series), each taken through the
> full pipeline: EDA → cleaning → feature engineering/selection → clustering → modeling + AutoViML → evaluation.
>
> **Rule for this document:** anything marked *(verify in EDA)* is a **hypothesis to test**, not a
> finding. Every number in the final notebooks and report must come from code run on the actual data.

---

## 0. Facts already verified (from loading the raw files)

| | Airbnb NYC 2019 | PJME Hourly |
|---|---|---|
| File | `data/raw/airbnb/AB_NYC_2019.csv` | `data/raw/energy/PJME_hourly.csv` |
| Shape | 48,895 rows × 16 columns | 145,366 rows × 2 columns |
| Columns | `id, name, host_id, host_name, neighbourhood_group, neighbourhood, latitude, longitude, room_type, price, minimum_nights, number_of_reviews, last_review, reviews_per_month, calculated_host_listings_count, availability_365` | `Datetime` (text, parsed to datetime), `PJME_MW` (float) |

Everything else (missing counts, ranges, distributions, duplicates, outliers) is computed in the notebooks.

---

## 1. Global conventions

| Topic | Decision | Why |
|---|---|---|
| Notebook layout | 5 notebooks per dataset, numbered in execution order | Each notebook maps to one assignment requirement, which keeps presentation sections short. |
| Handoff between notebooks | Parquet files in `data/processed/` | Keeps dtypes (datetimes, categories) intact, unlike CSV. |
| Shared code | `src/config.py` (paths, seed) and `src/utils.py` (plot style, save helpers, metrics) | One definition of paths and metrics, so models are compared the same way. |
| Randomness | `RANDOM_STATE = 42` everywhere | Reproducible splits, clustering and models. |
| Leakage control | Anything *learned from data* (imputer medians, scalers, encoders, caps, feature selection, cluster centroids) is fit on **training data only**, inside scikit-learn `Pipeline`s where possible | Test scores must reflect unseen data. |
| Figures | Saved with `save_fig()` to `reports/figures/<dataset>/NN_name.png` | Ready to drop into slides and the README. |
| Tables | Saved with `save_table()` to `reports/tables/<dataset>/` | Model comparison tables come from code, not typed by hand. |
| Markdown | Every code cell is preceded by a "what & why" cell and followed (where relevant) by an "observations" cell written **after** seeing the output | Required by the assignment and useful for the presentation. |

### Notebook skeleton (both datasets)

| # | Notebook | Input | Output |
|---|---|---|---|
| 01 | `01_<ds>_eda.ipynb` — EDA on **raw** data, before any cleaning | raw CSV | figures, summary tables |
| 02 | `02_<ds>_cleaning_preprocessing.ipynb` — missing values, duplicates, outliers/anomalies | raw CSV | `<ds>_clean.parquet` |
| 03 | `03_<ds>_feature_engineering_selection.ipynb` | clean parquet | `<ds>_features.parquet`, selected-feature list |
| 04 | `04_<ds>_clustering.ipynb` | features parquet | cluster labels + profiles |
| 05 | `05_<ds>_modeling_automl.ipynb` — baselines, multiple model configs, AutoViML, comparison | features parquet | model comparison table, final figures |

---

## 2. Dataset A — NYC Airbnb 2019 (tabular)

### 2.1 Problem definition
- **Task:** supervised **regression**: predict nightly `price` from listing attributes.
- **Target transform:** model `log1p(price)` if EDA confirms strong right skew *(verify in EDA)*. Report metrics in both log space and dollars (via `expm1`).
- **Secondary (unsupervised):** segment listings with clustering.

### 2.2 EDA, before cleaning (Notebook 01)
1. Schema: `info()`, dtypes, cardinality of each categorical column (`nunique`).
2. Descriptive statistics for numeric columns; value counts for `neighbourhood_group` and `room_type`.
3. Missing-value table and missingness heatmap/bar chart; check whether `last_review` / `reviews_per_month` are missing exactly when `number_of_reviews == 0` *(verify in EDA)*.
4. Target analysis: histogram and box plot of `price` (raw and log), count of `price == 0`, upper-tail quantiles (99th, 99.9th).
5. Univariate distributions: `minimum_nights`, `number_of_reviews`, `reviews_per_month`, `availability_365`, `calculated_host_listings_count`.
6. Bivariate: price by borough and by room type (box/violin on log scale); price vs. numeric features; Spearman correlation heatmap.
7. Geography: latitude/longitude scatter colored by borough and by log price.
8. Host analysis: distribution of listings per host (multi-listing hosts).
9. Duplicates: exact duplicate rows, duplicate `id`, and near-duplicates (same host + same coordinates + same attributes).
10. Written interpretation after every figure.

### 2.3 Cleaning & preprocessing (Notebook 02)
| Issue | Planned treatment | Justification |
|---|---|---|
| `reviews_per_month` missing | Fill with 0 **if** missing only where `number_of_reviews == 0` | A missing value here means "no reviews", so 0 is the true value. A mean fill would invent reviews. |
| `last_review` missing | Do not impute a date. Engineer `days_since_last_review` plus a `has_reviews` flag | A fake date would be misleading. The flag keeps the information that the listing has no reviews. |
| `name`, `host_name` missing | Fill with `"unknown"` / empty string; `host_name` is dropped from modeling anyway | Text identifiers carry little predictive signal and could raise privacy concerns. |
| Duplicates | Drop exact duplicates / duplicate `id`s if found; report count | One row per listing. |
| `price == 0` | Remove *(verify count)* | A price of $0 is not a valid nightly rate and is most likely a data-entry error. |
| Extreme `price` | Compare (a) removing values above a high train-set quantile vs. (b) keeping them and relying on the log target. Pick one using validation results | We have no ground truth for which listings are errors. Comparing both shows the trade-off with evidence. |
| Extreme `minimum_nights` | Cap at a domain-based value (e.g. 365) or a train-set quantile | Values above one year are implausible for short-term rentals. |
| Outlier detection methods | IQR rule, z-score on log scale, and **Isolation Forest** (multivariate) | Univariate rules miss unusual feature combinations; IsolationForest catches those. |
| Train/test split | **Updated:** no split in notebook 02. Notebook 03 creates one **host-grouped split** (`GroupShuffleSplit` on `host_id`, seed 42), which all later notebooks reuse. Data-dependent transformations are fitted on its training part only | Multi-listing hosts have near-identical listings, and a random split can put the same host in both train and test. |
| Encoding / scaling | `OneHotEncoder` for `neighbourhood_group`, `room_type`; target/frequency encoding or grouping for high-cardinality `neighbourhood`; `StandardScaler` for linear models only | Tree models do not need scaling. Linear models do. Hundreds of neighbourhood dummies would be sparse and noisy. |

### 2.4 Feature engineering & selection (Notebook 03)
**Engineered features (candidates):**
- ~~`days_since_last_review`~~ **not created**: the Kaggle documentation states only the year (2019), not an observation date. Replaced by `last_review_year` and `reviewed_in_2019` (NB03 §3.1), alongside `has_reviews`
- `distance_to_midtown_km` / `distance_to_downtown_km` (haversine from fixed landmarks such as Times Square)
- `log_minimum_nights`, `log_number_of_reviews`
- `is_multi_listing_host` (from `calculated_host_listings_count`)
- `availability_category` (e.g. 0 / low / high / always available)
- `name_length`, keyword flags in `name` (e.g. "luxury", "studio", "cozy") — simple, explainable text features
- neighbourhood frequency / target encoding (fit on train only)

**Feature selection (compare several methods):**
1. Drop identifiers / leakage: `id`, `host_id`, `host_name`, raw `name`, raw `last_review`.
2. Low-variance filter.
3. Correlation filter (drop one of each pair with |ρ| > 0.9).
4. Mutual information with the target.
5. L1 (Lasso) coefficients.
6. Tree-based importance + **permutation importance** on validation data.
7. Compare to the features AutoViML keeps (SULOV + recursive XGBoost).

Final selected set = features that are consistently useful across methods, justified in Markdown.

### 2.5 Clustering (Notebook 04)
- **K-Means** on scaled numeric features (location, room type, availability, reviews, minimum nights, host size). **Updated: price is NOT a clustering input** (price is the outcome). Choose *k* with elbow (inertia) + silhouette score. *Done in NB04: K = 3; NB04 also covers anomaly detection (IQR, robust Z, Isolation Forest) and creates the all-rows / anomaly-excluded training variants. DBSCAN and agglomerative clustering were not carried out.*
- **DBSCAN** on latitude/longitude (haversine) to find geographic density hotspots and noise points.
- **Agglomerative clustering** (Ward) on a sample, with a dendrogram, as a comparison.
- Visualize: clusters on the NYC lat/lon map, PCA 2-D projection, cluster profile table (mean/median per feature), price by cluster.
- Interpret each cluster in plain language.
- Optional: test whether the cluster label adds predictive value as a feature (clusterer fit on train only).

### 2.6 Modeling & evaluation (Notebook 05)
**Metrics:** RMSE, MAE, R² on `log1p(price)`; MAE and median absolute error in **dollars** (more interpretable). MAPE is not used because prices near 0 make it unstable.

| ID | Configuration | Purpose |
|---|---|---|
| A0 | Predict training median | Lowest bar every model must beat |
| A1 | Median by `neighbourhood_group × room_type` | Strong "common-sense" baseline |
| A2 | Linear Regression (one-hot + scaled) | Interpretable linear model |
| A3 | Ridge (alpha tuned by CV) | Regularized linear model |
| A4 | Lasso (alpha tuned by CV) | Linear model with built-in feature selection |
| A5 | Random Forest, default vs. tuned | Non-linear bagging ensemble |
| A6 | XGBoost / LightGBM, default vs. tuned (`RandomizedSearchCV`, 5-fold) | Gradient boosting |
| A7 | Best model: all features vs. selected features | Measures the effect of feature selection |
| A8 | Best model: outliers removed vs. kept | Measures the effect of outlier handling |
| A9 | **AutoViML** (same train/test split) | AutoML comparison |

Deliverables: comparison table (CV mean ± std and test score), predicted vs. actual plot, residual plot, feature importance / SHAP summary for the best model, written discussion.

**As executed (NB05, `05_airbnb_automl_modeling.ipynb`):**
- **Models:** median, mean and group-median (borough × room type) baselines; Ridge; Random Forest; Extra Trees; XGBoost.
  - Each was tuned once on a single host-grouped validation split of the training data.
  - 5-fold GroupKFold CV was run once, for the main setting only.
- **Experiments:** training variants A (all 39,140) vs. B (anomaly-excluded, 39,107); base features vs. base + cluster label. All are scored on the same 9,744 test listings.
- **AutoViML:** one configuration, `Boosting_Flag='CatBoost'` with `feature_reduction=True`. It was chosen from a preliminary exploration on AutoViML's own held-out validation score and runtime.
- **Documented environment problems:**
  - AutoViML's XGBoost option fails with XGBoost 1.7.6 (it hard-codes `updater='grow_colmaker'` alongside `tree_method='hist'`).
  - LightGBM 4.7.0 crashes (native access violation), so XGBoost is used as the boosting model.
- **Result:** XGBoost (train A, base features) test RMSE 0.4260 (log), R² 0.630, MAE $55.60. CV picks the same model. AutoViML CatBoost: 0.4331. Neither the anomaly exclusion nor the cluster label changed test RMSE by more than 0.001.

---

## 3. Dataset B — PJM East Hourly Energy Consumption (time series)

### 3.1 Problem definition
- **Task:** **day-ahead hourly load forecasting**: predict `PJME_MW` at hour *t* using only information available at least 24 hours earlier.
- **Consequence:** every lag/rolling feature uses lag ≥ 24 h, so the model never sees the hour it is forecasting or the 23 hours before it.
- **Secondary (unsupervised):** cluster **daily 24-hour load profiles** to discover typical day types.

### 3.2 EDA, before cleaning (Notebook 01)
1. Parse `Datetime`; check whether the file is sorted *(verify, since the Kaggle file may not be in time order)*.
2. Date range, expected vs. actual number of hourly timestamps.
3. **Missing timestamps** (gaps in the hourly index) and **duplicate timestamps**. Check whether they line up with daylight-saving-time changes *(verify in EDA)*.
4. Full-series line plot; one-week and one-month zoomed plots.
5. Distribution of load (histogram, box plot).
6. Seasonality: average load by hour of day, day of week, month; hour × day-of-week heatmap; hour × month heatmap.
7. Yearly trend (annual mean load).
8. Seasonal decomposition (STL) on daily-resampled data.
9. Autocorrelation (ACF/PACF) showing daily (24 h) and weekly (168 h) cycles.
10. Holiday effect: load on US federal holidays vs. normal days.
11. Visual check for spikes/drops that look like anomalies.

### 3.3 Cleaning & preprocessing (Notebook 02)
| Issue | Planned treatment | Justification |
|---|---|---|
| Unsorted rows | Sort by `Datetime`, set as index | Lag features and splits require time order. |
| Duplicate timestamps | Investigate values. If the values differ (e.g. DST fall-back hour), **average** them; if identical, drop extras | Keeps one value per hour without throwing away a real measurement. |
| Missing hours | Reindex to a complete hourly range, then fill short gaps with **time-based linear interpolation**; report the count and longest gap | Load changes smoothly hour to hour, so interpolation is reasonable. A mean fill would ignore the daily cycle. |
| Anomalies | Detect with (a) rolling median ± k·MAD, (b) STL residual z-score, (c) IQR within each hour-of-day group. Compare the flagged points visually | Global IQR flags normal summer peaks as outliers. Detection has to account for seasonality. |
| Anomaly treatment | Replace confirmed sensor-type anomalies (sudden drops that do not fit their neighbours) with interpolated values **in the training period only**. Keep genuine extreme-weather peaks | Real peaks are exactly what a forecaster must learn. Altering the test period would inflate scores. |
| Chronological split | Train / validation / test by time (e.g. final ~12 months = test, previous ~12 months = validation). Exact cut dates are chosen after EDA confirms the range | A random split leaks future information. |
| Cross-validation | `TimeSeriesSplit` (expanding window) on training data | Respects time order inside CV. |

**As executed (Energy NB01, `01_energy_eda_cleaning.ipynb`, which merges the planned EDA and cleaning notebooks):**
- **File and timestamps:** the raw file is unsorted (day-blocks 01:00 → 00:00) and uses hour-ending, local-time labels.
- **Duplicates:** 4 fall-back timestamps (2014–2017) were recorded twice; each pair was averaged.
- **Missing hours:** 30 single hours were absent (17 nonexistent spring-forward hours, 12 unrecorded fall-back hours in 2002–2013, and 1 genuine gap on 2010-12-10 00:00). They were linearly interpolated and flagged `is_imputed`.
- **Load values:** none were missing or invalid.
- **Anomalies:**
  - The plan's three detectors were simplified to two: (A) a neighbour-residual spike detector with robust z, and (B) a month × hour × weekday/weekend IQR fence. Thresholds come from training data only.
  - 2 confirmed spikes (both in 2002, training) were replaced by the average of their neighbours.
  - 390 high and 56 low seasonal-context extremes (heat waves, Hurricane Sandy, holidays) were kept and flagged.
- **Split:** test = the last 8,760 h (2017-08-03 01:00 → 2018-08-03 00:00); validation = the 8,760 h before it (from 2016-08-03 01:00); train = 127,872 h (2002 → 2016-08-03 00:00).
- **Horizon:** unchanged (24 h, lags ≥ 24 h).
- **Output:** `data/processed/energy_clean.parquet` (145,392 × 24) and `models/energy_clean_config.json`.

### 3.4 Feature engineering & selection (Notebook 03)
**Engineered features (candidates):**
- Calendar: `hour`, `dayofweek`, `month`, `quarter`, `dayofyear`, `weekofyear`, `year`, `is_weekend`
- Holidays: `is_holiday` (pandas `USFederalHolidayCalendar`), `is_day_before/after_holiday`
- Cyclical encodings: `sin/cos(hour)`, `sin/cos(dayofweek)`, `sin/cos(dayofyear)` (so 23:00 is next to 00:00)
- Lag features (≥ 24 h): `lag_24`, `lag_48`, `lag_168` (same hour last week), `lag_336`
- Rolling statistics on the 24-h-shifted series: rolling mean/std/min/max over 24 h and 168 h
- Rows whose lags cannot be computed (the first ~2 weeks) are dropped, and the count is reported.

**Feature selection:**
1. Correlation with target + redundancy check among lags.
2. Mutual information.
3. Tree importance + permutation importance on the validation period.
4. Ablation: calendar-only vs. calendar + lags vs. selected set.
5. Compare to AutoViML's selected features.

### 3.5 Clustering (Notebook 04)
- Reshape the series into one row per day × 24 hourly columns.
- Normalize each day (divide by its daily mean) so clustering groups days by **shape**, not level. Also try the un-normalized version and compare.
- **K-Means**, choosing *k* with elbow + silhouette. **Agglomerative** clustering as a comparison.
- Visualize: centroid load curves per cluster, cluster membership by month and weekday (heatmap), PCA 2-D projection, calendar plot of cluster labels.
- Interpret clusters (e.g. weekday-summer, weekend, winter double-peak; to be confirmed by the data).
- Optional: use the day-type cluster as a feature (fit on training days only).

### 3.6 Modeling & evaluation (Notebook 05)
**Metrics:** MAE (MW), RMSE (MW), **MAPE (%)** (load is far from zero, so MAPE is well defined), R². Plus a plot of error by hour of day and by month.

| ID | Configuration | Purpose |
|---|---|---|
| E0 | Seasonal naive: value 24 h earlier | Baseline: "tomorrow looks like today" |
| E1 | Seasonal naive: value 168 h earlier | Baseline: "same hour last week" |
| E2 | Linear Regression, calendar features only | Simple model |
| E3 | Ridge, calendar + lag + rolling features | Regularized linear model with history |
| E4 | Random Forest, calendar + lags | Non-linear bagging |
| E5 | XGBoost, calendar-only vs. calendar + lags | Measures the value of lag features |
| E6 | LightGBM tuned with `TimeSeriesSplit` + `RandomizedSearchCV` | Best-effort gradient boosting |
| E7 | Best model on selected features vs. all features | Effect of feature selection |
| E8 | Best model trained on anomaly-treated vs. untreated data | Effect of anomaly treatment |
| E9 | **AutoViML** on the same engineered features and chronological split | AutoML comparison |

**AutoViML caveat for time series:** AutoViML is a general tabular AutoML tool and has no notion of time order. We give it the chronological train/test split and pre-built lag features, and in the write-up we note that its internal validation may not respect time order.

Deliverables: comparison table, actual vs. predicted plot for a sample test week and month, residual distribution, error by hour/month, feature importance for the best model, written discussion.

---

## 4. AutoViML usage notes (both datasets)
- Installed version: `autoviml==0.2.2` with `pandas==2.2.3`. **pandas 3.x breaks it** (verified).
- AutoViML writes output files into a folder named after the target in the **current working directory**. Notebooks will `os.chdir` into `reports/autoviml/<dataset>/` before calling it (that folder is git-ignored) and change back afterwards.
- CatBoost (used inside AutoViML) creates a `catboost_info/` folder, which is also git-ignored.
- Its predictions on our test set are scored with **our own** `regression_metrics()`, so AutoViML is compared to the manual models on equal terms.

## 5. Suggested order of work
1. Airbnb 01 → 02 → 03 → 04 → 05
2. Energy 01 → 02 → 03 → 04 → 05
3. Fill in the README results section from the saved tables
4. Prepare slides from `reports/figures/`, record the presentation (`videos/`, not committed)

## 6. Risks & mitigations
| Risk | Mitigation |
|---|---|
| AutoViML is slow on 145k hourly rows | Turn off hyperparameter search initially; if needed, train on a recent multi-year window and document it |
| Silhouette score is slow on 49k rows | Compute it on a fixed random sample (`random_state=42`) |
| Price outliers dominate RMSE | Log target, plus a reported dollar-scale MAE/median AE |
| Over-optimistic energy scores from leakage | Lags ≥ 24 h, rolling windows on the shifted series, chronological split, no shuffling |
