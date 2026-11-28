# CMPE 255 — Data Mining & Machine Learning — Part 1

End-to-end data science pipelines on two real-world datasets: one **tabular** (NYC Airbnb 2019)
and one **time series** (PJM East hourly energy load). Each pipeline covers EDA, cleaning,
outlier/anomaly handling, feature engineering and selection, clustering, manual model comparison,
and AutoML with **AutoViML**.

> **Status:** **Part 1 complete.** Airbnb notebooks 01–05 and energy notebooks 01–03 have been executed
> (EDA, cleaning, feature engineering/selection, clustering & anomaly detection, AutoViML & model comparison).
> Every number below comes **from the executed notebooks**.

---

YOUTUBE LINKS:
Part 1 of first one: https://youtu.be/wIj6khOoX94
Part 2 of first one: https://youtu.be/1-9O898RJwU
Second dataset:      https://youtu.be/VL89q2k6CtM
## 1. Datasets

| | Tabular | Time series |
|---|---|---|
| Name | New York City Airbnb Open Data (2019) | Hourly Energy Consumption — PJM East (PJME) |
| Source | [Kaggle: dgomonov/new-york-city-airbnb-open-data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) | [Kaggle: robikscube/hourly-energy-consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) |
| File | `data/raw/airbnb/AB_NYC_2019.csv` | `data/raw/energy/PJME_hourly.csv` |
| Shape | 48,895 × 16 | 145,366 × 2 |
| Task | Regression: predict nightly `price` | Day-ahead hourly load forecasting (`PJME_MW`) |
| Clustering | Listing segments (K-Means, price excluded) + anomaly detection (IQR, robust Z, Isolation Forest) | Daily load-profile "day types" (K-Means, Agglomerative) |

Raw data is **not** committed. See [`data/README.md`](data/README.md) for download instructions.

## 2. Repository structure

```
CMPE255-Part1/
├── README.md                  ← this file
├── requirements.txt           ← pinned top-level dependencies
├── requirements-lock.txt      ← full pip freeze of the working environment
├── .gitignore                 ← excludes data, models, venv, AutoViML output, videos
├── data/
│   ├── README.md              ← where to download the raw files
│   ├── raw/                   ← original Kaggle CSVs (git-ignored)
│   │   ├── airbnb/
│   │   └── energy/
│   └── processed/             ← Parquet outputs of the notebooks (git-ignored)
├── docs/
│   ├── project_plan.md        ← detailed plan & decisions for both datasets
│   └── artifacts_checklist.md ← every planned figure/table, ticked when generated
├── notebooks/
│   ├── airbnb/                ← 01_eda … 05_modeling_automl
│   └── energy/                ← 01_eda … 05_modeling_automl
├── src/
│   ├── config.py              ← paths, random seed
│   └── utils.py               ← plot style, save_fig/save_table, missing_report, metrics
├── reports/
│   ├── figures/{airbnb,energy}/
│   ├── tables/{airbnb,energy}/
│   └── autoviml/              ← AutoViML working output (git-ignored)
├── models/                    ← saved models (git-ignored)
└── videos/                    ← presentation recording (git-ignored)
```

## 3. Setup

```bash
# Python 3.12
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m ipykernel install --user --name cmpe255-part1 --display-name "CMPE255 Part1 (.venv)"
jupyter lab
```

> **Version note:** `pandas` is pinned to 2.2.3 because AutoViML 0.2.2 fails under pandas 3.x.
> AutoViML also requires `numpy<2`, `scikit-learn<=1.5.2`, `xgboost<=1.7.6`, `scipy==1.11.4`.
>
> **Known environment issues** (documented in Airbnb notebook 05):
> - AutoViML's `Boosting_Flag=True` (XGBoost) option fails with XGBoost 1.7.6.
> - The installed LightGBM 4.7.0 crashes with a native access violation. It stays installed only because AutoViML depends on it; the notebooks use XGBoost directly instead.

## 4. How to run

Run the notebooks **in order** within each dataset folder. Each notebook writes the input for the next one to `data/processed/`.

| # | Airbnb | Energy | Covers (Airbnb column) |
|---|---|---|---|
| 01 | `01_airbnb_eda.ipynb` | `01_energy_eda_cleaning.ipynb` (EDA + cleaning + preprocessing, chronological split) | EDA on raw data, before cleaning |
| 02 | `02_airbnb_data_cleaning.ipynb` | `02_energy_features_clustering.ipynb` (features, K-Means, Isolation Forest, selection) | Missing values, duplicates, validity checks, outliers/anomalies (flags, no split) |
| 03 | `03_airbnb_feature_engineering_selection.ipynb` | `03_energy_automl_modeling.ipynb` (baseline, Ridge, RF, XGBoost, AutoViML, evaluation) | Feature engineering & selection |
| 04 | `04_airbnb_clustering_anomaly_detection.ipynb` | — | Clustering, anomaly detection & treatment (training variants) |
| 05 | `05_airbnb_automl_modeling.ipynb` | — | Baselines + tuned models, AutoViML, training strategies, evaluation, final model |

The energy pipeline is compressed into three notebooks: 01 = EDA + cleaning + split, 02 = features + clustering + anomalies + selection, 03 = modeling.

Notebooks import shared code with:
```python
import sys; from pathlib import Path
sys.path.append(str(Path.cwd().resolve().parents[1]))   # project root
from src.config import AIRBNB_RAW, RANDOM_STATE
from src.utils import set_plot_style, save_fig, regression_metrics
```

## 5. Methodology summary
*(Full detail and the reasoning for each decision: [`docs/project_plan.md`](docs/project_plan.md))*

### 5.1 Airbnb
- **EDA (NB01):** 48,895 listings × 16 columns. Price is extremely right-skewed (skewness 19.12; median $106, max $10,000), so the model target is `log1p(price)` (skewness 0.55). `last_review` / `reviews_per_month` are missing for exactly the 10,052 never-reviewed listings. Room type and location drive price (median $160 entire home vs. $70 private room; Manhattan $150 vs. Bronx $65).
- **Cleaning (NB02):** `reviews_per_month` filled with 0 (structural), review dates not invented (`has_reviews` added), the 11 $0 listings removed (48,884 rows kept), and `minimum_nights` capped at 365 in a new column. No listing was removed for being expensive; outliers are flagged instead.
- **Feature engineering / selection (NB03):** host-grouped split (39,140 train / 9,744 test, 0 shared hosts). 24 row-wise engineered features (log counts, distance to Times Square, title keywords, availability indicators). No `days_since_last_review`, because the documentation gives no observation date. Preprocessing is fitted on train only. 22 of 32 candidates were selected by variance, Spearman redundancy, mutual information and permutation importance (training data only). 11/11 leakage checks pass.
- **Clustering & anomalies (NB04):** K-Means on non-price features, **K = 3** (silhouette 0.241). Segments: Active short-stay (36.7%), Dormant/occasional (54.2%), Long-stay commercial (9.2%). Feature-space anomalies: IQR 15.4%, robust Z 24.2%, Isolation Forest 1.0% of training listings. All are kept as legitimate segments. Price diagnostics: 33 training rows with invalid prices (5 placeholder $9,999/$10,000 and 28 never-reviewed rooms at ≥ $1,000) are excluded in an **anomaly-excluded training variant** (39,107 rows). The test set is never filtered.
- **Modeling (NB05):**
  - **Target:** `log1p(price)`.
  - **Models:** three baselines and four tuned models (Ridge, Random Forest, Extra Trees, XGBoost). Each was tuned once on a host-grouped validation split of the training data, with 5-fold GroupKFold CV for the main setting.
  - **AutoViML:** one configuration (CatBoost with feature reduction).
  - **Comparisons:** all vs. anomaly-excluded training rows, and with vs. without the cluster label.
  - **Scoring:** every model on the same 9,744 untouched test listings.

### 5.2 Energy
- **EDA:**
  - Strong daily, weekly and annual seasonality: summer peak at 17:00; winter morning and evening peaks; weekends 9–11% lower.
  - Weak trend: the 365-day mean stays between 30.3k and 33.7k MW.
  - Major holidays are 10–15% lower than the same weekday ±1 week.
  - Training ACF: lag 24 h = 0.892, lag 168 h = 0.791.
- **Cleaning:**
  - Sorted the file.
  - Averaged 4 duplicated DST fall-back hours.
  - Interpolated 30 missing single hours (29 DST-related), all flagged.
  - Replaced 2 confirmed one-hour spikes, in training only.
  - Kept real extremes (heat waves, Hurricane Sandy, holidays) and flagged them.
  - Removed 0 rows.
  - Chronological split: train 2002 → Aug 2016, validation and test one year each.
  - Horizon: day-ahead (24 h).
- **Feature engineering / selection:**
  - 19 features: calendar (6), cyclical sin/cos (6), lags 24/48/168/336 h, and rolling mean/std on the 24-h-shifted series.
  - Leakage-tested: corrupting hours t−23…t and all later hours leaves every feature at t unchanged.
  - 14 features selected by permutation importance (≥ 1% RMSE) on the last training year. `lag_24` dominates, followed by `lag_168`, `hour`, `day_of_week` and `roll_mean_24`.
- **Clustering:**
  - K-Means on per-day-normalised 24-h profiles, fitted on training days; K = 4 (silhouette 0.327, the best for K ≥ 3).
  - Four day types: winter double-peak, summer afternoon-peak, spring/autumn weekday plateau, weekend/holiday.
- **Anomalies:**
  - Isolation Forest on daily profiles flagged 54 training days, all legitimate (heat waves, cold snaps, Hurricane Sandy).
  - Only the 2 confirmed one-hour recording errors are removed, and only from training variant B. Validation and test are untouched.
- **Modeling:**
  - Persistence baseline (lag 24 h), Ridge, Random Forest, XGBoost and AutoViML (one CatBoost configuration), all with fixed settings and trained once on 2002–Aug 2016.
  - The best model is chosen on the validation year (Aug 2016–Aug 2017) and the test year (Aug 2017–Aug 2018) is scored once.
  - Imputed hours are excluded from all metrics.

## 6. Results
*(Copied from `reports/tables/airbnb/05_model_ranking.csv`, produced by the executed notebook.)*

### 6.1 Airbnb — model comparison (test set: 9,744 listings, never used for training or tuning)
Trained on all 39,140 training listings, base features (22 selected):

| Rank | Model | RMSE (log) | MAE (log) | R² (log) | MAE ($) | Median AE ($) | RMSE ($) | R² ($) | 5-fold CV RMSE (log) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **XGBoost** | **0.4260** | 0.2987 | **0.6297** | **55.60** | **22.55** | 201.85 | 0.1725 | 0.4242 |
| 2 | Random Forest | 0.4299 | 0.3018 | 0.6229 | 55.96 | 22.92 | 202.99 | 0.1631 | 0.4300 |
| 3 | AutoViML (CatBoost) | 0.4331 | 0.3044 | 0.6174 | 56.46 | 23.11 | 201.74 | 0.1733 | n/a |
| 4 | AutoViML ensemble | 0.4332 | 0.3035 | 0.6171 | 56.17 | 22.99 | 203.84 | 0.1560 | n/a |
| 5 | Extra Trees | 0.4341 | 0.3047 | 0.6156 | 56.48 | 23.28 | 203.14 | 0.1618 | 0.4339 |
| 6 | Ridge | 0.4456 | 0.3149 | 0.5949 | 57.66 | 24.42 | 204.49 | 0.1506 | 0.4423 |
| 7 | Group-median baseline | 0.5198 | 0.3727 | 0.4488 | 66.06 | 30.00 | 214.46 | 0.0658 | 0.5116 |
| 8 | Mean baseline | 0.7003 | 0.5552 | −0.0006 | 86.05 | 50.80 | 225.89 | −0.0364 | 0.6896 |
| 9 | Median baseline | 0.7057 | 0.5549 | −0.0160 | 86.01 | 45.00 | 227.48 | −0.0511 | 0.6929 |

- **Training strategies:**
  - Excluding the 33 invalid-price training rows changed test RMSE by at most +0.0006.
  - Adding the cluster label changed it by −0.0002 to +0.0010.
  - Neither helped, so the final model uses all rows and the base features.
- **Final model:** XGBoost, saved as `models/airbnb_final_model.joblib`. Cross-validation on the training data alone chooses the same model. 54.7% of test listings are predicted within ±25%.

### 6.2 Energy — model comparison (MW; validation picks the model, test scored once)
| Model | Validation RMSE | Test MAE | Test RMSE | Test R² | Test MAPE |
|---|---|---|---|---|---|
| Persistence (lag 24 h) | 2,985 | 2,307 | 3,146 | 0.731 | 7.32% |
| Ridge | 2,608 | 2,040 | 2,721 | 0.797 | 6.44% |
| XGBoost | 2,428 | 1,921 | 2,619 | 0.812 | 6.02% |
| AutoViML (CatBoost) | 2,439 | 1,874 | 2,583 | 0.817 | 5.89% |
| **Random Forest (final)** | **2,405** | 1,889 | **2,580** | **0.818** | 5.93% |

- **Final model: Random Forest** (chosen on validation).
  - On the test year: MAE 1,889 MW, RMSE 2,580 MW, R² 0.818. That is 18% lower RMSE than persistence, and 53% of hours are within ±5%.
  - **Most important features:** `lag_24` dominates, then `lag_168`, `roll_mean_24`, `doy_cos`, `hour` and the weekday features.
- **Sensitivity checks (validation):** using all 19 features changed RMSE by −5.6 MW, and excluding the 2 confirmed error hours by +5.1 MW. Both are negligible.
- **Main weakness:** extreme days.
  - On Isolation-Forest-flagged days (the January 2018 cold snap) the model's MAE is 5,087 MW, versus 2,138 MW for persistence. Without weather inputs, the model pulls extremes back toward normal.
  - Holidays (e.g. Memorial Day 2018) are over-predicted.

### 6.3 Manual models vs. AutoViML
- **Energy:**
  - **Run:** AutoViML 0.2.2 with CatBoost (one configuration, 2.2 min) kept 11 of 14 features; it dropped `lag_48`, `lag_168` and `lag_336`.
  - **Result:** essentially tied with the best manual model on test (RMSE 2,583 vs. 2,580 MW). It ranked third on validation, so it was not chosen.
  - **Caveat:** its internal hold-out shuffles time-series rows. Its self-reported RMSE (1,531 MW) is therefore over-optimistic, which is why we score it on our chronological periods.
- **Airbnb:**
- **What AutoViML did:** AutoViML 0.2.2 with CatBoost and feature reduction kept 71 of 133 input columns (SULOV, then recursive XGBoost). It trained in about 1 minute and reached **test RMSE 0.4331**, only 0.007 behind the manually tuned XGBoost.
- **Other configurations:**
  - In a preliminary exploration, the linear option took 17 minutes (held-out RMSE 0.4479) and the bagging option 4.6 minutes (0.4680).
  - The **XGBoost option fails** in this environment: AutoViML hard-codes `updater='grow_colmaker'` with `tree_method='hist'`, which XGBoost 1.7.6 rejects. This is documented in notebook 05 §5.4.

## 7. Key findings & discussion (Airbnb)
- **Location and room type drive price:**
  - Room type alone explains most of what the model learns (permutation importance 0.59).
  - It is followed by the engineered distance to Times Square (0.09), longitude, availability and minimum nights.
- **Modeling choices:**
  - The log target and the engineered features matter more than the choice among strong models: the top five models are within 0.008 RMSE of each other.
- **Honest evaluation:**
  - The host-grouped split and cross-validation predicted test performance to within 0.004 RMSE for every tuned model.
- **Outliers:**
  - Flagging rather than deleting cost nothing.
  - Removing the 33 clearly invalid training prices had no measurable effect.
  - Removing the many statistically unusual but legitimate listings would have discarded whole market segments that also appear in the test set.

## 8. Limitations & future work (Airbnb)
- **Missing information:**
  - The data has no size, bedrooms, amenities, ratings or booking dates.
  - Log R² is 0.63 and dollar R² only 0.17.
  - Listings at $500 or more (3% of the test set) cause 37% of the absolute dollar error.
- **Shrinkage:**
  - Predictions shrink toward the middle: expensive listings are under-predicted and very cheap ones over-predicted.
  - `expm1` targets the median price, so mean dollar predictions are biased low.
- **Future work:**
  - Richer Inside Airbnb attributes.
  - Title embeddings.
  - Training-only spatial neighbour features.
  - Prediction intervals.
  - A smearing correction.

## 9. Reproducibility
- Global seed `RANDOM_STATE = 42` (`src/config.py`).
- Every number, table and chart is produced by the notebooks from the raw CSVs.
- Exact environment: `requirements-lock.txt`.

## 10. References
- Dgomonov, *New York City Airbnb Open Data*, Kaggle.
- Mulla, R., *Hourly Energy Consumption*, Kaggle.
- AutoViML: https://github.com/AutoViML/Auto_ViML
- scikit-learn documentation: https://scikit-learn.org

