# NIS Hackathon 3 - Almaty Air Quality Forecasting

Single-file, hackathon-ready time-series forecasting pipeline for PM2.5 and PM10 in Almaty using station-level historical measurements, rolling-origin cross-validation, strong naive baselines, and practical ML benchmarks.

## 1. Project Overview

This project forecasts hourly air pollution at the station level with a strong focus on honest benchmarking and reproducibility.

- Main target pollutants: `PM2.5` and `PM10`
- Forecast horizons: `6h`, `12h`, `24h`, `48h`
- Main training entrypoint: `air_quality_kz_onefile.py`
- Main supervised dataset: Kaggle dataset `fichka/almaty-air-quality-history`

The repository started as a broader Kazakhstan-oriented air quality forecasting prototype, but the real supervised training run that produced the current benchmark used an Almaty-centered historical dataset with reliable station coverage. Because of that, this repository is framed as **Almaty forecasting**, not a full national Kazakhstan benchmark.

## 2. Problem Statement

The task is to forecast future hourly `PM2.5` and `PM10` for monitoring stations using supervised time-series learning.

- Forecasting setup: direct multi-horizon regression
- Granularity: hourly, station-level
- Targets:
  - `pm25_h6`, `pm25_h12`, `pm25_h24`, `pm25_h48`
  - `pm10_h6`, `pm10_h12`, `pm10_h24`, `pm10_h48`
- Evaluation goal: produce an honest benchmark rather than inflate results with weak validation

This repository intentionally compares ML models against very strong naive baselines. If a naive model wins, the project reports that directly.

## 3. Dataset Used

The training dataset used for the published benchmark was the Kaggle dataset [`fichka/almaty-air-quality-history`](https://www.kaggle.com/datasets/fichka/almaty-air-quality-history).

Files found in the dataset:

- `air_quality_data.csv`
- `locations_air_gradient.csv`
- `locations_else.csv`

These files were normalized into a unified `target.csv` used by the pipeline.

Required columns used for training:

- `timestamp`
- `station_id`
- `city`
- `lat`
- `lon`
- `pm25`
- `pm10`

Optional fields preserved when available:

- `at`
- `humidity`
- `station_name`
- raw extras such as `provider_name`, `is_monitor`, `country_code`

Final dataset statistics:

- Row count: `544,943`
- Station count: `146`
- Date range: `2020-04-09 16:00:00+00:00 .. 2026-01-07 19:00:00+00:00`

## 4. Pipeline Architecture

The whole practical pipeline lives in one file: `air_quality_kz_onefile.py`.

Main sections inside the script:

1. dependency bootstrap and optional package install
2. config and logging setup
3. schema normalization and validation
4. data loading
5. preprocessing and cleaning
6. feature engineering
7. direct target generation
8. rolling-origin cross-validation
9. baselines and ML models
10. evaluation, plotting, and artifact saving
11. reporting
12. prediction mode

The repository still includes `train_air_quality_open_dataset.py` as an earlier open-data experiment, but the current supervised benchmark and recommended workflow use `air_quality_kz_onefile.py` with user-provided or hybrid input.

## 5. Data Processing

The training path validates and prepares the dataset carefully before modeling.

- schema validation for required station and pollutant fields
- timestamp parsing and UTC normalization
- sorting by `station_id` and `timestamp`
- duplicate removal
- hourly grid alignment per station
- no interpolation of target `pm25` or `pm10`
- short-gap handling only for feature columns
- automatic/manual station handling when a flag exists
- station sufficiency filtering based on usable PM coverage
- hybrid enrichment with Open-Meteo weather and external AQ covariates when coordinates are available
- direct multi-horizon target generation after preprocessing

One practical note from the saved reports: some Open-Meteo requests hit rate limits during large enrichment batches, so exogenous feature coverage may be partial in some runs.

## 6. Features

The one-file pipeline builds a broad but practical feature set.

- Lag features:
  - PM lags at `1, 2, 3, 6, 12, 24, 48, 72, 168`
- Rolling statistics:
  - rolling mean/std over multiple windows
  - rolling min/max
  - exponentially weighted means
  - short-term deltas
  - ratio to 24h mean
- Weather covariates:
  - temperature
  - humidity
  - precipitation
  - pressure
  - cloud cover
  - wind speed
  - wind direction
  - wind direction sine/cosine
- Calendar features:
  - hour
  - day of week
  - weekend flag
  - month
  - season
- External AQ covariates:
  - `ext_pm25`
  - `ext_pm10`
  - `ext_no2`
  - `ext_o3`
  - `ext_aod`
  - `ext_dust`
- Station/static features:
  - station id
  - city
  - country
  - latitude
  - longitude
- Missingness features:
  - feature missing flags
  - gap-length style indicators

## 7. Models Evaluated

### Strong baselines

- `persistence`
- `seasonal_naive_24`
- `seasonal_naive_168`
- `rolling_mean_24`
- `drift`

### ML and statistical models

- `ridge`
- `elastic_net`
- `huber`
- `lightgbm`
- `catboost`
- `hist_gbr`
- `random_forest`
- `extra_trees`

Additional notes:

- `lasso` was disabled by default
- `xgboost` was skipped because it was not installed in the published run
- `nhits` was skipped because it was not installed in the published run

## 8. Validation Strategy

The benchmark uses rolling-origin cross-validation instead of a random train/test split.

- Expanding-window time-series CV
- Default benchmark regime:
  - `folds = 3`
  - `warmup_days = 60`
  - `val_window_days = 14`
  - `step_days = 14`

Two evaluation regimes were compared:

- `global`: pooled model across the available station set
- `top_stations`: reduced subset of the densest stations by PM coverage

This matters because random splitting would leak future information and produce over-optimistic numbers. The chosen protocol is stricter and much closer to operational forecasting.

## 9. Metrics

The benchmark tracks:

- `MAE`
- `RMSE`
- `SMAPE`
- `R2`
- station-wise macro metrics
- top-decile pollution subset MAE
- winter-only MAE when enough data exists

`MAE` is especially important here because it is easy to interpret in pollution units and more robust to outliers than squared-error-only reporting.

## 10. Results

The current benchmark result is explicit and honest:

- Training succeeded
- Overall winner: `persistence`
- Best baseline: `persistence` on `pm10_h24` with `MAE 3.95`
- Best non-baseline: `catboost` on `pm10_h24` with `MAE 15.01`
- No non-baseline model beat the strong naive persistence baseline on the current setup

### Compact results table

| Result type | Model | Target | MAE |
| --- | --- | --- | ---: |
| Best overall | `persistence` | `pm10_h24` | 3.95 |
| Best baseline | `persistence` | `pm10_h24` | 3.95 |
| Best non-baseline | `catboost` | `pm10_h24` | 15.01 |
| Best 48h model | `persistence` | `pm10_h48` | 5.06 |
| Best top-decile subset | `random_forest` | `pm10_h24` | 9.00 |

This is not a failure. It means:

- the naive baseline is genuinely strong
- the current feature set and model configuration did not produce enough incremental signal
- the validation protocol prevented overclaiming
- the repository reflects the benchmark honestly rather than forcing an ML winner

## 11. Main Artifacts

Key outputs produced by the pipeline:

- `artifacts/processed_dataset.parquet`
  - cleaned and engineered dataset snapshot
- `artifacts/station_summary.csv`
  - station-level coverage summary
- `artifacts/metrics/fold_metrics.csv`
  - fold-level evaluation metrics
- `artifacts/metrics/leaderboard.csv`
  - aggregated leaderboard from the standard training path
- `artifacts/metrics/model_sweep_full.csv`
  - full model sweep results
- `artifacts/metrics/model_sweep_summary.csv`
  - summary view of the full sweep
- `artifacts/metrics/model_sweep_by_regime.csv`
  - sweep results split by regime
- `artifacts/metrics/best_non_baseline.csv`
  - filtered summary of non-baseline winners
- `artifacts/predictions/oof_predictions.csv`
  - out-of-fold predictions
- `artifacts/models/best_model.joblib`
  - saved best model bundle
- `artifacts/reports/report.md`
  - main pipeline report
- `artifacts/reports/model_sweep_report.md`
  - expanded model sweep report

## 12. How to Run

### Install dependencies

The main script can auto-install missing packages, but a typical local setup is:

```bash
py -3 -m pip install pandas numpy scikit-learn requests matplotlib lightgbm catboost joblib pyarrow
```

Optional packages:

```bash
py -3 -m pip install xgboost neuralforecast torch shap kaggle
```

### Prepare `target.csv`

If you already have the normalized file, place it in the repository root as `target.csv`.

### Run training

Recommended hybrid path:

```bash
py -3 air_quality_kz_onefile.py --mode hybrid --input-ground target.csv --task train --folds 3 --warmup-days 60 --val-window-days 14 --step-days 14 --min-history-days 30 --min-valid-pm25-points 150 --min-valid-pm10-points 150
```

### Run prediction

```bash
py -3 air_quality_kz_onefile.py --mode user_csv --input-ground target.csv --task predict --model-path artifacts/models/best_model.joblib
```

## 13. Project Structure

```text
.
|-- air_quality_kz_onefile.py
|-- train_air_quality_open_dataset.py
|-- README.md
|-- docs/
|   |-- DATASET.md
|   |-- RESULTS.md
|   `-- TRAINING.md
|-- artifacts/
|   |-- metrics/
|   |-- models/
|   |-- plots/
|   |-- predictions/
|   |-- reports/
|   |-- processed_dataset.parquet
|   `-- station_summary.csv
`-- data/
```

## 14. Limitations

- The current best model is still `persistence`
- No production deployment or service layer is included yet
- The published benchmark is Almaty-focused, not a full national Kazakhstan benchmark
- External covariates did not unlock enough gain in the current setup
- Some optional model families were skipped because they were not installed
- Open-Meteo enrichment can be partially rate-limited during large batch runs

## 15. Future Work

- stronger station-specific modeling instead of only pooled training
- richer exogenous variables and better weather/AQ retrieval strategy
- more carefully tuned boosting with stronger validation-aware early stopping
- install and benchmark `xgboost`
- install and benchmark `nhits`
- separate station clusters by spatial or coverage profile
- probabilistic forecasting
- model serving and dashboard integration

## Related docs

- [Dataset notes](docs/DATASET.md)
- [Training notes](docs/TRAINING.md)
- [Results notes](docs/RESULTS.md)

