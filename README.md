# Weather + Ice Risk MVP

Hackathon-ready, one-file weather forecasting pipeline for local runs and Google Colab.

This project is designed to:

- load weather observations plus optional forecast, reanalysis, and ice-label files
- harmonize timestamps, entity IDs, and feature names
- build leakage-safe time-series features and targets
- benchmark classical ML models with rolling CV and a final holdout
- generate a final forecast table, plots, metrics, and frontend-ready payloads

## What this project is

This is a practical ML systems MVP for time-series forecasting, not a toy notebook.
It focuses on:

- weather forecasting for temperature, wind, and optional precipitation-related targets
- optional ice-risk classification when labels are available
- reproducible, time-aware validation
- easy handoff to backend/frontend consumers

## Expected input files

You can upload files manually or point the pipeline to local paths / URLs.

Supported filenames:

- `observations.csv` or `observations.xlsx`
- `forecast.csv`
- `era5.csv` or `reanalysis.csv`
- `ice_labels.csv`

The pipeline also works in a degraded mode if only `observations` are available.
Unavailable sources are skipped gracefully and reported.

## How the pipeline is organized

The main executable is:

- `weather_ice_colab_pipeline.py`

It covers:

- data loading
- preprocessing and harmonization
- feature engineering
- target generation
- rolling time cross-validation
- final holdout evaluation
- model selection
- final forecasting
- report / leaderboard generation

## Installation

```powershell
py -3 -m pip install -r requirements.txt
```

Optional packages such as `torch`, `shap`, `xarray`, and `geopandas` are only needed for extended use cases.

## Local run

```powershell
py -3 weather_ice_colab_pipeline.py setup_data
py -3 weather_ice_colab_pipeline.py build_dataset
py -3 weather_ice_colab_pipeline.py benchmark
py -3 weather_ice_colab_pipeline.py forecast
py -3 weather_ice_colab_pipeline.py all
```

## Colab run

1. Upload `weather_ice_colab_pipeline.py` into Colab.
2. Upload your CSV/XLSX files or use the Colab upload dialog.
3. Run:

```python
import weather_ice_colab_pipeline as p

p.CONFIG["use_uploaded_files"] = True
p.run_all()
```

If you want step-by-step execution:

```python
p.setup_data()
p.build_dataset()
p.benchmark()
p.forecast()
```

## FastAPI deployment

This repo includes a small FastAPI service in [`app.py`](/app.py) that serves the committed forecast and metrics artifacts.

Install dependencies:

```powershell
py -3 -m pip install -r requirements.txt
```

Run the API:

```powershell
py -3 -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Useful endpoints:

- `GET /health`
- `GET /summary`
- `GET /forecast`
- `POST /predict`
- `GET /forecast/{entity_id}`
- `GET /leaderboard`
- `GET /holdout`
- `GET /metadata`
- `GET /report`

## CLI commands

The script supports these commands:

- `setup_data`
- `build_dataset`
- `benchmark`
- `forecast`
- `all`

Example:

```powershell
py -3 weather_ice_colab_pipeline.py benchmark
```

## Outputs

The pipeline writes artifacts to `CONFIG["output_root"]`.
By default this is Colab-friendly, but you can change it for local runs.

This repository also includes a committed training snapshot:

- `data/raw/observations.csv` - the local training dataset used for the latest run
- `artifacts/` - saved models, metrics, forecasts, and report outputs from that run

Main outputs:

- `artifacts/metrics/leaderboard.csv`
- `artifacts/metrics/metrics_per_fold.csv`
- `artifacts/metrics/metrics_summary.csv`
- `artifacts/metrics/holdout_metrics.csv`
- `artifacts/metrics/feature_importance.csv`
- `artifacts/metrics/model_metadata.json`
- `artifacts/metrics/recognized_columns.json`
- `artifacts/metrics/source_availability.json`
- `artifacts/metrics/missingness_report.csv`
- `artifacts/predictions/final_forecast.csv`
- `artifacts/predictions/final_forecast.json`
- `artifacts/predictions/ice_predictions.csv`
- `artifacts/predictions/frontend_forecast_payload.json`
- `artifacts/predictions/frontend_summary_payload.json`
- `artifacts/figures/*.png`
- `artifacts/report.md`

## Models compared

Weather regression:

- last value naive
- seasonal naive 24h
- Ridge
- LightGBM
- XGBoost
- CatBoost

Precipitation event:

- LogisticRegression
- LightGBM
- XGBoost
- CatBoost

Ice risk:

- LogisticRegression
- LightGBM
- XGBoost
- CatBoost

Chronos-2 is optional and disabled by default.

## How to read the leaderboard

Use `output/metrics/leaderboard.csv` to compare models across:

- target
- horizon
- model
- fold averages

For regression tasks, lower is better for MAE, RMSE, and sMAPE.
For classification tasks, higher is better for F1 and PR-AUC.

## How to read the final forecast

The main demo artifact is:

- `artifacts/predictions/final_forecast.csv`

Recommended columns:

- `entity_id`
- `city_name`
- `forecast_generated_at_utc`
- `source_context_time_utc`
- `horizon_hours`
- `target_name`
- `prediction`
- `model_name`
- `prediction_type`
- `unit`
- `target_mode`
- `forecast_issue_time_used`
- `lead_hours`

If ice-risk output is enabled, use:

- `artifacts/predictions/ice_predictions.csv`

## Frontend/backend integration

The easiest integration path is:

1. backend reads `artifacts/predictions/final_forecast.csv` or `final_forecast.json`
2. backend groups records by `entity_id` and `horizon_hours`
3. frontend renders:
   - city summary cards
   - horizon tables
   - small trend charts
   - precipitation warnings
   - ice-risk badges

The JSON payloads are designed for quick dashboard wiring.

## MVP limitations

- This is a hackathon MVP, not a production weather service.
- Results depend heavily on data availability and continuity.
- Weak-label ice mode is heuristic when true labels are missing.
- Precipitation can be skipped if the target is too sparse.
- Optional models are skipped gracefully if packages or backends are unavailable.

## Production-grade next steps

- add stable source adapters and monitoring
- improve spatial joins and road-segment enrichment
- add proper uncertainty intervals
- add retraining triggers and drift checks
- wrap the pipeline in an API service
- version and store artifacts more formally

## File ownership and hygiene

The repo is intentionally kept minimal:

- one executable pipeline file
- one requirements file
- documentation

Temporary caches, local outputs, and notebook artifacts are ignored through `.gitignore`.
