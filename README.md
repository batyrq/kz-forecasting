# Kazakhstan Meteorological Forecasting Benchmark

An end-to-end hackathon module for station-level weather forecasting over Kazakhstan using NOAA Global Hourly / ISD observations. The repository bundles the downloader, the benchmark pipeline, saved models, metrics, plots, and forecast outputs so judges and engineers can inspect the full path from raw data to inference-ready artifacts.

## Problem Statement

Municipal and smart-city teams need short-term weather forecasts that are practical, explainable, and reproducible. This module predicts:

- `temperature_2m`
- `wind_speed_10m`
- `surface_pressure`

across four operational horizons:

- `6h`
- `12h`
- `24h`
- `48h`

The current NOAA Kazakhstan corpus does not provide usable coverage for `precipitation_1h` or `relative_humidity_2m`, so those targets are skipped honestly rather than imputed into existence.

## Repository Overview

This checkout is intentionally compact: the forecasting module lives in the repository root and there is no separate frontend/backend tree in this snapshot.

- `download_noaa_global_hourly.py` - official NOAA Global Hourly / ISD downloader and merger
- `weather_benchmark.py` - dataset build, feature engineering, validation, benchmarking, reporting, and inference
- `requirements.txt` - Python dependencies
- `data/` - raw and processed datasets
- `outputs/` - metrics, plots, reports, models, and forecasts

### Key Artifacts

- `data/processed/cleaned_dataset.parquet`
- `data/processed/noaa_global_hourly/noaa_global_hourly_merged.parquet`
- `outputs/metrics/leaderboard.csv`
- `outputs/metrics/metrics_summary.csv`
- `outputs/metrics/metrics_per_fold.csv`
- `outputs/metrics/benchmark_summary.json`
- `outputs/reports/report.md`
- `outputs/models/model_registry.json`
- `outputs/predictions/forecast.csv`
- `outputs/predictions/forecast.json`

Large binary artifacts are tracked with Git LFS where appropriate.

## Data Sources

The model is trained on NOAA Global Hourly / Integrated Surface Database observations for Kazakhstan stations.

Current benchmark corpus summary:

- `99,556` cleaned rows
- `6` stations
- `77,303` usable `surface_pressure` rows

Missingness in the current corpus:

- `temperature_2m`: present
- `wind_speed_10m`: present
- `surface_pressure`: present
- `precipitation_1h`: no usable rows
- `relative_humidity_2m`: no usable rows

The downloader stores station-level raw pulls, station history, inventory, selected station lists, and the merged NOAA dataset in `data/raw/` and `data/processed/`.

## Data Pipeline

```text
NOAA Global Hourly / ISD
        |
        v
download_noaa_global_hourly.py
        |
        v
raw station-year CSVs + station metadata + manifest
        |
        v
weather_benchmark.py build_dataset
        |
        v
canonical cleaned dataset
        |
        v
feature engineering
  - lags
  - rolling statistics
  - calendar features
  - station static features
  - leak-free forecast covariates
        |
        v
time-series CV + holdout evaluation
        |
        v
best model registry + saved artifacts
        |
        v
forecast.json / forecast.csv
        |
        v
frontend or API consumer
```

### Validation Rules

- Expanding-window time-series CV only
- Final holdout at the end of the timeline
- No random split
- Direct forecasting per target and horizon
- Features are built from past information only

## Models Benchmarked

The benchmark compares:

- Naive baseline
- Seasonal naive baseline
- Ridge regression
- LightGBM
- CatBoost
- XGBoost if installed

Baselines provide a sanity check. Ridge gives a strong, fast linear benchmark. Tree-based models capture non-linear interactions between lags, rolling statistics, calendar signals, and station metadata.

## Results

The current benchmark selected the following best models by target and horizon:

| Target | 6h | 12h | 24h | 48h |
| --- | --- | --- | --- | --- |
| `temperature_2m` | `ridge` | `ridge` | `ridge` | `ridge` |
| `wind_speed_10m` | `catboost` | `catboost` | `catboost` | `catboost` |
| `surface_pressure` | `ridge` | `lightgbm` | `catboost` | `catboost` |

Selected performance highlights from `outputs/metrics/leaderboard.csv`:

- `temperature_2m / 6h`: `ridge`, holdout RMSE `4.5083`
- `temperature_2m / 48h`: `ridge`, holdout RMSE `6.3969`
- `wind_speed_10m / 6h`: `catboost`, holdout RMSE `2.2708`
- `wind_speed_10m / 48h`: `catboost`, holdout RMSE `2.4975`
- `surface_pressure / 6h`: `ridge`, holdout RMSE `6.3091`
- `surface_pressure / 12h`: `lightgbm`, holdout RMSE `8.7507`
- `surface_pressure / 24h`: `catboost`, holdout RMSE `9.8219`
- `surface_pressure / 48h`: `catboost`, holdout RMSE `10.6855`

### Recommended Deployment Choice

Do not force a single universal model across all variables. The most practical deployment choice is to serve the best model per target and horizon from `outputs/models/model_registry.json`:

- `ridge` for temperature
- `catboost` for wind speed
- mixed `ridge` / `lightgbm` / `catboost` for pressure depending on horizon

That gives the best balance of quality, stability, and hackathon-friendly runtime.

## Why This Model Set Works

- Naive and seasonal naive models define the minimum acceptable baseline.
- Ridge is fast, stable, and strong for temperature in this corpus.
- LightGBM and CatBoost improve performance where non-linear relationships matter.
- The final selection is per target and horizon, which is more honest than forcing one winner everywhere.
- The pipeline is practical for demo use because it saves inference-ready artifacts and forecast JSON directly.

## Frontend Integration Guide

The simplest integration pattern is:

1. Backend runs `weather_benchmark.py forecast`
2. Backend exposes the generated JSON
3. Frontend consumes the JSON and renders widgets/cards/charts

### Input Needed by the Model

At minimum, the model expects the recent station history after cleaning and feature generation:

- `station_id`
- `timestamp_utc`
- observed weather fields when available
- optional static metadata such as latitude, longitude, and elevation

### Output Format

The pipeline already generates:

- `outputs/predictions/forecast.csv`
- `outputs/predictions/forecast.json`

### Minimal API Contract

```http
POST /api/weather/forecast
Content-Type: application/json
```

```json
{
  "station_id": "38064099999",
  "recent_history": [
    {
      "timestamp_utc": "2024-08-01T00:00:00Z",
      "temperature_2m": 21.4,
      "wind_speed_10m": 4.2,
      "surface_pressure": 1008.6
    }
  ]
}
```

```json
{
  "generated_at": "2026-03-19T11:47:30Z",
  "station_id": "38064099999",
  "targets": {
    "temperature_2m": {
      "6h": 22.1,
      "12h": 23.0,
      "24h": 24.4,
      "48h": 25.2
    },
    "wind_speed_10m": {
      "6h": 4.8,
      "12h": 5.1,
      "24h": 5.5,
      "48h": 5.9
    },
    "surface_pressure": {
      "6h": 1007.9,
      "12h": 1007.2,
      "24h": 1006.8,
      "48h": 1006.1
    }
  }
}
```

### Integration in 15 Minutes

1. Run the benchmark once to generate the artifacts.
2. Point your backend to `outputs/predictions/forecast.json`.
3. Expose that file through a lightweight API route.
4. Render the values in the frontend as cards, trend charts, and alert badges.

### FastAPI Deployment

This repository now includes a minimal FastAPI wrapper in [`app.py`](C:/Users/batyr/OneDrive/Документы/coding/hackathons/NIS%20hackathon/Meteorological%20Forecasting/app.py) that serves the latest benchmark forecast artifacts.

Run it locally:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Useful routes:

- `GET /health`
- `GET /api/weather/forecast/latest`
- `GET /api/weather/forecast/{station_id}`
- `POST /api/weather/forecast`
- `GET /api/weather/models`

This MVP service is intentionally thin: it exposes the latest saved forecast JSON and model registry so the frontend can integrate immediately while online inference can be added later if needed.

### UI Ideas

- Next 6h temperature card
- Wind risk trend sparkline
- Pressure trend chart
- Multi-horizon forecast widget

## How to Run

### Environment Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Download Data

```bash
python download_noaa_global_hourly.py --country-code KZ --min-year 2018 --max-year 2024 --max-stations 6 --skip-existing --format parquet
```

### Build Dataset

```bash
python weather_benchmark.py build_dataset
```

### Benchmark

```bash
python weather_benchmark.py benchmark
```

### Forecast

```bash
python weather_benchmark.py forecast
```

### Full Demo Flow

```bash
python weather_benchmark.py all
```

## Reproducible Commands

The commands above were used to generate the current artifacts, along with the NOAA downloader and benchmark pipeline.

## Repository Artifacts

Committed artifacts are organized as follows:

- Code: downloader, benchmark pipeline, dependency list
- Metrics: leaderboard, summary tables, fold metrics, benchmark summary
- Reports: human-readable markdown report
- Predictions: forecast CSV and JSON
- Models: saved model artifacts plus registry metadata
- Data: canonical processed datasets and station metadata

Large data/model files are tracked with Git LFS where appropriate. Full raw NOAA station-year pulls can always be regenerated with the downloader.

## Limitations

- `precipitation_1h` is missing in the current NOAA corpus
- `relative_humidity_2m` is missing in the current NOAA corpus
- `xgboost` is optional and skipped if unavailable
- Runtime increases with more stations and longer history
- This is a hackathon MVP, not a production national weather system

## Next Steps

- Add more Kazakhstan stations to improve coverage
- Add a precipitation-capable data source
- Wrap inference in a small API service
- Connect the frontend directly to forecast JSON
- Add map-based and station-comparison visualizations

## License / Acknowledgements

Built on open NOAA NCEI Global Hourly / ISD data. Please review upstream data usage terms before production deployment.
