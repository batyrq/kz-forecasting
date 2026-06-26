# Frontend Handoff

## 1. Project overview

This pipeline produces weather forecasts and optional ice-risk probabilities for a city or entity. It is designed for a hackathon MVP and emits simple CSV and JSON artifacts that a frontend or backend can consume directly.

The FastAPI wrapper in [`app.py`](/app.py) serves those artifacts at runtime.

## 2. What the pipeline produces

- Training diagnostics
- CV leaderboard
- Holdout metrics
- Final forecast table
- Ice risk table
- Feature importance plot and model diagnostics
- Frontend-ready JSON payloads

## 3. Main output files

### Metrics

- `artifacts/metrics/leaderboard.csv`
- `artifacts/metrics/metrics_per_fold.csv`
- `artifacts/metrics/metrics_summary.csv`
- `artifacts/metrics/holdout_metrics.csv`
- `artifacts/metrics/feature_importance.csv`
- `artifacts/metrics/model_metadata.json`

### Forecasts

- `artifacts/predictions/final_forecast.csv`
- `artifacts/predictions/final_forecast.json`
- `artifacts/predictions/ice_predictions.csv`
- `artifacts/predictions/frontend_forecast_payload.json`
- `artifacts/predictions/frontend_summary_payload.json`

### Report

- `artifacts/report.md`

## 4. Final forecast schema

`final_forecast.csv` is row-based and suitable for tables or API responses.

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
- `recommended_threshold`
- `risk_class`
- `risk_probability`

## 5. Frontend integration recommendations

- Use `frontend_summary_payload.json` to populate the page header and KPIs.
- Use `frontend_forecast_payload.json` to render entity cards and per-horizon forecast blocks.
- Use `final_forecast.csv` for downloadable detail tables.
- Use `ice_predictions.csv` for a dedicated risk widget or badge.

## 6. Suggested API response shape

If you expose this through a backend, a good response shape is:

```json
{
  "generated_at": "2026-03-19T12:00:00Z",
  "project_name": "Weather + Ice Risk MVP",
  "mode_selected": "hybrid_mode",
  "entities": [
    {
      "entity_id": "Almaty",
      "city_name": "Almaty",
      "forecasts": [
        {
          "horizon_hours": 6,
          "targets": {
            "temperature_2m": {
              "prediction": 12.4,
              "unit": "degC",
              "model_name": "lightgbm"
            },
            "precipitation": {
              "prediction": 1.8,
              "unit": "mm",
              "model_name": "catboost"
            },
            "wind_speed_10m": {
              "prediction": 5.2,
              "unit": "m/s",
              "model_name": "ridge"
            }
          }
        }
      ]
    }
  ]
}
```

Recommended backend endpoints:

- `GET /health`
- `GET /summary`
- `GET /forecast`
- `POST /predict`
- `GET /forecast/{entity_id}`
- `GET /leaderboard`
- `GET /holdout`
- `GET /metadata`
- `GET /report`

## 7. Mapping outputs to dashboard widgets

### City summary card

- `city_name`
- latest `forecast_generated_at_utc`
- selected mode
- best model summary

### Per-horizon forecast table

- `horizon_hours`
- `target_name`
- `prediction`
- `unit`
- `model_name`

### Trend mini charts

- Use the forecast table to plot temperature, wind, and precipitation over horizons.

### Precipitation warning badge

- Trigger from precipitation event probability or precipitation amount.

### Ice risk badge

- Use `ice_predictions.csv`
- Show `risk_probability`, `recommended_threshold`, and `risk_class`

## 8. Recommended UI blocks

- City summary card
- Per-horizon forecast table
- Trend mini charts
- Precipitation warning badge
- Ice risk badge

## 9. Caveats

- Forecasts are produced from the latest available entity context row.
- If forecast covariates are missing or unusable, the pipeline falls back to observation-only features.
- Ice mode may be weak-label based when true labels are unavailable.

## 10. Next engineering steps

- Wrap the pipeline in a backend endpoint.
- Add auth and caching if the data is refreshed often.
- Add entity selector and time-range selector.
- Add model/version metadata into the UI.
- Add clearer threshold tuning for the ice risk badge.
