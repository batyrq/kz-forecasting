# Training Notes

## Recommended path

Use `air_quality_kz_onefile.py` with `hybrid` mode:

```bash
py -3 air_quality_kz_onefile.py --mode hybrid --input-ground target.csv --task train --folds 3 --warmup-days 60 --val-window-days 14 --step-days 14 --min-history-days 30 --min-valid-pm25-points 150 --min-valid-pm10-points 150
```

## What the script does

- validates the user CSV schema
- normalizes timestamps and station structure
- avoids target interpolation for `pm25` and `pm10`
- engineers lag, rolling, calendar, weather, AQ, and missingness features
- creates direct forecasting targets
- runs rolling-origin cross-validation
- saves metrics, predictions, reports, and model bundles under `artifacts/`

## Evaluation regimes

- `global`
- `top_stations`

## Practical note

The published runs showed that Open-Meteo enrichment may hit API rate limits on large batches. The pipeline handles this honestly and records failures in the generated reports.

