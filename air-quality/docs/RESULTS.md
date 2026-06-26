# Results Notes

## Honest benchmark outcome

The strongest published result in this repository is still the naive `persistence` baseline.

- Best overall: `persistence` on `pm10_h24`
- MAE: `3.95`
- Best non-baseline: `catboost` on `pm10_h24`
- Non-baseline MAE: `15.01`

## Interpretation

This means the benchmark did its job:

- strong baselines were not hidden
- validation stayed leakage-aware
- ML models were compared honestly
- no unsupported claim was made that boosted models beat the naive baseline

## Main result files

- `artifacts/metrics/model_sweep_summary.csv`
- `artifacts/metrics/best_non_baseline.csv`
- `artifacts/reports/report.md`
- `artifacts/reports/model_sweep_report.md`
