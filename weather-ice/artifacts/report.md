# Weather + Ice Risk MVP Report

## Project Goal
- Hackathon-ready weather forecasting plus optional ice risk modeling in a single one-file pipeline.

## Data Sources Found
- observations: available | rows=17568 | entities=3 | range=2024-01-01 00:00:00+00:00 -> 2024-08-31 23:00:00+00:00
- forecast: missing | rows=0 | entities=0 | range=None -> None
- era5: missing | rows=0 | entities=0 | range=None -> None
- ice_labels: missing | rows=0 | entities=0 | range=None -> None

## Files Loaded
- data\raw\observations.csv

## Recognized Columns
- observations: datetime, entity_id, lat, lon, elevation, temperature, dew_point, wind_speed, wind_dir, wind_gust, precipitation
- forecast: none
- era5: none
- ice_labels: none

## Coverage Summary
- row_count: 17,568
- entity_count: 3
- date_range: 2024-01-01 00:00:00+00:00 -> 2024-08-31 23:00:00+00:00

## Missingness Summary
- observations.datetime: 0.0% missing
- observations.entity_id: 0.0% missing
- observations.lat: 0.0% missing
- observations.lon: 0.0% missing
- observations.elevation: 0.0% missing
- observations.temperature: 0.0% missing
- observations.dew_point: 0.0% missing
- observations.wind_speed: 0.0% missing
- observations.wind_dir: 0.0% missing
- observations.wind_gust: 0.0% missing
- observations.precipitation: 0.0% missing

## Selected Mode
- train_mode

## Targets Actually Trained
- precip_amount_t_plus_12h, precip_amount_t_plus_24h, precip_amount_t_plus_48h, precip_amount_t_plus_6h, precip_event_t_plus_12h, precip_event_t_plus_24h, precip_event_t_plus_48h, precip_event_t_plus_6h, temperature_t_plus_12h, temperature_t_plus_24h, temperature_t_plus_48h, temperature_t_plus_6h, wind_t_plus_12h, wind_t_plus_24h, wind_t_plus_48h, wind_t_plus_6h

## Horizons Trained
- 12, 24, 48, 6

## Validation Protocol
- rolling time CV with 4 folds, train_min_size=2160, valid_size=336, step_size=336, gap_size=0

## Final Holdout Protocol
- holdout is the last 336 hourly steps of the timeline

## Models Compared
- last_value_naive
- logistic_regression
- ridge
- seasonal_naive_24h

## Skipped Models With Reasons
- Chronos-2: optional stub disabled by default

## CV Leaderboard
- precip_amount_t_plus_12h / last_value_naive | mean_mae=0.5164, mean_rmse=1.6048, mean_smape=0.5229
- precip_amount_t_plus_12h / ridge | mean_mae=0.1298, mean_rmse=0.4341, mean_smape=0.7991
- precip_amount_t_plus_12h / seasonal_naive_24h | mean_mae=0.5671, mean_rmse=1.7089, mean_smape=0.5903
- precip_amount_t_plus_24h / last_value_naive | mean_mae=1.0735, mean_rmse=2.7769, mean_smape=0.7924
- precip_amount_t_plus_24h / ridge | mean_mae=0.1379, mean_rmse=0.4484, mean_smape=0.6140
- precip_amount_t_plus_24h / seasonal_naive_24h | mean_mae=1.0992, mean_rmse=2.8270, mean_smape=0.8189
- precip_amount_t_plus_48h / last_value_naive | mean_mae=2.1692, mean_rmse=4.7351, mean_smape=1.1089
- precip_amount_t_plus_48h / ridge | mean_mae=0.8759, mean_rmse=1.5237, mean_smape=0.7774
- precip_amount_t_plus_48h / seasonal_naive_24h | mean_mae=2.1706, mean_rmse=4.7195, mean_smape=1.1117
- precip_amount_t_plus_6h / last_value_naive | mean_mae=0.2355, mean_rmse=0.9225, mean_smape=0.3164
- precip_amount_t_plus_6h / ridge | mean_mae=0.1125, mean_rmse=0.3951, mean_smape=0.9172
- precip_amount_t_plus_6h / seasonal_naive_24h | mean_mae=0.3004, mean_rmse=1.0764, mean_smape=0.4155
- precip_event_t_plus_12h / logistic_regression | mean_f1=0.9224, mean_precision=0.9248, mean_recall=0.9204, mean_pr_auc=0.9656, mean_roc_auc=0.9843, mean_brier=0.0316
- precip_event_t_plus_24h / logistic_regression | mean_f1=0.9311, mean_precision=0.9630, mean_recall=0.9029, mean_pr_auc=0.9774, mean_roc_auc=0.9872, mean_brier=0.0365
- precip_event_t_plus_48h / logistic_regression | mean_f1=0.8894, mean_precision=0.9502, mean_recall=0.8375, mean_pr_auc=0.9626, mean_roc_auc=0.9409, mean_brier=0.0845
- precip_event_t_plus_6h / logistic_regression | mean_f1=0.8639, mean_precision=0.8447, mean_recall=0.8871, mean_pr_auc=0.9362, mean_roc_auc=0.9698, mean_brier=0.0418
- temperature_t_plus_12h / last_value_naive | mean_mae=6.7907, mean_rmse=7.7095, mean_smape=0.2768
- temperature_t_plus_12h / ridge | mean_mae=1.7374, mean_rmse=2.2215, mean_smape=0.0730
- temperature_t_plus_12h / seasonal_naive_24h | mean_mae=6.9783, mean_rmse=8.0028, mean_smape=0.2838
- temperature_t_plus_24h / last_value_naive | mean_mae=2.2033, mean_rmse=2.7745, mean_smape=0.0926
- temperature_t_plus_24h / ridge | mean_mae=1.9692, mean_rmse=2.4978, mean_smape=0.0830
- temperature_t_plus_24h / seasonal_naive_24h | mean_mae=2.6148, mean_rmse=3.2461, mean_smape=0.1098
- temperature_t_plus_48h / last_value_naive | mean_mae=2.7499, mean_rmse=3.4409, mean_smape=0.1156
- temperature_t_plus_48h / ridge | mean_mae=2.3870, mean_rmse=2.9411, mean_smape=0.1004
- temperature_t_plus_48h / seasonal_naive_24h | mean_mae=2.9463, mean_rmse=3.7111, mean_smape=0.1237
- temperature_t_plus_6h / last_value_naive | mean_mae=5.3624, mean_rmse=6.2317, mean_smape=0.2196
- temperature_t_plus_6h / ridge | mean_mae=1.5802, mean_rmse=1.9957, mean_smape=0.0657
- temperature_t_plus_6h / seasonal_naive_24h | mean_mae=5.0045, mean_rmse=5.9890, mean_smape=0.2049
- wind_t_plus_12h / last_value_naive | mean_mae=4.6416, mean_rmse=6.0810, mean_smape=0.5357
- wind_t_plus_12h / ridge | mean_mae=3.3260, mean_rmse=4.2963, mean_smape=0.3923
- wind_t_plus_12h / seasonal_naive_24h | mean_mae=4.7766, mean_rmse=6.2706, mean_smape=0.5476
- wind_t_plus_24h / last_value_naive | mean_mae=3.9043, mean_rmse=5.2235, mean_smape=0.4706
- wind_t_plus_24h / ridge | mean_mae=3.2669, mean_rmse=4.2375, mean_smape=0.3897
- wind_t_plus_24h / seasonal_naive_24h | mean_mae=4.0933, mean_rmse=5.4957, mean_smape=0.4846
- wind_t_plus_48h / last_value_naive | mean_mae=4.1693, mean_rmse=5.5598, mean_smape=0.4947
- wind_t_plus_48h / ridge | mean_mae=3.4075, mean_rmse=4.3976, mean_smape=0.3979
- wind_t_plus_48h / seasonal_naive_24h | mean_mae=4.2071, mean_rmse=5.6328, mean_smape=0.4971
- wind_t_plus_6h / last_value_naive | mean_mae=4.1198, mean_rmse=5.4896, mean_smape=0.4894
- wind_t_plus_6h / ridge | mean_mae=3.0972, mean_rmse=4.0459, mean_smape=0.3746
- wind_t_plus_6h / seasonal_naive_24h | mean_mae=4.4380, mean_rmse=5.8693, mean_smape=0.5188

## Holdout Leaderboard
- precip_amount_t_plus_12h / ridge | mae=0.1510, rmse=0.4169, smape=0.6179
- precip_amount_t_plus_24h / ridge | mae=0.1506, rmse=0.4525, smape=0.4181
- precip_amount_t_plus_48h / ridge | mae=1.0149, rmse=1.8963, smape=0.6390
- precip_amount_t_plus_6h / ridge | mae=0.1526, rmse=0.3832, smape=0.8551
- precip_event_t_plus_12h / logistic_regression | f1=0.9363, precision=0.9461, recall=0.9268, pr_auc=0.9852, roc_auc=0.9914, brier=0.0218
- precip_event_t_plus_24h / logistic_regression | f1=0.9575, precision=0.9282, recall=0.9887, pr_auc=0.9950, roc_auc=0.9963, brier=0.0232
- precip_event_t_plus_48h / logistic_regression | f1=0.9438, precision=0.9141, recall=0.9756, pr_auc=0.9929, roc_auc=0.9925, brier=0.0462
- precip_event_t_plus_6h / logistic_regression | f1=0.8986, precision=0.8807, recall=0.9172, pr_auc=0.9787, roc_auc=0.9916, brier=0.0238
- temperature_t_plus_12h / ridge | mae=1.6758, rmse=2.1470, smape=0.0893
- temperature_t_plus_24h / ridge | mae=1.8073, rmse=2.2876, smape=0.0972
- temperature_t_plus_48h / ridge | mae=2.2053, rmse=2.7047, smape=0.1155
- temperature_t_plus_6h / ridge | mae=1.5397, rmse=1.9962, smape=0.0807
- wind_t_plus_12h / ridge | mae=2.8699, rmse=3.7123, smape=0.3616
- wind_t_plus_24h / ridge | mae=2.9027, rmse=3.7900, smape=0.3666
- wind_t_plus_48h / ridge | mae=2.9624, rmse=3.8513, smape=0.3687
- wind_t_plus_6h / ridge | mae=2.8670, rmse=3.6903, smape=0.3620

## Best Model Per Target + Horizon
- precip_amount_t_plus_12h: ridge (clear winner)
- precip_amount_t_plus_24h: ridge (clear winner)
- precip_amount_t_plus_48h: ridge (clear winner)
- precip_amount_t_plus_6h: ridge (clear winner)
- precip_event_t_plus_12h: logistic_regression (only one model)
- precip_event_t_plus_24h: logistic_regression (only one model)
- precip_event_t_plus_48h: logistic_regression (only one model)
- precip_event_t_plus_6h: logistic_regression (only one model)
- temperature_t_plus_12h: ridge (clear winner)
- temperature_t_plus_24h: ridge (clear winner)
- temperature_t_plus_48h: ridge (clear winner)
- temperature_t_plus_6h: ridge (clear winner)
- wind_t_plus_12h: ridge (clear winner)
- wind_t_plus_24h: ridge (clear winner)
- wind_t_plus_48h: ridge (clear winner)
- wind_t_plus_6h: ridge (clear winner)

## Forecast Output Description
- output/predictions/final_forecast.csv contains 48 rows if predictions were generated.
- Schema: entity_id, city_name, forecast_generated_at_utc, source_context_time_utc, horizon_hours, target_name, prediction, model_name, prediction_type, unit, target_mode, forecast_issue_time_used, lead_hours.

## Frontend Handoff Note
- See FRONTEND_HANDOFF.md for the API payload examples and dashboard mapping.

## Caveats
- No random split was used.
- Forecast join is leakage-safe by selected forecast_issue_time <= observation time.
- Weak-label ice mode is heuristic and should be replaced by true labels when available.
- Optional models are skipped gracefully when packages or GPU backends are unavailable.

## Next Steps
- Add more source adapters when data access is available.
- Tune hyperparameters on a larger training window.
- Replace the weak-label pipeline with supervised road or city incident labels if provided.