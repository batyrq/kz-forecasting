# Dataset Notes

## Source

Published benchmark runs in this repository use the Kaggle dataset `fichka/almaty-air-quality-history` as the main supervised ground-truth source.

Files discovered during dataset inspection:

- `air_quality_data.csv`
- `locations_air_gradient.csv`
- `locations_else.csv`

## Normalization

These files were normalized into a training-ready `target.csv` with the required columns:

- `timestamp`
- `station_id`
- `city`
- `lat`
- `lon`
- `pm25`
- `pm10`

Preserved optional fields include:

- `at`
- `humidity`
- `station_name`
- raw extras such as `provider_name`, `is_monitor`, `country_code`

## Final stats

- Rows: `544,943`
- Stations: `146`
- Date range: `2020-04-09 16:00:00+00:00 .. 2026-01-07 19:00:00+00:00`

## Practical note

`target.csv` is intentionally not committed by default because it is large and can be regenerated from the Kaggle source or supplied locally by the user.

