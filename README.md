# kz-forecasting

A collection of my time-series / tabular **forecasting** projects built around Kazakhstan data,
gathered into one place so they share a common methodology instead of living as four separate
repos. Each project keeps its **full original git history** (merged here with `git subtree`).

The four projects target very different signals — city air quality, weather and lake-ice,
national meteo from NOAA stations, and retail sales — but I approached them with the same
forecasting discipline, so it made sense to keep them side by side.

## Projects

| Folder | Project | What it forecasts | Source repo |
|--------|---------|-------------------|-------------|
| [`air-quality/`](air-quality/) | Almaty air quality | Pollutant levels for Almaty | NIS-Hackathon-3 |
| [`weather-ice/`](weather-ice/) | Weather + Ice | Weather signals and ice conditions | NIS-hackathon |
| [`meteo-noaa/`](meteo-noaa/) | KZ Meteo (NOAA) | Temperature, surface pressure, 10m wind speed at 6/12/24/48h horizons, from NOAA Global Hourly stations | NIS-Hackathon-2 |
| [`sales/`](sales/) | Retail sales forecasting | Item/store sales with a LightGBM regressor | Sales-forecasting-using-lightgbm-regressor |

Each folder keeps its **own original README** with the dataset details, full write-up, and
reproduction steps.

## The shared method

The thing these projects have in common isn't the data — it's how the forecasting is evaluated.
Across them I tried to stick to a few rules that keep time-series results honest:

- **Rolling-origin cross-validation.** Models are validated by walking the cut-off point forward
  in time (expanding/sliding origin), never by random k-fold shuffling — random folds leak the
  future into the past and flatter the score.
- **Honest naive baselines first.** Before any gradient boosting, every target is measured
  against a naive baseline (last-value / seasonal-naive). A model only "counts" if it beats the
  naive forecast on the same rolling splits — otherwise it's just an expensive persistence model.
- **Per-target, per-horizon model selection.** Forecasts are made for several targets and several
  horizons (e.g. 6h / 12h / 24h / 48h). These are not one problem — the best model for 6-hour
  temperature is not necessarily the best for 48-hour wind. Models are selected (and stored)
  independently per `(target, horizon)`, which is why `meteo-noaa/` ships a separate trained
  model file for each combination.
- **Leakage-aware features.** Lag/rolling features are computed so that a row at time *t* only
  ever sees information available at *t*, matching the rolling-origin evaluation.

## Note on data & models (Git LFS)

`meteo-noaa/` tracks its large artifacts with **Git LFS** — processed `.parquet`/`.csv` datasets,
the raw NOAA Global Hourly station CSVs, and the trained `.joblib` models (one per target×horizon).
The `.gitattributes` inside `meteo-noaa/` defines the LFS filters; you need `git lfs` installed to
pull those binaries. The other three projects use plain git.

## History

This repo was assembled with `git subtree`, so `git log` shows every original commit from all four
source projects, not a single squashed import. The four standalone repos still exist separately.

— Batyr Yerdenov
