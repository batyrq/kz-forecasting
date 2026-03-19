# Weather Benchmark Report

- Generated at: 2026-03-19T11:47:30+00:00
- Selected mode: `train`

## Data Sources Found
- manifest: created
- downloads: noaa_isd, era5_land, gfs
- next_steps: 4 items

## What Was Auto-Downloaded
- NOAA ISD auto-download was not requested in this run.
- Data directories were created successfully.

## What Requires Manual Placement
- Kazhydromet files should be placed in `data/raw/kazhydromet/` as CSV, XLSX, or Parquet.
- ERA5-Land files can be placed in `data/raw/era5_land/` if you are not using CDS API download.
- GFS files can be placed in `data/raw/gfs/` if you want external forecast covariates.

## Coverage Summary
- Rows in cleaned dataset: 99,556
- Unique stations: 6
- Unique timestamps: 40829

## Missing Values Summary
- temperature_2m: missing rate 0.001 (99418 non-null)
- precipitation_1h: missing rate 1.000 (0 non-null)
- wind_speed_10m: missing rate 0.023 (97232 non-null)
- relative_humidity_2m: missing rate 1.000 (0 non-null)
- surface_pressure: missing rate 0.224 (77303 non-null)

## Selected Mode
- `train`

## Targets Available
- temperature_2m
- wind_speed_10m
- surface_pressure

## Validation Protocol
- Final holdout uses the tail of the time line.
- CV uses expanding-window splits on label time.
- No random split is used anywhere.
- Direct forecasting is trained separately per target and horizon.

## Model Roster
- Naive baseline
- Seasonal naive baseline
- Ridge regression
- LightGBM if installed
- XGBoost if installed
- CatBoost if installed

## Skipped Models
- {'target': 'precipitation_1h', 'reason': 'Too few non-null rows (0)'}
- {'target': 'relative_humidity_2m', 'reason': 'Too few non-null rows (0)'}

## Leaderboard

| target | horizon_hours | model_name | cv_mae | cv_rmse | cv_smape | cv_r2 | holdout_mae | holdout_rmse | holdout_smape | holdout_r2 | aggregated_rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| surface_pressure | 6 | ridge | 4.520208931329094 | 5.999124145967954 | 0.4443971211309708 | 0.650978477723964 | 4.494261573040184 | 6.309130425493637 | 0.441833744600498 | 0.7058160887059832 | 1.0 |
| surface_pressure | 6 | lightgbm | 4.755751150194535 | 6.205257829496128 | 0.4674883610195842 | 0.628887787721553 | 4.943707899075367 | 6.662819348868511 | 0.485779604263895 | 0.6719077412719765 | 2.0 |
| surface_pressure | 6 | catboost | 4.822879084662849 | 6.302807658080642 | 0.474123490429461 | 0.6153046146866274 | 4.982198157751929 | 6.683501805559247 | 0.4896384318438375 | 0.6698676781670061 | 3.0 |
| surface_pressure | 6 | naive | 12.898866819769854 | 15.203404199485922 | 1.2627455110999632 | -1.2170380088268158 | 12.95383309629764 | 16.26913840468771 | 1.2752858260108206 | -0.956180901390262 | 4.0 |
| surface_pressure | 6 | seasonal_naive | 14.97005478991612 | 17.79075085962364 | 1.461483954085011 | -2.1552911198887736 | 13.517323484883242 | 16.775571538139975 | 1.3313629667781224 | -1.0798621789740648 | 5.0 |
| surface_pressure | 12 | lightgbm | 5.977571457933511 | 7.682863449691604 | 0.5880457817490268 | 0.3742301168928774 | 6.616531313997402 | 8.750709758213322 | 0.6497547360387527 | 0.436371736692635 | 1.0 |
| surface_pressure | 12 | catboost | 6.009648150463438 | 7.742223236438843 | 0.5911648645474642 | 0.364588768103808 | 6.527426853322324 | 8.535530060508513 | 0.6410615766162351 | 0.4637501345785816 | 2.0 |
| surface_pressure | 12 | ridge | 6.176481163855572 | 7.962244968376321 | 0.6075080786081226 | 0.3289472172755129 | 6.246429976391268 | 8.394320024158315 | 0.613577300013349 | 0.4813465773364387 | 3.0 |
| surface_pressure | 12 | seasonal_naive | 14.546771673267642 | 16.914947957472954 | 1.42381910913658 | -2.274009617308494 | 12.837521594994644 | 16.13658483467104 | 1.2637783100416384 | -0.9165910461189526 | 4.0 |
| surface_pressure | 12 | naive | 16.225215227914923 | 18.26170934944183 | 1.58621145602158 | -2.922519066538266 | 11.386767521128077 | 14.513798661613665 | 1.1195748617795236 | -0.5504879385926567 | 5.0 |
| surface_pressure | 24 | catboost | 6.948085465637247 | 8.809095692118774 | 0.6828232509392407 | 0.2344872858882432 | 7.510611309846453 | 9.821857880979376 | 0.7373264750808585 | 0.2876483194199338 | 1.0 |
| surface_pressure | 24 | lightgbm | 7.095552504360638 | 9.078138903265014 | 0.6972905826712592 | 0.1904184210109403 | 7.564561136502478 | 9.943479181208922 | 0.7426586224649532 | 0.2698973928013857 | 2.0 |
| surface_pressure | 24 | ridge | 7.350345541370704 | 9.25985772820442 | 0.7224037995944712 | 0.1574258653723169 | 7.506138481637329 | 9.829425567366172 | 0.73700265559358 | 0.2865501705783376 | 3.0 |
| surface_pressure | 24 | seasonal_naive | 15.963168159385166 | 18.288512038886545 | 1.5589298690936062 | -2.4681466058210995 | 11.906886075949371 | 15.132253012780613 | 1.171463585860419 | -0.6908860843467022 | 4.0 |
| surface_pressure | 24 | naive | 18.154001978556373 | 20.193716504389293 | 1.7700082800975934 | -3.3705454224317197 | 11.105588032220966 | 14.2397538961938 | 1.0918415475509262 | -0.4973113917144685 | 5.0 |
| surface_pressure | 48 | catboost | 7.115673279927801 | 9.07402037222738 | 0.6989049608387993 | 0.1823007483926187 | 8.168051515992735 | 10.685469360180564 | 0.8016535411065022 | 0.1610624781381701 | 1.0 |
| surface_pressure | 48 | lightgbm | 7.144906783425798 | 9.149086588175724 | 0.701813014068006 | 0.1730110885487809 | 8.323598878342834 | 10.940281323842102 | 0.8168696262709748 | 0.1205738167436991 | 2.0 |
| surface_pressure | 48 | ridge | 7.915764726860887 | 9.949640109401605 | 0.777697943811397 | 0.0238618533354169 | 8.292943583954095 | 10.784715580765443 | 0.8139426237538796 | 0.1454060685334345 | 3.0 |
| surface_pressure | 48 | naive | 16.040780892305285 | 18.45000069255433 | 1.568474788974037 | -2.2900367040982945 | 11.958103083078358 | 15.123538174622851 | 1.176143509282118 | -0.6805414395618925 | 4.0 |
| surface_pressure | 48 | seasonal_naive | 17.466823847770815 | 20.158120848164533 | 1.7055707023421294 | -2.9657783888425984 | 10.129333960931978 | 13.102500179116628 | 0.9953683652383746 | -0.2613939997350647 | 5.0 |
| temperature_2m | 6 | ridge | 3.756176667739089 | 4.848520580366686 | 42.67787139351459 | 0.9025238742096706 | 3.45073827449654 | 4.508291930636467 | 49.17118988701359 | 0.8966866390947591 | 1.0 |
| temperature_2m | 6 | catboost | 4.856109270197176 | 6.18677872753579 | 49.62614842012448 | 0.8402613614563574 | 4.042015915623599 | 5.295735227798266 | 52.67119079003555 | 0.857444179048997 | 2.0 |
| temperature_2m | 6 | lightgbm | 5.078278653904666 | 6.415880293042751 | 51.9931290275299 | 0.8282673020496243 | 4.222570517199632 | 5.472278761548918 | 54.00506554691763 | 0.84778100381977 | 3.0 |
| temperature_2m | 6 | seasonal_naive | 19.336064669256736 | 22.67231847151077 | 157.3410405652959 | -1.2730776859310875 | 17.41205104480453 | 21.62553607879069 | 113.50732196457658 | -1.37720257873702 | 4.0 |
| temperature_2m | 6 | naive | 19.56323450115746 | 22.87017353857038 | 157.96373734096346 | -1.3114515253766936 | 23.14499112998653 | 26.88044270156644 | 122.62285380093589 | -2.6728675100511783 | 5.0 |
| temperature_2m | 12 | ridge | 4.437123208063994 | 5.62267976706057 | 47.899971883752094 | 0.8686731332466163 | 4.050382955245599 | 5.234751855938388 | 54.44134355515162 | 0.8606978464401276 | 1.0 |
| temperature_2m | 12 | catboost | 5.270424102483679 | 6.683702100449446 | 53.05698017356956 | 0.8137245371945369 | 4.535864665905221 | 5.859832047999687 | 58.303233517895706 | 0.8254435227874599 | 2.0 |
| temperature_2m | 12 | lightgbm | 5.525169943956163 | 6.951082030428879 | 55.644012416319136 | 0.7984501103050381 | 4.7952102524004365 | 6.1640097189688525 | 60.00366854268259 | 0.8068510902640773 | 3.0 |
| temperature_2m | 12 | seasonal_naive | 19.05447531814043 | 22.404484744785947 | 157.15446419610635 | -1.183299910681964 | 20.209232321393564 | 24.25180953186557 | 117.82534494882252 | -1.9898811756579573 | 4.0 |
| temperature_2m | 12 | naive | 19.79205660289772 | 23.12512666866067 | 157.68064077780795 | -1.3548750228892683 | 23.08770582332129 | 26.82778790269413 | 122.552028292879 | -2.6587721093100494 | 5.0 |

## Best Model Selection
- surface_pressure / +6h -> ridge (CV RMSE=5.9991)
- surface_pressure / +12h -> lightgbm (CV RMSE=7.6829)
- surface_pressure / +24h -> catboost (CV RMSE=8.8091)
- surface_pressure / +48h -> catboost (CV RMSE=9.0740)
- temperature_2m / +6h -> ridge (CV RMSE=4.8485)
- temperature_2m / +12h -> ridge (CV RMSE=5.6227)
- temperature_2m / +24h -> ridge (CV RMSE=6.4823)
- temperature_2m / +48h -> ridge (CV RMSE=6.9863)
- wind_speed_10m / +6h -> catboost (CV RMSE=2.3374)
- wind_speed_10m / +12h -> catboost (CV RMSE=2.4353)
- wind_speed_10m / +24h -> catboost (CV RMSE=2.4720)
- wind_speed_10m / +48h -> catboost (CV RMSE=2.5061)

## Caveats
- Unit conversions for some legacy source formats are heuristic and should be reviewed against source metadata.
- Optional external forecast covariates are only used when they can be joined leak-free.
- Chronos-2 is optional and only reported if the package is installed.

## Next Steps
- Add more stations or longer history.
- Inspect the plots in `outputs/plots/`.
- Review any source-specific column mappings for your local files.

## Model Registry
- {"mode": "train", "best_models": [{"target": "surface_pressure", "horizon_hours": 6, "horizon_label": "6h", "model_name": "ridge", "cv_mae": 4.520208931329094, "cv_rmse": 5.999124145967954, "cv_smape": 0.4443971211309708, "cv_r2": 0.650978477723964, "holdout_mae": 4.494261573040184, "holdout_rmse": 6.309130425493637, "holdout_smape": 0.441833744600498, "holdout_r2": 0.7058160887059832, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "surface_pressure", "horizon_hours": 12, "horizon_label": "12h", "model_name": "lightgbm", "cv_mae": 5.977571457933511, "cv_rmse": 7.682863449691604, "cv_smape": 0.5880457817490268, "cv_r2": 0.37423011689287744, "holdout_mae": 6.616531313997402, "holdout_rmse": 8.750709758213322, "holdout_smape": 0.6497547360387527, "holdout_r2": 0.43637173669263507, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "surface_pressure", "horizon_hours": 24, "horizon_label": "24h", "model_name": "catboost", "cv_mae": 6.948085465637247, "cv_rmse": 8.809095692118774, "cv_smape": 0.6828232509392407, "cv_r2": 0.23448728588824325, "holdout_mae": 7.510611309846453, "holdout_rmse": 9.821857880979376, "holdout_smape": 0.7373264750808585, "holdout_r2": 0.28764831941993385, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "surface_pressure", "horizon_hours": 48, "horizon_label": "48h", "model_name": "catboost", "cv_mae": 7.115673279927801, "cv_rmse": 9.074020372227379, "cv_smape": 0.6989049608387993, "cv_r2": 0.18230074839261878, "holdout_mae": 8.168051515992735, "holdout_rmse": 10.685469360180564, "holdout_smape": 0.8016535411065022, "holdout_r2": 0.1610624781381701, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "temperature_2m", "horizon_hours": 6, "horizon_label": "6h", "model_name": "ridge", "cv_mae": 3.756176667739089, "cv_rmse": 4.848520580366686, "cv_smape": 42.67787139351459, "cv_r2": 0.9025238742096706, "holdout_mae": 3.4507382744965396, "holdout_rmse": 4.508291930636467, "holdout_smape": 49.17118988701359, "holdout_r2": 0.8966866390947591, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "temperature_2m", "horizon_hours": 12, "horizon_label": "12h", "model_name": "ridge", "cv_mae": 4.437123208063994, "cv_rmse": 5.62267976706057, "cv_smape": 47.899971883752094, "cv_r2": 0.8686731332466163, "holdout_mae": 4.050382955245599, "holdout_rmse": 5.234751855938388, "holdout_smape": 54.44134355515162, "holdout_r2": 0.8606978464401276, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "temperature_2m", "horizon_hours": 24, "horizon_label": "24h", "model_name": "ridge", "cv_mae": 5.205286781177939, "cv_rmse": 6.482278384833467, "cv_smape": 53.46681561356326, "cv_r2": 0.8247744735456062, "holdout_mae": 4.695172149038683, "holdout_rmse": 6.000278563894901, "holdout_smape": 60.015077946663986, "holdout_r2": 0.8166406632254057, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "temperature_2m", "horizon_hours": 48, "horizon_label": "48h", "model_name": "ridge", "cv_mae": 5.605661749568531, "cv_rmse": 6.986275026515998, "cv_smape": 56.92189549132174, "cv_r2": 0.7928970616445983, "holdout_mae": 5.014089976200653, "holdout_rmse": 6.39689114334729, "holdout_smape": 62.98852221236566, "holdout_r2": 0.7910842192695678, "feature_count": 185, "status": "ok", "cv_rmse_rank": 1.0, "cv_mae_rank": 1.0, "cv_smape_rank": 1.0, "aggregated_rank": 1.0}, {"target": "wind_speed_10m", "horizon_hours": 6, "horizon_label": "6h", "model_name": "catbo
