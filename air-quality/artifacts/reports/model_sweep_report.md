# Model Sweep Report

## Dataset Stats
- Rows: 544,943
- Stations: 146
- Date range: 2020-04-09 16:00:00+00:00 .. 2026-01-07 19:00:00+00:00

## Models Trained
- catboost, drift, elastic_net, extra_trees, hist_gbr, huber, lightgbm, persistence, random_forest, ridge, rolling_mean_24, seasonal_naive_168, seasonal_naive_24

## Skipped Models
- lasso:disabled_by_default, nhits:not_installed, xgboost:not_installed

## Global Pooled Results
```text
regime              model   target pollutant  horizon  mae_mean    mae_std  rmse_mean  smape_mean    r2_mean  station_macro_mae_mean  station_macro_rmse_mean  top_decile_mae_mean  winter_mae_mean    n
global        persistence pm10_h24      pm10       24  3.951671   6.844495   8.388275    6.310667   0.152320                3.951671                 8.388275            12.999548         3.951671 1008
global    rolling_mean_24 pm10_h24      pm10       24  6.026902  10.438901  10.164154    9.170968  -0.244599                6.026902                10.164154            17.716346         6.026902 1008
global  seasonal_naive_24 pm10_h24      pm10       24  6.440986  11.156114  12.226798    9.295724  -0.800994                6.440986                12.226798            21.434788         6.440986 1008
global              drift pm10_h24      pm10       24  8.264926  14.315271  17.741916   13.227053  -2.792171                8.264926                17.741916            25.894975         8.264926 1008
global seasonal_naive_168 pm10_h24      pm10       24 13.009493  22.533102  19.311284   19.060116  -3.492718               13.009493                19.311284            13.628264        13.009493 1008
global           catboost pm10_h24      pm10       24 15.009991  15.039373  16.576978   32.178726  -0.465799               15.009991                16.576978            20.626943        15.009991 1008
global        extra_trees pm10_h24      pm10       24 16.686327  18.017072  19.626798   32.401436  -0.988363               16.686327                19.626798            12.223650        16.686327 1008
global      random_forest pm10_h24      pm10       24 19.336319  23.750638  22.570166   34.578430  -2.380169               19.336319                22.570166             9.001007        19.336319 1008
global           lightgbm pm10_h24      pm10       24 19.466595  20.493801  23.594977   35.464246  -1.808043               19.466595                23.594977            11.620472        19.466595 1008
global           hist_gbr pm10_h24      pm10       24 20.516651  21.459766  25.272279   36.532437  -2.255956               20.516651                25.272279            12.399478        20.516651 1008
global              huber pm10_h24      pm10       24 69.766779  57.288926  93.294924   81.482714  -2.814106               69.766779                93.294924            62.555639        69.766779 1008
global              ridge pm10_h24      pm10       24 83.559666  75.414801 114.228609   83.792614  -5.153400               83.559666               114.228609            69.756224        83.559666 1008
global        elastic_net pm10_h24      pm10       24 99.879791 103.955952 138.733435   85.734137  -4.222627               99.879791               138.733435            88.321081        99.879791 1008
global        persistence pm10_h48      pm10       48  5.058441   8.761478  10.470506    7.836362  -0.492367                5.058441                10.470506            17.209740         5.058441 1008
global    rolling_mean_24 pm10_h48      pm10       48  6.045876  10.471764  10.248841    9.616343  -0.429848                6.045876                10.248841            19.219810         6.045876 1008
global  seasonal_naive_24 pm10_h48      pm10       48  6.283144  10.882724  11.829154    9.572406  -0.904793                6.283144                11.829154            19.850318         6.283144 1008
global seasonal_naive_168 pm10_h48      pm10       48 14.212639  24.617012  20.515799   20.606732  -4.729507               14.212639                20.515799            14.610947        14.212639 1008
global              drift pm10_h48      pm10       48 15.087331  26.132023  31.763661   18.958811 -12.734140               15.087331                31.763661            59.752621        15.087331 1008
global           catboost pm10_h48      pm10       48 16.293730  16.653573  18.070426   34.307714  -0.975370               16.293730                18.070426            19.701767        16.293730 1008
global        extra_trees pm10_h48      pm10       48 19.325003  26.886754  22.257528   33.516851  -3.615355               19.325003                22.257528            12.279203        19.325003 1008
```

## Top-Stations Results
```text
      regime              model   target pollutant  horizon  mae_mean    mae_std  rmse_mean  smape_mean    r2_mean  station_macro_mae_mean  station_macro_rmse_mean  top_decile_mae_mean  winter_mae_mean    n
top_stations        persistence pm10_h24      pm10       24  3.951671   6.844495   8.388275    6.310667   0.152320                3.951671                 8.388275            12.999548         3.951671 1008
top_stations    rolling_mean_24 pm10_h24      pm10       24  6.026902  10.438901  10.164154    9.170968  -0.244599                6.026902                10.164154            17.716346         6.026902 1008
top_stations  seasonal_naive_24 pm10_h24      pm10       24  6.440986  11.156114  12.226798    9.295724  -0.800994                6.440986                12.226798            21.434788         6.440986 1008
top_stations              drift pm10_h24      pm10       24  8.264926  14.315271  17.741916   13.227053  -2.792171                8.264926                17.741916            25.894975         8.264926 1008
top_stations seasonal_naive_168 pm10_h24      pm10       24 13.009493  22.533102  19.311284   19.060116  -3.492718               13.009493                19.311284            13.628264        13.009493 1008
top_stations           catboost pm10_h24      pm10       24 15.009991  15.039373  16.576978   32.178726  -0.465799               15.009991                16.576978            20.626943        15.009991 1008
top_stations        extra_trees pm10_h24      pm10       24 16.686327  18.017072  19.626798   32.401436  -0.988363               16.686327                19.626798            12.223650        16.686327 1008
top_stations      random_forest pm10_h24      pm10       24 19.336319  23.750638  22.570166   34.578430  -2.380169               19.336319                22.570166             9.001007        19.336319 1008
top_stations           lightgbm pm10_h24      pm10       24 19.466595  20.493801  23.594977   35.464246  -1.808043               19.466595                23.594977            11.620472        19.466595 1008
top_stations           hist_gbr pm10_h24      pm10       24 20.516651  21.459766  25.272279   36.532437  -2.255956               20.516651                25.272279            12.399478        20.516651 1008
top_stations              huber pm10_h24      pm10       24 69.766779  57.288926  93.294924   81.482714  -2.814106               69.766779                93.294924            62.555639        69.766779 1008
top_stations              ridge pm10_h24      pm10       24 83.559666  75.414801 114.228609   83.792614  -5.153400               83.559666               114.228609            69.756224        83.559666 1008
top_stations        elastic_net pm10_h24      pm10       24 99.879791 103.955952 138.733435   85.734137  -4.222627               99.879791               138.733435            88.321081        99.879791 1008
top_stations        persistence pm10_h48      pm10       48  5.058441   8.761478  10.470506    7.836362  -0.492367                5.058441                10.470506            17.209740         5.058441 1008
top_stations    rolling_mean_24 pm10_h48      pm10       48  6.045876  10.471764  10.248841    9.616343  -0.429848                6.045876                10.248841            19.219810         6.045876 1008
top_stations  seasonal_naive_24 pm10_h48      pm10       48  6.283144  10.882724  11.829154    9.572406  -0.904793                6.283144                11.829154            19.850318         6.283144 1008
top_stations seasonal_naive_168 pm10_h48      pm10       48 14.212639  24.617012  20.515799   20.606732  -4.729507               14.212639                20.515799            14.610947        14.212639 1008
top_stations              drift pm10_h48      pm10       48 15.087331  26.132023  31.763661   18.958811 -12.734140               15.087331                31.763661            59.752621        15.087331 1008
top_stations           catboost pm10_h48      pm10       48 16.293730  16.653573  18.070426   34.307714  -0.975370               16.293730                18.070426            19.701767        16.293730 1008
top_stations        extra_trees pm10_h48      pm10       48 19.325003  26.886754  22.257528   33.516851  -3.615355               19.325003                22.257528            12.279203        19.325003 1008
```

## Best Baseline
```text
      model   target pollutant  horizon  mae_mean  mae_std  rmse_mean  smape_mean  r2_mean  station_macro_mae_mean  station_macro_rmse_mean  top_decile_mae_mean  winter_mae_mean  regimes    n
persistence pm10_h24      pm10       24  3.951671      0.0   8.388275    6.310667  0.15232                3.951671                 8.388275            12.999548         3.951671        2 2016
```

## Best Non-Baseline
```text
        model   target pollutant  horizon  mae_mean      mae_std  rmse_mean  smape_mean   r2_mean  station_macro_mae_mean  station_macro_rmse_mean  top_decile_mae_mean  winter_mae_mean  regimes    n
     catboost pm10_h24      pm10       24 15.009991 0.000000e+00  16.576978   32.178726 -0.465799               15.009991                16.576978            20.626943        15.009991        2 2016
     catboost pm10_h48      pm10       48 16.293730 0.000000e+00  18.070426   34.307714 -0.975370               16.293730                18.070426            19.701767        16.293730        2 2016
  extra_trees pm10_h24      pm10       24 16.686327 0.000000e+00  19.626798   32.401436 -0.988363               16.686327                19.626798            12.223650        16.686327        2 2016
  extra_trees pm25_h24      pm25       24 18.150968 3.552714e-15  23.731337   29.913613 -0.274644               18.150968                23.731337            36.601709        18.150968        2 2016
  extra_trees pm10_h48      pm10       48 19.325003 0.000000e+00  22.257528   33.516851 -3.615355               19.325003                22.257528            12.279203        19.325003        2 2016
random_forest pm10_h24      pm10       24 19.336319 0.000000e+00  22.570166   34.578430 -2.380169               19.336319                22.570166             9.001007        19.336319        2 2016
     lightgbm pm10_h24      pm10       24 19.466595 0.000000e+00  23.594977   35.464246 -1.808043               19.466595                23.594977            11.620472        19.466595        2 2016
     catboost pm25_h24      pm25       24 20.502115 0.000000e+00  25.179863   36.541378 -0.234809               20.502115                25.179863            49.050882        20.502115        2 2016
     hist_gbr pm10_h24      pm10       24 20.516651 0.000000e+00  25.272279   36.532437 -2.255956               20.516651                25.272279            12.399478        20.516651        2 2016
     lightgbm pm25_h24      pm25       24 21.498017 0.000000e+00  27.920803   34.202669 -0.873245               21.498017                27.920803            37.028820        21.498017        2 2016
```

## Winner Summary
Best overall: persistence
Best non-baseline: catboost
Best 24h: persistence
Best 48h: persistence
Best top-decile: random_forest

## Recommendation
- Persistence remains the best model for the current feature set and setup.
- MVP deployment recommendation: use the simplest model that wins honestly on the chosen regime and horizon.