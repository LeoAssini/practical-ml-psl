# practical-ml-psl

Group project for the course "Practical Machine Learning" at PSL University.

## What this project is about

We try to predict **rainy days in Bissau, Guinea-Bissau** from weather data. The task is binary classification: a day counts as rainy if total precipitation is above 0.1 mm. We compare several models on 50 years of daily data, from classic time-series methods to gradient-boosted trees.

Rain in Bissau follows a strong West African monsoon pattern. Only about 11% of days are rainy, and almost all of them fall between June and October. So the main difficulties are:

- **class imbalance:** accuracy is misleading, so we focus on F1 and ROC AUC;
- **strong seasonality:** the models need to capture the yearly cycle;
- **time-ordered data:** the splits must respect time order, so that no future data is used to make a prediction.

## Data

The data comes from the [ERA5 single-levels reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) (Copernicus Climate Change Service / ECMWF) and is stored in [0_data/bissau_merged.nc](0_data/bissau_merged.nc) (NetCDF).

- **Period:** 1975-01-01 to 2024-12-31 (18,263 daily time steps)
- **Area:** a 5×5 grid (0.25° spacing) around Bissau, latitude 11.35–12.35°N and longitude 16.1–15.1°W. The models use the centre cell.

| Variable | Description             | Unit (raw → used) |
| -------- | ----------------------- | ----------------- |
| `t2m`    | 2 m temperature         | K → °C            |
| `d2m`    | 2 m dewpoint            | K → °C            |
| `tcc`    | Total cloud cover       | fraction → %      |
| `sp`     | Surface pressure        | Pa → hPa          |
| `tp`     | Total precipitation     | m → mm            |
| `rh`     | Relative humidity (derived from `t2m` and `d2m` with the Magnus formula) | % |

## Approach

Most of the notebooks share the same pipeline:

1. **Load and clean:** read the NetCDF with `xarray`, take the centre grid cell, convert units and compute relative humidity.
2. **Target:** `rain_binary = tp > 0.1 mm`. Precipitation itself is never used as a same-day input.
3. **Feature engineering:**
   - lags of 1, 2, 3 and 7 days;
   - 7- and 30-day rolling means and standard deviations, shifted so they only use past days;
   - 365-day lags;
   - seasonal terms (day of year, month or Fourier terms).
4. **Temporal split:** 70% train, 20% validation and 10% test, in chronological order, using `sktime`'s `temporal_train_test_split`. Hyperparameters are tuned with `TimeSeriesSplit` cross-validation.
5. **Evaluation:** accuracy, F1 for the rain class and ROC AUC.

## Models and results

Test-set results as recorded in each notebook:

| Model | Notebook | Accuracy | F1 (rain) | ROC AUC |
| ----- | -------- | -------: | --------: | ------: |
| Logistic regression (balanced classes) | [data_discovery/precipitation_correlation_model.ipynb](1_notebooks/data_discovery/precipitation_correlation_model.ipynb) | 0.847 | 0.588 | 0.920 |
| Linear regression (thresholded) | [precipitation_linear_regression_model.ipynb](1_notebooks/precipitation_linear_regression_model.ipynb) | 0.876 | 0.075 | 0.924 |
| k-NN on analogous historical days (7-day window) | [knn/knn.ipynb](1_notebooks/knn/knn.ipynb) | 0.883 | 0.434 | 0.854 |
| SARIMAX (Fourier + meteorological exogenous variables) | [SARIMA/precipitation_sarima_model.ipynb](1_notebooks/SARIMA/precipitation_sarima_model.ipynb) | 0.835 | 0.566 | 0.920 |
| Random forest (tuned) | [random forest/precipitation_random_forest_model.ipynb](1_notebooks/random%20forest/precipitation_random_forest_model.ipynb) | 0.901 | 0.589 | 0.928 |
| **XGBoost (tuned)** | [xgboost/precipitation_xgboost_model.ipynb](1_notebooks/xgboost/precipitation_xgboost_model.ipynb) | **0.897** | **0.612** | **0.929** |

XGBoost gives the best F1 and ROC AUC. For both XGBoost and the random forest, the most important features are recent precipitation history and humidity or cloud cover. The XGBoost feature importances are plotted in [xgboost_feature_importance.png](1_notebooks/xgboost/xgboost_feature_importance.png).

Comparing these numbers has some limits:

- The notebooks drop different numbers of rows for their lag windows, so the test periods are not exactly the same.
- The k-NN notebook uses its own split: it trains up to January 2020 and tests from 2020 to 2024.
- The linear regression's low F1 comes from using a fixed 0.5 threshold on a continuous output. Its ROC AUC shows that the ranking of days is still good.

## Repository structure

```
0_data/
  bissau_merged.nc            ERA5 data for the Bissau 5×5 grid, 1975–2024
1_notebooks/
  data_discovery/
    discover.ipynb            exploratory analysis: coverage, missing values, monthly trends, maps
    precipitation_correlation_model.ipynb
                              correlations, scatter matrix, logistic regression baseline
  precipitation_linear_regression_model.ipynb
  knn/                        analog-based k-NN classifier
  SARIMA/                     SARIMA / SARIMAX models
  random forest/              random forest classifier
  xgboost/                    XGBoost classifier and feature-importance plot
lab/                          course lab material (time-series notebook and sample data)
project.ipynb                 placeholder
```

## Setup

The project uses Python 3 with these packages:

```bash
pip install numpy pandas xarray netcdf4 h5netcdf matplotlib seaborn cartopy \
            scikit-learn sktime statsmodels xgboost
```

Each notebook loads the data through a `DATA_PATH` variable near the top. Before running a notebook, check that this path points to `0_data/bissau_merged.nc` from wherever you launch it.
