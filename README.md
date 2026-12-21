# AirSense Pune

[![ci](https://github.com/FlameBLIZZard/airsense-pune/actions/workflows/ci.yml/badge.svg)](https://github.com/FlameBLIZZard/airsense-pune/actions/workflows/ci.yml) [![collect](https://github.com/FlameBLIZZard/airsense-pune/actions/workflows/collect.yml/badge.svg)](https://github.com/FlameBLIZZard/airsense-pune/actions/workflows/collect.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Live dashboard:** https://portfolio.aditya-dev.com/airsense-pune/ (rebuilt after every daily run).

Next-day PM2.5 forecasting for Pune, run as a monitored daily service.

Every morning a GitHub Action collects yesterday's PM2.5 from 14 government monitoring stations and the weather, checks the data, forecasts tomorrow's city-wide PM2.5 with LightGBM, and compares live error with the backtest. If the live error drifts too far above the backtest level, the run fails and GitHub emails the owner. A Streamlit dashboard shows all of it.

![Walk-forward backtest](results/backtest_next_day.png)

## Results

Walk-forward backtest with monthly refits: each month is forecast by a model trained only on days that had already been measured by that month's first morning. The model settings were picked on the **validation** months (Oct 2025 to Mar 2026), and the numbers below come from the **test** months after that (Apr to Dec 2026), which were not looked at while choosing.

Next-day forecast (issued on the morning of day D for day D+1), test months, 223 days:

| Method | MAE (µg/m³) |
|---|---|
| Persistence (tomorrow = yesterday's reading) | 7.08 |
| 7-day mean | 7.39 |
| **LightGBM** | **5.98** |

**LightGBM's MAE is 15.4% lower than persistence.** The 95% interval is 7.6% to 22.8%, from a block bootstrap that resamples whole weeks. For scale, the mean PM2.5 over the test days was 32.9 µg/m³.

Other results, reported as measured:

- **Validation months (Oct 2025 to Mar 2026):** only 2.6% better than persistence (11.87 vs 12.18). At that point the model had trained on just one spring and summer, with no winter, so it had never seen winter pollution levels.
- **Same-day forecast** (D, issued that morning): 5.9% better than persistence (4.96 vs 5.27). Persistence is already hard to beat one day out.
- **Monthly results:** the model wins in 8 of the 9 test months. It loses in August, when air is clean and errors are about 2 µg/m³ either way. The table is in `results/backtest.json`.
- **Tuning:** 54 configurations were tried on the validation months. Every run is in MLflow; the results table is in `results/tuning_validation.csv`.

## How it works

**City value.** For each day, the median of the station daily means, counting only stations that reported at least 18 hours. A day needs at least 5 such stations, otherwise it is left missing. The median matters because single stations sometimes report sensor faults near 1000 µg/m³, and one bad station cannot move a median of five or more. The series starts on 2025-02-20, when the current station network came online. Before that, only 1 to 3 stations reported. Adding that older data to training improved MAE by only about 2%, so it is left out.

**No look-ahead.** On the morning of day D the job knows PM2.5 and observed weather up to D-1, plus a weather forecast for D+1. The features are:

- PM2.5 lags 1 to 7, rolling means over 3, 7, 14 and 28 days, and 7-day standard deviation, maximum and minimum
- yesterday's observed weather
- the forecast weather for D+1: temperature, humidity, rain, wind and pressure, plus its change from yesterday
- season, from the day of the year, and the day of the week

A test checks that changing any data from day D onwards leaves the features for D unchanged.

**Honest weather forecasts.** Open-Meteo's "historical forecast" endpoint turned out to return exactly the observed weather (correlation 1.00), so training on it would have meant forecasting with perfect knowledge of tomorrow's weather. Instead the backtest uses Open-Meteo's previous-runs API: `*_previous_day2` values are what the weather models predicted about 48 hours ahead. Every value for D+1 existed by the morning of D. The live job calls the same API, so training and production see forecasts of the same quality.

**Model.** LightGBM with an L1 objective, since the evaluation metric is MAE. It predicts log(tomorrow ÷ latest reading), not the level itself. Tree models cannot predict values outside the range they were trained on, and on the validation months the ratio target beat the level target. The settings are in `src/airsense/model.py`.

**Monitoring.** Each forecast is scored once its target day has been measured. Over the last 30 scored forecasts (at least 14), the job raises an alert if either:

- live MAE is more than 1.5 times the backtest MAE for the same calendar months, or
- the model does worse than persistence.

The expected error is taken month by month because PM2.5 error is strongly seasonal: about 2 µg/m³ in the monsoon and over 20 in November.

## Data

| File | One row per | Source |
|---|---|---|
| `data/stations.csv` | PM2.5 sensor near Pune | OpenAQ locations (CPCB/MPCB stations within 25 km) |
| `data/pm25_daily.csv` | sensor × day (mean µg/m³, hours observed) | OpenAQ `/sensors/{id}/days` |
| `data/weather_daily.csv` | day of observed weather | Open-Meteo archive and recent-days API |
| `data/weather_past_forecast_day2.csv` | day of weather as forecast ~2 days ahead | Open-Meteo previous-runs API |
| `data/weather_forecast.csv` | forecast issue date × target date | Open-Meteo forecast API (snapshots taken by the collector) |
| `data/forecasts.csv` | live forecast | this repo's daily job |
| `data/drift.json` | latest drift check | this repo's daily job |
| `data/runs.csv` | collector run | this repo's daily job |

The deployed model is `models/lgbm_next_day.txt`, and `models/lgbm_next_day.json` holds its features, the data it was trained through, and its expected error by month. It is retrained on the 1st of each month.

## Run it

```bash
uv sync
export OPENAQ_API_KEY=...            # free key from https://explore.openaq.org/register
uv run python -m airsense collect    # daily: last 10 days of PM2.5 and weather
uv run python -m airsense check      # data-quality checks, exit 1 on errors
uv run python -m airsense forecast   # daily: forecast tomorrow (retrains on the 1st)
uv run python -m airsense drift      # live vs backtest error, exit 1 on alert
uv run python -m airsense status     # coverage and live collection days

uv run --group train python scripts/backtest.py --tune   # grid search on validation months
uv run --group train python scripts/backtest.py          # final walk-forward numbers
uv run --group train mlflow ui --backend-store-uri sqlite:///mlflow.db

uv run --group dashboard streamlit run dashboard/app.py
uv run pytest
```

## Limits

- **City-wide only.** It forecasts one city-wide value, not each station.
- **Big jumps are missed.** Sudden spikes, such as Diwali fireworks in November, are missed by every method here. The model catches up a day late, like persistence does, and November has the largest errors in every method.
- **Live tracking is new.** Live forecasting started on 2026-12-17. The drift check needs 14 scored forecasts before it can raise an alert.

## License

MIT
