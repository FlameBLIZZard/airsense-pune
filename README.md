# AirSense Pune

Next-day PM2.5 forecasting for Pune, run as a monitored daily service.

> **Status:** stage 1 of 3. The daily data collector is running. The forecasting model and the dashboard come next.

## What it does today

Every day at 09:00 IST a GitHub Action:

1. Pulls daily PM2.5 averages for every active monitoring station within 25 km of Pune city centre from [OpenAQ](https://openaq.org) (government CPCB/MPCB stations).
2. Pulls observed daily weather for Pune from [Open-Meteo](https://open-meteo.com), plus the weather **forecast as issued that day**, so the model can later be trained only on information it would really have had.
3. Re-fetches the last 10 days, because stations often report late.
4. Runs data-quality checks (value ranges, duplicates, gaps, stale stations). If any check fails, nothing is committed.
5. Commits the updated CSVs in [`data/`](data/) and logs the run in `data/runs.csv`.

## Data

| File | One row per | Source |
|---|---|---|
| `data/stations.csv` | PM2.5 sensor near Pune | OpenAQ locations |
| `data/pm25_daily.csv` | sensor × day (mean µg/m³, hours observed) | OpenAQ `/sensors/{id}/days` |
| `data/weather_daily.csv` | day (temperature, humidity, rain, wind, pressure, radiation) | Open-Meteo archive and recent-days API |
| `data/weather_forecast.csv` | forecast issue date × target date | Open-Meteo forecast API |
| `data/runs.csv` | collector run | this repo |

## Run it locally

```bash
uv sync
export OPENAQ_API_KEY=...           # free key from https://explore.openaq.org/register
uv run python -m airsense stations  # list active PM2.5 stations near Pune
uv run python -m airsense backfill --start 2021-01-01
uv run python -m airsense collect   # what the daily job runs
uv run python -m airsense check     # data-quality checks, exit code 1 on errors
uv run python -m airsense status    # coverage and live collection days
uv run pytest
```

## Roadmap

- [x] Daily collector with data-quality checks
- [ ] Persistence baseline vs LightGBM, walk-forward validation, tracked in MLflow
- [ ] Daily forecast job and a dashboard comparing live error with backtest error, with a drift alert

## Results

Numbers are filled from the evaluation scripts once they run; nothing here is estimated.

| Metric | Value |
|---|---|
| Active PM2.5 stations | pending |
| History covered | pending |
| Days of live collection | see `python -m airsense status` |
| Next-day MAE, persistence baseline | pending |
| Next-day MAE, LightGBM | pending |

## License

MIT
