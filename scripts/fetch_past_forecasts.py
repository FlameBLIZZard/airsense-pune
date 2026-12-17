"""Backfill data/weather_past_forecast_day2.csv (weather forecast about 2 days ahead).

Past forecasts start on 2021-03-26 at Open-Meteo. The daily job keeps the file
current; run this once to fill the history.

    uv run python scripts/fetch_past_forecasts.py 2021-03-26 2026-12-16
"""

from __future__ import annotations

import sys
import time
from datetime import date, timedelta

import httpx

from airsense import config, store, weather


def main() -> int:
    start = date.fromisoformat(sys.argv[1])
    end = date.fromisoformat(sys.argv[2])
    added = 0
    with httpx.Client(timeout=180.0) as client:
        s = start
        while s <= end:
            e = min(s + timedelta(days=45), end)
            for attempt in range(4):
                try:
                    rows = weather.forecast_day2(
                        client, config.PUNE_LAT, config.PUNE_LON, config.TIMEZONE, s, e
                    )
                    break
                except httpx.HTTPError as err:
                    print(f"retry {s}: {err}", flush=True)
                    time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"failed {s}..{e}")
            added += store.upsert(config.WEATHER_FC_DAY2_CSV, rows, ["date"])
            print(s, e, len(rows), flush=True)
            s = e + timedelta(days=1)
    print(f"{added} new days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
