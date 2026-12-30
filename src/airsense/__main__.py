"""Command line: python -m airsense {stations,collect,backfill,check,status,train,forecast,drift,site}."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

import httpx
import pandas as pd

from airsense import config, quality, store, weather
from airsense.openaq import OpenAQ, OpenAQError


def _today() -> date:
    # Pune is UTC+5:30; the daily job runs after midnight IST, so use the IST date.
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()


def _openaq() -> OpenAQ | None:
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    return OpenAQ(key) if key else None


def _stations(api: OpenAQ, refresh: bool) -> pd.DataFrame:
    if refresh or not config.STATIONS_CSV.exists():
        rows = api.pm25_stations(
            config.PUNE_LAT,
            config.PUNE_LON,
            config.RADIUS_M,
            config.PM25_PARAMETER_ID,
            config.ACTIVE_WITHIN_DAYS,
        )
        if rows:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(config.STATIONS_CSV, index=False)
        else:
            # An empty answer is far more likely an OpenAQ glitch than every station
            # closing; overwriting would leave no stations to collect until next Monday.
            print("warning: OpenAQ listed no active PM2.5 stations; keeping the previous list", file=sys.stderr)
    return store.load(config.STATIONS_CSV)


def _collect_pm25(api: OpenAQ, stations: pd.DataFrame, start: date, end: date) -> int:
    """One sensor that errors (removed, or still failing after retries) is skipped with a
    warning so the other sensors' data still lands; the run fails only if every sensor fails.
    The 10-day refetch fills the skipped sensor's days on a later run."""
    added = 0
    failed = []
    for sensor_id in stations["sensor_id"]:
        try:
            rows = api.sensor_days(int(sensor_id), start, end)
        except OpenAQError as e:
            print(f"warning: sensor {sensor_id} skipped: {e}", file=sys.stderr)
            failed.append(sensor_id)
            continue
        added += store.upsert(config.PM25_CSV, rows, ["sensor_id", "date"])
    if failed and len(failed) == len(stations):
        raise OpenAQError(f"all {len(failed)} PM2.5 sensors failed")
    return added


def cmd_stations(args: argparse.Namespace) -> int:
    api = _openaq()
    if api is None:
        print("OPENAQ_API_KEY is not set", file=sys.stderr)
        return 2
    df = _stations(api, refresh=True)
    print(df.to_string(index=False) if not df.empty else "no active PM2.5 stations found")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    today = _today()
    start = today - timedelta(days=args.days)
    end = today - timedelta(days=1)
    with httpx.Client(timeout=30.0) as client:
        w_rows = weather.observed(
            client, config.PUNE_LAT, config.PUNE_LON, config.TIMEZONE,
            config.WEATHER_DAILY_VARS, start, end, today,
        )
        w_new = store.upsert(config.WEATHER_CSV, w_rows, ["date"])
        f_rows = weather.forecast_snapshot(
            client, config.PUNE_LAT, config.PUNE_LON, config.TIMEZONE,
            config.WEATHER_DAILY_VARS, today,
        )
        store.upsert(config.WEATHER_FORECAST_CSV, f_rows, ["issued", "target_date"])

    api = _openaq()
    pm_new, n_stations = 0, 0
    if api is None:
        print("warning: OPENAQ_API_KEY not set; PM2.5 skipped, weather only", file=sys.stderr)
    else:
        stations = _stations(api, refresh=today.weekday() == 0)  # re-discover every Monday
        n_stations = len(stations)
        pm_new = _collect_pm25(api, stations, start, end)

    store.append(
        config.RUNS_CSV,
        {
            "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_date_ist": today.isoformat(),
            "pm25_collected": api is not None,
            "stations": n_stations,
            "pm25_new_rows": pm_new,
            "weather_new_rows": w_new,
        },
    )
    print(f"collected {today}: stations={n_stations} pm25_new={pm_new} weather_new={w_new}")
    return 0


def cmd_backfill(args: argparse.Namespace) -> int:
    start = date.fromisoformat(args.start)
    today = _today()
    end = today - timedelta(days=1)
    with httpx.Client(timeout=60.0) as client:
        year = start
        while year <= end:
            chunk_end = min(date(year.year, 12, 31), end)
            rows = weather.observed(
                client, config.PUNE_LAT, config.PUNE_LON, config.TIMEZONE,
                config.WEATHER_DAILY_VARS, year, chunk_end, today,
            )
            n = store.upsert(config.WEATHER_CSV, rows, ["date"])
            print(f"weather {year}..{chunk_end}: {n} new days")
            year = chunk_end + timedelta(days=1)
    api = _openaq()
    if api is None:
        print("warning: OPENAQ_API_KEY not set; PM2.5 backfill skipped", file=sys.stderr)
        return 0
    stations = _stations(api, refresh=True)
    for _, s in stations.iterrows():
        n = store.upsert(
            config.PM25_CSV, api.sensor_days(int(s["sensor_id"]), start, end), ["sensor_id", "date"]
        )
        print(f"pm25 {s['name']} (sensor {s['sensor_id']}): {n} new days")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    today = _today()
    issues = quality.check_weather(store.load(config.WEATHER_CSV), today)
    if config.PM25_CSV.exists() or os.environ.get("OPENAQ_API_KEY"):
        issues += quality.check_pm25(store.load(config.PM25_CSV), today)
    for i in issues:
        print(i)
    errors = [i for i in issues if i.level == "error"]
    print(f"{len(errors)} errors, {len(issues) - len(errors)} warnings")
    return 1 if errors else 0


def cmd_status(args: argparse.Namespace) -> int:
    pm = store.load(config.PM25_CSV)
    w = store.load(config.WEATHER_CSV)
    runs = store.load(config.RUNS_CSV)
    live_days = 0
    if not runs.empty:
        live = runs[runs["pm25_collected"].astype(str) == "True"]
        live_days = live["run_date_ist"].nunique()
    print(f"weather days:        {len(w)} ({w['date'].min()} .. {w['date'].max()})" if not w.empty else "weather days: 0")
    if not pm.empty:
        print(f"pm25 sensors:        {pm['sensor_id'].nunique()}")
        print(f"pm25 history:        {pm['date'].min()} .. {pm['date'].max()}")
    print(f"live collection days: {live_days}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from airsense import forecast

    meta = forecast.train(_today())
    print(f"trained model {meta['version']} on {meta['trained_on_rows']} days through {meta['trained_through']}")
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    """Daily job after collect: refresh the 2-day-ahead weather forecasts, retrain on
    the 1st of each month (or if no model exists), then forecast tomorrow."""
    from airsense import forecast

    today = _today()
    # Retry failed connects (Open-Meteo's TLS handshake timed out on 2026-12-18) and give up
    # on a dead connection in 15 s instead of 120 s; slow responses still get 120 s.
    transport = httpx.HTTPTransport(retries=3)
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0), transport=transport) as client:
        rows = weather.forecast_day2(
            client, config.PUNE_LAT, config.PUNE_LON, config.TIMEZONE,
            today - timedelta(days=args.days), today + timedelta(days=1),
        )
    store.upsert(config.WEATHER_FC_DAY2_CSV, rows, ["date"])
    if args.retrain or today.day == 1 or not forecast.MODEL_FILE.exists():
        meta = forecast.train(today)
        print(f"retrained model {meta['version']} on {meta['trained_on_rows']} days")
    out = forecast.issue(today)
    if out:
        print(f"forecast for {out['target_date']}: {out['forecast']} ug/m3 (persistence {out['persistence']})")
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    """Exit code 1 on a drift alert, so the scheduled workflow fails and GitHub notifies."""
    from airsense import forecast

    st = forecast.drift_status()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.DATA_DIR / "drift.json").write_text(json.dumps({"checked": _today().isoformat(), **st}, indent=2))
    print(json.dumps(st, indent=2))
    return 1 if st["alert"] else 0


def cmd_site(args: argparse.Namespace) -> int:
    """Build the static dashboard published to GitHub Pages."""
    from pathlib import Path

    from airsense import site

    print(site.build(Path(args.out)))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="airsense")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stations", help="find active PM2.5 stations near Pune").set_defaults(fn=cmd_stations)
    c = sub.add_parser("collect", help="daily job: refresh the last N days")
    c.add_argument("--days", type=int, default=10)
    c.set_defaults(fn=cmd_collect)
    b = sub.add_parser("backfill", help="fetch history from a start date")
    b.add_argument("--start", required=True, help="YYYY-MM-DD")
    b.set_defaults(fn=cmd_backfill)
    sub.add_parser("check", help="run data-quality checks").set_defaults(fn=cmd_check)
    sub.add_parser("status", help="print data coverage").set_defaults(fn=cmd_status)
    sub.add_parser("train", help="fit the deployed model on all measured days").set_defaults(fn=cmd_train)
    fc = sub.add_parser("forecast", help="daily job: forecast tomorrow's PM2.5")
    fc.add_argument("--days", type=int, default=10, help="weather-forecast days to refresh")
    fc.add_argument("--retrain", action="store_true")
    fc.set_defaults(fn=cmd_forecast)
    sub.add_parser("drift", help="compare live error with the backtest; exit 1 on alert").set_defaults(fn=cmd_drift)
    si = sub.add_parser("site", help="build the static dashboard for GitHub Pages")
    si.add_argument("--out", default="site")
    si.set_defaults(fn=cmd_site)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
