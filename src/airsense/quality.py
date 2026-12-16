"""Data-quality checks. Any error fails the daily run so bad data never lands in the repo."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

PM25_MAX = 1000.0  # µg/m³; anything above is a sensor fault, not air
FRESH_WITHIN_DAYS = 3
MIN_HOURS_PER_DAY = 18  # a daily mean from fewer hours is kept but flagged

WEATHER_RANGES = {
    "temperature_2m_mean": (-5, 50),
    "temperature_2m_max": (-5, 50),
    "temperature_2m_min": (-10, 45),
    "relative_humidity_2m_mean": (0, 100),
    "precipitation_sum": (0, 500),
    "wind_speed_10m_mean": (0, 150),
    "wind_speed_10m_max": (0, 200),
    "wind_direction_10m_dominant": (0, 360),
    "surface_pressure_mean": (850, 1050),
    "shortwave_radiation_sum": (0, 40),
}


@dataclass
class Issue:
    level: str  # "error" or "warning"
    table: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.table}: {self.message}"


def check_pm25(df: pd.DataFrame, today: date) -> list[Issue]:
    issues: list[Issue] = []
    if df.empty:
        return [Issue("warning", "pm25", "no PM2.5 data yet")]
    dupes = df.duplicated(subset=["sensor_id", "date"]).sum()
    if dupes:
        issues.append(Issue("error", "pm25", f"{dupes} duplicate (sensor, date) rows"))
    bad = df[(df["pm25"] < 0) | (df["pm25"] > PM25_MAX) | df["pm25"].isna()]
    if len(bad):
        issues.append(Issue("error", "pm25", f"{len(bad)} values outside 0..{PM25_MAX:g} or missing"))
    dates = pd.to_datetime(df["date"]).dt.date
    if (dates > today).any():
        issues.append(Issue("error", "pm25", "rows dated in the future"))
    latest = dates.max()
    if latest < today - timedelta(days=FRESH_WITHIN_DAYS):
        issues.append(Issue("error", "pm25", f"stale: newest day is {latest}"))
    per_sensor_latest = df.assign(d=dates).groupby("sensor_id")["d"].max()
    stale = per_sensor_latest[per_sensor_latest < today - timedelta(days=14)]
    if len(stale):
        issues.append(
            Issue("warning", "pm25", f"{len(stale)} sensors silent for 14+ days: {list(stale.index)}")
        )
    if "observed_hours" in df:
        thin = (pd.to_numeric(df["observed_hours"], errors="coerce") < MIN_HOURS_PER_DAY).sum()
        if thin:
            issues.append(
                Issue("warning", "pm25", f"{thin} daily means from under {MIN_HOURS_PER_DAY} hours")
            )
    return issues


def check_weather(df: pd.DataFrame, today: date) -> list[Issue]:
    issues: list[Issue] = []
    if df.empty:
        return [Issue("error", "weather", "no weather data")]
    if df["date"].duplicated().any():
        issues.append(Issue("error", "weather", "duplicate dates"))
    dates = pd.to_datetime(df["date"])
    full = pd.date_range(dates.min(), dates.max(), freq="D")
    missing = len(full) - dates.nunique()
    if missing:
        issues.append(Issue("error", "weather", f"{missing} missing days between first and last"))
    for col, (lo, hi) in WEATHER_RANGES.items():
        if col not in df:
            issues.append(Issue("error", "weather", f"missing column {col}"))
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(((vals < lo) | (vals > hi)).sum())
        n_nan = int(vals.isna().sum())
        if n_bad:
            issues.append(Issue("error", "weather", f"{col}: {n_bad} values outside {lo}..{hi}"))
        if n_nan:
            issues.append(Issue("warning", "weather", f"{col}: {n_nan} missing values"))
    latest = dates.max().date()
    if latest < today - timedelta(days=FRESH_WITHIN_DAYS):
        issues.append(Issue("error", "weather", f"stale: newest day is {latest}"))
    return issues
