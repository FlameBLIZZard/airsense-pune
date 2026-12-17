"""Daily weather for Pune from Open-Meteo (no API key needed)."""

from __future__ import annotations

from datetime import date, timedelta

import httpx

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# The archive lags a few days behind today; the forecast API covers recent past days.
ARCHIVE_LAG_DAYS = 7
MAX_PAST_DAYS = 92


def _daily_rows(body: dict, variables: list[str]) -> list[dict]:
    daily = body["daily"]
    rows = []
    for i, day in enumerate(daily["time"]):
        row = {"date": day}
        for v in variables:
            row[v] = daily[v][i]
        rows.append(row)
    return rows


def observed(
    client: httpx.Client,
    lat: float,
    lon: float,
    tz: str,
    variables: list[str],
    start: date,
    end: date,
    today: date,
) -> list[dict]:
    """Observed (reanalysis) daily weather for start..end inclusive, all strictly before today."""
    end = min(end, today - timedelta(days=1))
    if start > end:
        return []
    common = {"latitude": lat, "longitude": lon, "timezone": tz, "daily": ",".join(variables)}
    rows: list[dict] = []
    archive_end = min(end, today - timedelta(days=ARCHIVE_LAG_DAYS))
    if start <= archive_end:
        resp = client.get(
            ARCHIVE_URL,
            params={**common, "start_date": start.isoformat(), "end_date": archive_end.isoformat()},
        )
        resp.raise_for_status()
        rows.extend(_daily_rows(resp.json(), variables))
    recent_start = max(start, archive_end + timedelta(days=1))
    if recent_start <= end:
        past_days = (today - recent_start).days
        if past_days > MAX_PAST_DAYS:
            raise ValueError(f"recent window too long: {past_days} days")
        resp = client.get(
            FORECAST_URL, params={**common, "past_days": past_days, "forecast_days": 1}
        )
        resp.raise_for_status()
        rows.extend(
            r
            for r in _daily_rows(resp.json(), variables)
            if recent_start.isoformat() <= r["date"] <= end.isoformat()
        )
    return rows


def forecast_snapshot(
    client: httpx.Client,
    lat: float,
    lon: float,
    tz: str,
    variables: list[str],
    issued: date,
    days_ahead: int = 2,
) -> list[dict]:
    """Weather forecast as issued today, for today and the next days.

    Saved daily so the PM2.5 model can be trained on the forecasts it will really have,
    not on weather that was only known afterwards.
    """
    resp = client.get(
        FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "timezone": tz,
            "daily": ",".join(variables),
            "forecast_days": days_ahead + 1,
        },
    )
    resp.raise_for_status()
    rows = _daily_rows(resp.json(), variables)
    for r in rows:
        r["issued"] = issued.isoformat()
        r["target_date"] = r.pop("date")
    return rows



PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PAST_FC_HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "surface_pressure"]


def forecast_day2(client: httpx.Client, lat: float, lon: float, tz: str, start: date, end: date) -> list[dict]:
    """Daily weather as forecast about two days ahead, for start..end (may include tomorrow).

    Open-Meteo's previous-runs API keeps what each model run predicted: the
    `*_previous_day2` value for hour h comes from a run about 48 hours before h.
    For a target day T, all of it was available on the morning of T-1, which is
    exactly when the daily job forecasts T. The same call serves the backtest
    and the live job, so both see forecasts of the same quality.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": tz,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(f"{v}_previous_day2" for v in PAST_FC_HOURLY),
    }
    resp = client.get(PREVIOUS_RUNS_URL, params=params)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    days: dict[str, dict[str, list]] = {}
    for i, t in enumerate(hourly["time"]):
        d = days.setdefault(t[:10], {v: [] for v in PAST_FC_HOURLY})
        for v in PAST_FC_HOURLY:
            x = hourly[f"{v}_previous_day2"][i]
            if x is not None:
                d[v].append(x)
    rows = []
    for day, d in sorted(days.items()):
        if any(len(d[v]) < 24 for v in PAST_FC_HOURLY):
            continue  # incomplete day: leave it missing rather than guess
        rows.append(
            {
                "date": day,
                "temperature_2m_mean": round(sum(d["temperature_2m"]) / 24, 1),
                "temperature_2m_max": max(d["temperature_2m"]),
                "temperature_2m_min": min(d["temperature_2m"]),
                "relative_humidity_2m_mean": round(sum(d["relative_humidity_2m"]) / len(d["relative_humidity_2m"])),
                "precipitation_sum": round(sum(d["precipitation"]), 1),
                "wind_speed_10m_mean": round(sum(d["wind_speed_10m"]) / len(d["wind_speed_10m"]), 1),
                "wind_speed_10m_max": max(d["wind_speed_10m"]),
                "surface_pressure_mean": round(sum(d["surface_pressure"]) / len(d["surface_pressure"]), 1),
            }
        )
    return rows
