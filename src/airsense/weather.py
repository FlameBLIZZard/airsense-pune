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
