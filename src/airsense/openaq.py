"""Minimal OpenAQ v3 client: PM2.5 stations near a point and their daily averages."""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone

import httpx

BASE_URL = "https://api.openaq.org/v3"
PAGE_LIMIT = 1000


class OpenAQError(RuntimeError):
    pass


class OpenAQ:
    """Free tier allows 60 requests/minute, so calls are spaced about 1 s apart."""

    def __init__(
        self,
        api_key: str,
        client: httpx.Client | None = None,
        min_interval_s: float = 1.05,
        max_retries: int = 5,
    ) -> None:
        if not api_key:
            raise OpenAQError("OPENAQ_API_KEY is empty")
        self._client = client or httpx.Client(base_url=BASE_URL, timeout=30.0)
        self._headers = {"X-API-Key": api_key}
        self._min_interval_s = min_interval_s
        self._max_retries = max_retries
        self._last_call = 0.0

    def _get(self, path: str, params: dict) -> dict:
        for attempt in range(self._max_retries):
            wait = self._min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                resp = self._client.get(path, params=params, headers=self._headers)
            except httpx.TransportError as e:  # timeout, reset connection, DNS blip
                if attempt == self._max_retries - 1:
                    raise OpenAQError(f"GET {path} failed after {self._max_retries} attempts: {e!r}") from e
                time.sleep(min(2.0 ** attempt, 60.0))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                reset = resp.headers.get("x-ratelimit-reset")
                delay = float(reset) if reset and reset.isdigit() else 2.0 ** attempt
                time.sleep(min(delay, 60.0))
                continue
            if resp.status_code != 200:
                raise OpenAQError(f"GET {path} -> {resp.status_code}: {resp.text[:200]}")
            return resp.json()
        raise OpenAQError(f"GET {path} failed after {self._max_retries} attempts")

    def _paged(self, path: str, params: dict) -> list[dict]:
        out: list[dict] = []
        page = 1
        while True:
            body = self._get(path, {**params, "limit": PAGE_LIMIT, "page": page})
            results = body.get("results", [])
            out.extend(results)
            if len(results) < PAGE_LIMIT:
                return out
            page += 1

    def pm25_stations(
        self,
        lat: float,
        lon: float,
        radius_m: int,
        parameter_id: int,
        active_within_days: int,
        today: date | None = None,
    ) -> list[dict]:
        """One row per PM2.5 sensor at a fixed (non-mobile) location that reported recently."""
        today = today or datetime.now(timezone.utc).date()
        cutoff = today - timedelta(days=active_within_days)
        locations = self._paged(
            "/locations",
            {
                "coordinates": f"{lat:.4f},{lon:.4f}",
                "radius": radius_m,
                "parameters_id": parameter_id,
            },
        )
        stations = []
        for loc in locations:
            if loc.get("isMobile"):
                continue
            last = ((loc.get("datetimeLast") or {}).get("utc") or "")[:10]
            if not last or date.fromisoformat(last) < cutoff:
                continue
            for sensor in loc.get("sensors", []):
                if (sensor.get("parameter") or {}).get("id") != parameter_id:
                    continue
                stations.append(
                    {
                        "sensor_id": sensor["id"],
                        "location_id": loc["id"],
                        "name": loc.get("name") or "",
                        "provider": (loc.get("provider") or {}).get("name", ""),
                        "lat": loc["coordinates"]["latitude"],
                        "lon": loc["coordinates"]["longitude"],
                        "first_utc": ((loc.get("datetimeFirst") or {}).get("utc") or "")[:10],
                        "last_utc": last,
                    }
                )
        return sorted(stations, key=lambda s: s["sensor_id"])

    def sensor_days(self, sensor_id: int, start: date, end: date) -> list[dict]:
        """Daily PM2.5 averages for one sensor, start and end inclusive (local dates)."""
        results = self._paged(
            f"/sensors/{sensor_id}/days",
            {"date_from": start.isoformat(), "date_to": (end + timedelta(days=1)).isoformat()},
        )
        rows = []
        for r in results:
            if r.get("value") is None:
                continue
            local = (((r.get("period") or {}).get("datetimeFrom") or {}).get("local") or "")[:10]
            if not local:
                continue
            d = date.fromisoformat(local)
            if not (start <= d <= end):
                continue
            cov = r.get("coverage") or {}
            rows.append(
                {
                    "sensor_id": sensor_id,
                    "date": local,
                    "pm25": round(float(r["value"]), 2),
                    "observed_hours": cov.get("observedCount"),
                    "percent_coverage": cov.get("percentCoverage"),
                }
            )
        return rows
