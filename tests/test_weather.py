from datetime import date, timedelta

import httpx

from airsense import weather

VARS = ["temperature_2m_mean", "precipitation_sum"]


def _body(start: date, end: date):
    days = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    return {"daily": {"time": days, "temperature_2m_mean": [25.0] * len(days), "precipitation_sum": [0.0] * len(days)}}


def _client(calls):
    def handler(request):
        p = request.url.params
        calls.append((request.url.host, dict(p)))
        if request.url.host.startswith("archive"):
            return httpx.Response(200, json=_body(date.fromisoformat(p["start_date"]), date.fromisoformat(p["end_date"])))
        today = date(2026, 12, 16)
        past = int(p.get("past_days", 0))
        fd = int(p.get("forecast_days", 1))
        return httpx.Response(200, json=_body(today - timedelta(days=past), today + timedelta(days=fd - 1)))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_observed_splits_archive_and_recent_without_gaps_or_today():
    calls = []
    today = date(2026, 12, 16)
    rows = weather.observed(_client(calls), 18.5, 73.8, "Asia/Kolkata", VARS, date(2026, 11, 20), date(2026, 12, 16), today)
    got = [r["date"] for r in rows]
    expected = [(date(2026, 11, 20) + timedelta(days=i)).isoformat() for i in range(26)]  # through Dec 15
    assert got == expected
    hosts = [h for h, _ in calls]
    assert hosts == ["archive-api.open-meteo.com", "api.open-meteo.com"]


def test_observed_recent_only_uses_forecast_api():
    calls = []
    today = date(2026, 12, 16)
    rows = weather.observed(_client(calls), 18.5, 73.8, "Asia/Kolkata", VARS, date(2026, 12, 13), date(2026, 12, 15), today)
    assert [r["date"] for r in rows] == ["2026-12-13", "2026-12-14", "2026-12-15"]
    assert [h for h, _ in calls] == ["api.open-meteo.com"]


def test_forecast_snapshot_is_labelled_with_issue_date():
    rows = weather.forecast_snapshot(_client([]), 18.5, 73.8, "Asia/Kolkata", VARS, date(2026, 12, 16))
    assert [r["target_date"] for r in rows] == ["2026-12-16", "2026-12-17", "2026-12-18"]
    assert all(r["issued"] == "2026-12-16" for r in rows)
