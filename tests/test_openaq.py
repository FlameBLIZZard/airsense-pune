from datetime import date

import httpx

from airsense.openaq import BASE_URL, OpenAQ


def _location(loc_id, last, sensors, mobile=False):
    return {
        "id": loc_id,
        "name": f"Station {loc_id}",
        "isMobile": mobile,
        "provider": {"id": 1, "name": "CPCB"},
        "coordinates": {"latitude": 18.5, "longitude": 73.8},
        "datetimeFirst": {"utc": "2019-01-01T00:00:00Z", "local": "2019-01-01T05:30:00+05:30"},
        "datetimeLast": {"utc": f"{last}T00:00:00Z", "local": f"{last}T05:30:00+05:30"},
        "sensors": sensors,
    }


PM25 = {"id": 2, "name": "pm25"}
PM10 = {"id": 1, "name": "pm10"}


def _api(handler):
    client = httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler))
    return OpenAQ("test-key", client=client, min_interval_s=0)


def test_stations_keep_only_active_fixed_pm25_sensors():
    seen = {}

    def handler(request):
        seen["key"] = request.headers["X-API-Key"]
        seen["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "results": [
                    _location(10, "2026-12-15", [{"id": 101, "parameter": PM25}, {"id": 102, "parameter": PM10}]),
                    _location(11, "2025-01-01", [{"id": 111, "parameter": PM25}]),  # silent for months
                    _location(12, "2026-12-15", [{"id": 121, "parameter": PM25}], mobile=True),
                ]
            },
        )

    rows = _api(handler).pm25_stations(18.5204, 73.8567, 25000, 2, 30, today=date(2026, 12, 16))
    assert [r["sensor_id"] for r in rows] == [101]
    assert seen["key"] == "test-key"
    assert seen["params"]["coordinates"] == "18.5204,73.8567"
    assert seen["params"]["parameters_id"] == "2"


def test_sensor_days_uses_local_dates_and_skips_nulls():
    def handler(request):
        assert request.url.path == "/v3/sensors/101/days"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "value": 41.234,
                        "period": {"datetimeFrom": {"utc": "2026-12-13T18:30:00Z", "local": "2026-12-14T00:00:00+05:30"}},
                        "coverage": {"observedCount": 24, "percentCoverage": 100},
                    },
                    {
                        "value": None,
                        "period": {"datetimeFrom": {"utc": "2026-12-14T18:30:00Z", "local": "2026-12-15T00:00:00+05:30"}},
                        "coverage": {},
                    },
                ]
            },
        )

    rows = _api(handler).sensor_days(101, date(2026, 12, 14), date(2026, 12, 15))
    assert rows == [
        {"sensor_id": 101, "date": "2026-12-14", "pm25": 41.23, "observed_hours": 24, "percent_coverage": 100}
    ]


def test_pagination_follows_full_pages(monkeypatch):
    monkeypatch.setattr("airsense.openaq.PAGE_LIMIT", 2)
    pages = []

    def handler(request):
        page = int(request.url.params["page"])
        pages.append(page)
        n = 2 if page == 1 else 1
        return httpx.Response(200, json={"results": [_location(page * 10 + i, "2026-12-15", []) for i in range(n)]})

    _api(handler).pm25_stations(18.5, 73.8, 1000, 2, 30, today=date(2026, 12, 16))
    assert pages == [1, 2]


def test_rate_limit_is_retried(monkeypatch):
    monkeypatch.setattr("airsense.openaq.time.sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"x-ratelimit-reset": "1"})
        return httpx.Response(200, json={"results": []})

    assert _api(handler).sensor_days(1, date(2026, 1, 1), date(2026, 1, 2)) == []
    assert len(calls) == 2


def test_network_errors_are_retried(monkeypatch):
    import airsense.openaq as openaq_mod

    monkeypatch.setattr(openaq_mod.time, "sleep", lambda s: None)
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json={"results": []})

    assert _api(handler).sensor_days(101, date(2026, 12, 14), date(2026, 12, 15)) == []
    assert len(attempts) == 3
