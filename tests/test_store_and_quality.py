from datetime import date

import pandas as pd

from airsense import quality, store


def test_upsert_counts_new_keys_and_updates_existing(tmp_path):
    path = tmp_path / "pm.csv"
    assert store.upsert(path, [{"sensor_id": 1, "date": "2026-12-14", "pm25": 40.0}], ["sensor_id", "date"]) == 1
    rows = [
        {"sensor_id": 1, "date": "2026-12-14", "pm25": 42.0},  # revised value, same key
        {"sensor_id": 1, "date": "2026-12-15", "pm25": 50.0},
    ]
    assert store.upsert(path, rows, ["sensor_id", "date"]) == 1
    df = pd.read_csv(path)
    assert len(df) == 2
    assert df.loc[df["date"] == "2026-12-14", "pm25"].item() == 42.0


def _pm(rows):
    return pd.DataFrame(rows, columns=["sensor_id", "date", "pm25", "observed_hours"])


TODAY = date(2026, 12, 16)


def test_pm25_clean_data_has_no_errors():
    df = _pm([(1, "2026-12-14", 40.0, 24), (1, "2026-12-15", 55.5, 23)])
    assert [i for i in quality.check_pm25(df, TODAY) if i.level == "error"] == []


def test_pm25_catches_range_duplicates_future_and_staleness():
    df = _pm([(1, "2026-12-01", -3.0, 24), (1, "2026-12-01", 40.0, 24), (2, "2026-12-20", 20.0, 24)])
    msgs = " ".join(str(i) for i in quality.check_pm25(df, TODAY))
    assert "duplicate" in msgs and "outside" in msgs and "future" in msgs

    old = _pm([(1, "2026-12-01", 40.0, 24)])
    assert any("stale" in i.message and i.level == "error" for i in quality.check_pm25(old, TODAY))


def test_pm25_flags_thin_days_as_warning():
    df = _pm([(1, "2026-12-15", 40.0, 6)])
    issues = quality.check_pm25(df, TODAY)
    assert any(i.level == "warning" and "hours" in i.message for i in issues)
    assert not any(i.level == "error" for i in issues)


def _weather(dates, **overrides):
    base = {c: (lo + hi) / 2 for c, (lo, hi) in quality.WEATHER_RANGES.items()}
    base.update(overrides)
    return pd.DataFrame([{"date": d, **base} for d in dates])


def test_weather_clean_and_gap_and_range():
    ok = _weather(["2026-12-13", "2026-12-14", "2026-12-15"])
    assert [i for i in quality.check_weather(ok, TODAY) if i.level == "error"] == []

    gap = _weather(["2026-12-12", "2026-12-15"])
    assert any("missing days" in i.message for i in quality.check_weather(gap, TODAY))

    hot = _weather(["2026-12-15"], temperature_2m_max=80)
    assert any("temperature_2m_max" in i.message for i in quality.check_weather(hot, TODAY))
