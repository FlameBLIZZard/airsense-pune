import json

import numpy as np
import pandas as pd
import pytest

from airsense import config, forecast, model as M


def _pm(days: int, stations: int = 6, start: str = "2025-03-01", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    base = 40 + 25 * np.sin(np.arange(days) / 58.0)
    rows = []
    for s in range(stations):
        for d, b in zip(dates, base):
            rows.append({"sensor_id": s, "date": d.strftime("%Y-%m-%d"),
                         "pm25": float(b + rng.normal(0, 3)), "observed_hours": 24})
    return pd.DataFrame(rows)


def _weather(dates) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "temperature_2m_mean": np.full(n, 25.0), "temperature_2m_max": np.full(n, 31.0),
        "temperature_2m_min": np.full(n, 19.0), "relative_humidity_2m_mean": np.full(n, 60.0),
        "precipitation_sum": np.zeros(n), "wind_speed_10m_mean": np.full(n, 6.0),
        "wind_speed_10m_max": np.full(n, 12.0), "surface_pressure_mean": np.full(n, 950.0),
    })


def test_city_series_uses_median_and_needs_enough_stations():
    pm = pd.DataFrame([
        # five good stations and one sensor fault on day 1
        *[{"sensor_id": s, "date": "2025-03-01", "pm25": 40.0 + s, "observed_hours": 24} for s in range(5)],
        {"sensor_id": 9, "date": "2025-03-01", "pm25": 999.0, "observed_hours": 24},
        # day 2: only four stations with enough hours
        *[{"sensor_id": s, "date": "2025-03-02", "pm25": 50.0, "observed_hours": 24} for s in range(4)],
        {"sensor_id": 4, "date": "2025-03-02", "pm25": 50.0, "observed_hours": 5},
    ])
    city = M.city_series(pm, start="2025-03-01")
    assert city.loc["2025-03-01", "pm25"] == pytest.approx(42.5)  # median of 40..44 and 999
    assert np.isnan(city.loc["2025-03-02", "pm25"])
    assert city.loc["2025-03-02", "n_stations"] == 4


def test_features_never_look_past_the_issue_morning():
    pm = _pm(60)
    city = M.city_series(pm, start="2025-03-01")
    w = _weather(city.index)
    f = M.build_features(city, w, w, horizon=2)
    D = pd.Timestamp("2025-04-10")
    row = f.loc[D]
    # the latest PM2.5 the job may use on the morning of D is D-1
    assert row["pm_lag1"] == city.loc[D - pd.Timedelta(days=1), "pm25"]
    assert row["target_date"] == D + pd.Timedelta(days=1)
    assert row["y"] == city.loc[D + pd.Timedelta(days=1), "pm25"]
    # changing anything from D onwards must not change the features for D
    city2 = city.copy()
    city2.loc[city2.index >= D, "pm25"] = 500.0
    f2 = M.build_features(city2, w, w, horizon=2)
    cols = M.feature_columns(f)
    pd.testing.assert_series_equal(f.loc[D, cols], f2.loc[D, cols], check_names=False)


def test_walk_forward_trains_only_on_measured_past():
    pm = _pm(330)
    city = M.city_series(pm, start="2025-03-01")
    w = _weather(city.index)
    f = M.build_features(city, w, w, horizon=2)
    preds, folds = M.walk_forward(f, "2025-11", min_train=100)
    assert folds, "expected at least one fold"
    for fo in folds:
        first_day = pd.Period(fo.month).start_time
        assert fo.n_train == int((f["y"].notna() & f["pm_lag1"].notna() & (f["target_date"] < first_day)).sum())
    assert preds["lgbm"].notna().all()


def _setup_live(tmp_path, monkeypatch, live_err: float):
    monkeypatch.setattr(config, "PM25_CSV", tmp_path / "pm.csv")
    monkeypatch.setattr(config, "FORECASTS_CSV", tmp_path / "forecasts.csv")
    meta = {"version": "t", "trained_through": "t", "backtest_test_mae": 5.0,
            "backtest_mae_by_month": {str(m): 5.0 for m in range(1, 13)}}
    monkeypatch.setattr(forecast, "load_model", lambda: (None, meta))
    pm = _pm(40, start="2026-11-01")
    pm.to_csv(config.PM25_CSV, index=False)
    city = M.city_series(pm, start="2026-11-01")
    rows = []
    for d in city.index[5:35]:
        y = city.loc[d, "pm25"]
        rows.append({"issued": (d - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                     "target_date": d.strftime("%Y-%m-%d"),
                     "forecast": y + live_err, "persistence": y + 10.0})
    pd.DataFrame(rows).to_csv(config.FORECASTS_CSV, index=False)


def test_no_drift_alert_when_live_error_matches_backtest(tmp_path, monkeypatch):
    _setup_live(tmp_path, monkeypatch, live_err=5.0)
    st = forecast.drift_status()
    assert st["alert"] is False and st["live_mae"] == pytest.approx(5.0)


def test_drift_alert_when_live_error_is_far_above_backtest(tmp_path, monkeypatch):
    _setup_live(tmp_path, monkeypatch, live_err=9.0)  # 1.8x the backtest level
    st = forecast.drift_status()
    assert st["alert"] is True
    assert any("backtest level" in r for r in st["reasons"])


def test_drift_alert_when_model_is_worse_than_persistence(tmp_path, monkeypatch):
    _setup_live(tmp_path, monkeypatch, live_err=7.0)  # under 1.5x the backtest and better than persistence (off by 10)
    st = forecast.drift_status()
    assert st["alert"] is False
    _setup_live(tmp_path, monkeypatch, live_err=-12.0)
    st = forecast.drift_status()
    assert st["alert"] is True
    assert any("persistence" in r for r in st["reasons"])


def test_deployed_backtest_numbers_are_consistent():
    bt = json.loads((config.RESULTS_DIR / "backtest.json").read_text())
    t = bt["horizons"]["2"]["test"]
    assert t["mae_lgbm"] < t["mae_persistence"]
    assert t["gain_vs_persistence"] == pytest.approx(1 - t["mae_lgbm"] / t["mae_persistence"], abs=1e-3)
