"""The live side: train the deployed model, issue a forecast each morning, score
past forecasts against what was measured, and decide whether to raise a drift alert."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from airsense import config, model as M

HORIZON = 2  # forecast for tomorrow, issued on the morning of today
MODEL_FILE = config.MODELS_DIR / "lgbm_next_day.txt"
META_FILE = config.MODELS_DIR / "lgbm_next_day.json"

# Drift alert: over the last WINDOW scored forecasts (at least MIN_SCORED), raise an
# alert if live MAE is above ALERT_RATIO times what the backtest saw for the same
# calendar months, or if the model is doing worse than plain persistence.
WINDOW = 30
MIN_SCORED = 14
ALERT_RATIO = 1.5


def _inputs():
    pm = pd.read_csv(config.PM25_CSV)
    w = pd.read_csv(config.WEATHER_CSV)
    fc = pd.read_csv(config.WEATHER_FC_DAY2_CSV)
    return M.city_series(pm), w, fc


def train(today: date) -> dict:
    """Fit on every day measured so far and save the model with what the backtest
    expects its error to be in each calendar month."""
    city, w, fc = _inputs()
    f = M.build_features(city, w, fc, HORIZON)
    f = f[f["target_date"] < pd.Timestamp(today)]
    model, cols = M.fit(f)
    config.MODELS_DIR.mkdir(exist_ok=True)
    model.booster_.save_model(str(MODEL_FILE))
    bt = json.loads((config.RESULTS_DIR / "backtest.json").read_text())
    preds = pd.read_csv(config.RESULTS_DIR / "backtest_predictions.csv", parse_dates=["target_date"])
    preds = preds[preds["horizon"] == HORIZON]
    month_mae = (
        preds.assign(err=(preds["y"] - preds["lgbm"]).abs(), m=preds["target_date"].dt.month)
        .groupby("m")["err"].mean().round(3)
    )
    meta = {
        "version": today.isoformat(),
        "trained_on_rows": int(f["y"].notna().sum()),
        "trained_through": str(f.loc[f["y"].notna(), "target_date"].max().date()),
        "features": cols,
        "target": M.TARGET,
        "params": M.LGB_PARAMS,
        "horizon": HORIZON,
        "backtest_test_mae": bt["horizons"][str(HORIZON)]["test"]["mae_lgbm"],
        "backtest_mae_by_month": {int(k): float(v) for k, v in month_mae.items()},
    }
    META_FILE.write_text(json.dumps(meta, indent=2))
    return meta


def load_model():
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(MODEL_FILE))
    meta = json.loads(META_FILE.read_text())
    return booster, meta


def issue(today: date) -> dict | None:
    """Forecast tomorrow's city PM2.5 and append it to data/forecasts.csv."""
    city, w, fc = _inputs()
    f = M.build_features(city, w, fc, HORIZON, issue_days=pd.DatetimeIndex([pd.Timestamp(today)]))
    row = f.iloc[0]
    if np.isnan(row["pm_lag1"]):
        print(f"no city PM2.5 for {today - timedelta(days=1)}; no forecast issued")
        return None
    booster, meta = load_model()
    z = booster.predict(f[meta["features"]])[0]
    pred = float(np.exp(z) * row["pm_lag1"]) if meta["target"] == "ratio" else float(np.expm1(z))
    out = {
        "issued": today.isoformat(),
        "target_date": str(row["target_date"].date()),
        "forecast": round(pred, 1),
        "persistence": round(float(row["pm_lag1"]), 1),
        "model_version": meta["version"],
        "weather_forecast_missing": int(row[[c for c in f.columns if c.startswith("fc_")]].isna().sum()),
    }
    from airsense import store

    store.upsert(config.FORECASTS_CSV, [out], ["issued"])
    return out


def scored() -> pd.DataFrame:
    """Past live forecasts joined with what was measured (only targets already measured)."""
    if not config.FORECASTS_CSV.exists():
        return pd.DataFrame()
    fc = pd.read_csv(config.FORECASTS_CSV, parse_dates=["issued", "target_date"])
    city = M.city_series(pd.read_csv(config.PM25_CSV))
    fc["measured"] = city["pm25"].reindex(fc["target_date"]).to_numpy()
    fc = fc[fc["measured"].notna()].copy()
    fc["err_model"] = (fc["forecast"] - fc["measured"]).abs()
    fc["err_persistence"] = (fc["persistence"] - fc["measured"]).abs()
    return fc.sort_values("target_date")


def drift_status(s: pd.DataFrame | None = None) -> dict:
    s = scored() if s is None else s
    _, meta = load_model()
    recent = s.tail(WINDOW)
    status = {"scored_forecasts": int(len(s)), "window": int(len(recent)), "alert": False, "reasons": []}
    if len(recent) < MIN_SCORED:
        status["state"] = f"warming up: {len(recent)} of {MIN_SCORED} scored forecasts needed"
        return status
    by_month = {int(k): v for k, v in meta["backtest_mae_by_month"].items()}
    expected = float(np.mean([by_month.get(m, meta["backtest_test_mae"]) for m in recent["target_date"].dt.month]))
    live = float(recent["err_model"].mean())
    pers = float(recent["err_persistence"].mean())
    status.update(live_mae=round(live, 2), expected_mae=round(expected, 2), persistence_mae=round(pers, 2))
    if live > ALERT_RATIO * expected:
        status["reasons"].append(f"live MAE {live:.1f} is above {ALERT_RATIO}x the backtest level {expected:.1f}")
    if live > pers:
        status["reasons"].append(f"model ({live:.1f}) is doing worse than persistence ({pers:.1f})")
    status["alert"] = bool(status["reasons"])
    status["state"] = "ALERT" if status["alert"] else "ok"
    return status
