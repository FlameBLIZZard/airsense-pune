"""City-level PM2.5 series, forecast features, and the walk-forward backtest.

Timing, which every feature respects: the job runs on the morning of issue day D.
It knows PM2.5 and observed weather up to D-1, and a weather forecast for the
target day. Horizon h means the target day is D-1+h: h=1 is today (D), h=2 is
tomorrow (D+1). The headline number is h=2, a genuine next-day forecast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# A station-day counts only if the station reported at least this many hours.
MIN_HOURS = 18
# The city value for a day needs at least this many stations, else it is missing.
MIN_STATIONS = 5
# Before this date only 1 to 3 old stations reported, so the city value is not comparable.
CITY_START = "2025-02-20"
# Walk-forward periods: settings are chosen on VALIDATION, the result is reported on TEST.
VALIDATION = ("2025-10", "2026-03")
TEST_FROM = "2026-04"

OBS_WEATHER = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "surface_pressure_mean",
]
FC_WEATHER = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "surface_pressure_mean",
]

# Chosen by scripts/backtest.py --tune on the validation months only (Oct 2025 to
# Mar 2026); the months after that were not looked at while choosing.
TARGET = "ratio"
LGB_PARAMS = dict(
    objective="l1",  # we are judged on MAE, so fit the median
    learning_rate=0.03,
    n_estimators=300,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=0,
    verbose=-1,
)


def city_series(pm: pd.DataFrame, start: str = CITY_START) -> pd.DataFrame:
    """Daily city PM2.5: the median over stations with enough hours that day.

    The median is used because single stations sometimes report sensor faults
    (values near 1000 µg/m³); one bad station cannot move a median of 5 or more.
    """
    df = pm.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["observed_hours"] >= MIN_HOURS) & df["pm25"].notna()]
    g = df.groupby("date")["pm25"]
    city = pd.DataFrame({"pm25": g.median(), "n_stations": g.size()})
    city.loc[city["n_stations"] < MIN_STATIONS, "pm25"] = np.nan
    full = pd.date_range(pd.Timestamp(start), city.index.max(), freq="D")
    city = city.reindex(full)
    city["n_stations"] = city["n_stations"].fillna(0).astype(int)
    city.index.name = "date"
    return city


def _daily(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    return out.set_index("date")[cols].sort_index()


def build_features(
    city: pd.DataFrame,
    weather_obs: pd.DataFrame,
    weather_fc: pd.DataFrame,
    horizon: int,
    issue_days: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """One row per issue day D. Columns: features, `target_date`, `y` (NaN if unknown).

    weather_fc must hold one forecast per target date (column `date`), made no
    later than the morning of the issue day.
    """
    pm = city["pm25"]
    if issue_days is None:
        issue_days = city.index + pd.Timedelta(days=1)
    D = pd.DatetimeIndex(issue_days)
    last = D - pd.Timedelta(days=1)  # latest day with a full PM2.5 reading
    target = last + pd.Timedelta(days=horizon)

    def at(series: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
        return series.reindex(days).to_numpy(dtype=float)

    f = pd.DataFrame(index=D)
    f.index.name = "issue_date"
    for k in range(1, 8):
        f[f"pm_lag{k}"] = at(pm, last - pd.Timedelta(days=k - 1))
    for w in (3, 7, 14, 28):
        roll = pm.rolling(w, min_periods=max(2, w // 2))
        f[f"pm_mean{w}"] = at(roll.mean(), last)
    f["pm_std7"] = at(pm.rolling(7, min_periods=4).std(), last)
    f["pm_max7"] = at(pm.rolling(7, min_periods=4).max(), last)
    f["pm_min7"] = at(pm.rolling(7, min_periods=4).min(), last)
    f["pm_diff1"] = f["pm_lag1"] - f["pm_lag2"]
    f["n_stations_lag1"] = at(city["n_stations"].astype(float), last)

    wo = _daily(weather_obs, OBS_WEATHER)
    for c in OBS_WEATHER:
        f[f"obs_{c}"] = at(wo[c], last)
    f["obs_rain3"] = at(wo["precipitation_sum"].rolling(3, min_periods=1).sum(), last)

    wf = _daily(weather_fc, FC_WEATHER)
    for c in FC_WEATHER:
        f[f"fc_{c}"] = at(wf[c], target)
    f["fc_dtemp"] = f["fc_temperature_2m_mean"] - f["obs_temperature_2m_mean"]
    f["fc_dwind"] = f["fc_wind_speed_10m_mean"] - f["obs_wind_speed_10m_mean"]
    f["fc_dpressure"] = f["fc_surface_pressure_mean"] - f["obs_surface_pressure_mean"]

    doy = target.day_of_year.to_numpy()
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["dow"] = target.day_of_week.to_numpy()

    f["target_date"] = target
    f["y"] = at(pm, target)
    return f


FEATURE_EXCLUDE = {"target_date", "y"}


def feature_columns(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c not in FEATURE_EXCLUDE]


def fit(train: pd.DataFrame, target: str = TARGET, params: dict | None = None):
    """target="ratio": learn log(y / last reading), i.e. the change from the latest
    day, so the model is not capped at levels it saw in training (trees cannot
    extrapolate). target="level": learn log(y) directly."""
    import lightgbm as lgb

    train = train[train["y"].notna() & train["pm_lag1"].notna()]
    cols = feature_columns(train)
    model = lgb.LGBMRegressor(**{**LGB_PARAMS, **(params or {})})
    model.fit(train[cols], _encode(train, train["y"], target))
    model.airsense_target = target
    return model, cols


def _encode(f: pd.DataFrame, y, target: str):
    if target == "ratio":
        return np.log(y) - np.log(f["pm_lag1"])
    return np.log1p(y)


def predict(model, cols: list[str], f: pd.DataFrame) -> np.ndarray:
    z = model.predict(f[cols])
    if model.airsense_target == "ratio":
        return np.exp(z + np.log(f["pm_lag1"].to_numpy(float)))
    return np.expm1(z)


@dataclass
class Fold:
    month: str
    n: int
    n_train: int
    mae_persistence: float
    mae_mean7: float
    mae_lgbm: float


def walk_forward(
    f: pd.DataFrame,
    first_test: str,
    last_test: str | None = None,
    min_train: int = 150,
    target: str = TARGET,
    params: dict | None = None,
) -> tuple[pd.DataFrame, list[Fold]]:
    """Refit at the start of every month and forecast that month.

    A training row is used only if its target day was already measured by the
    morning of the first day of the test month, so no fold ever sees its future.
    """
    f = f[f["y"].notna() & f["pm_lag1"].notna()].copy()
    months = pd.period_range(first_test, last_test or f.index.max(), freq="M")
    preds, folds = [], []
    for m in months:
        start, end = m.start_time, m.end_time.normalize()
        test = f[(f.index >= start) & (f.index <= end)]
        train = f[f["target_date"] < start]  # measured before the month's first issue morning
        if test.empty or len(train) < min_train:
            continue
        model, cols = fit(train, target, params)
        p = pd.DataFrame(
            {
                "target_date": test["target_date"],
                "y": test["y"],
                "persistence": test["pm_lag1"],
                "mean7": test["pm_mean7"].fillna(test["pm_lag1"]),
                "lgbm": predict(model, cols, test),
            },
            index=test.index,
        )
        preds.append(p)
        folds.append(
            Fold(
                month=str(m),
                n=len(p),
                n_train=len(train),
                mae_persistence=mae(p["y"], p["persistence"]),
                mae_mean7=mae(p["y"], p["mean7"]),
                mae_lgbm=mae(p["y"], p["lgbm"]),
            )
        )
    return pd.concat(preds), folds


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))
