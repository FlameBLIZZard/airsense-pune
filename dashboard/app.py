"""AirSense Pune dashboard: uv run --group dashboard streamlit run dashboard/app.py"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from airsense import config, forecast, model as M

st.set_page_config(page_title="AirSense Pune", layout="wide")


@st.cache_data(ttl=600)
def load():
    pm = pd.read_csv(config.PM25_CSV)
    city = M.city_series(pm)
    stations = pd.read_csv(config.STATIONS_CSV)
    bt = pd.read_csv(config.RESULTS_DIR / "backtest_predictions.csv", parse_dates=["issue_date", "target_date"])
    bt = bt[bt["horizon"] == forecast.HORIZON]
    bt_json = json.loads((config.RESULTS_DIR / "backtest.json").read_text())
    live = (
        pd.read_csv(config.FORECASTS_CSV, parse_dates=["issued", "target_date"])
        if config.FORECASTS_CSV.exists()
        else pd.DataFrame(columns=["issued", "target_date", "forecast", "persistence"])
    )
    runs = pd.read_csv(config.RUNS_CSV)
    return pm, city, stations, bt, bt_json, live, runs


pm, city, stations, bt, bt_json, live, runs = load()
scored = forecast.scored()
drift = forecast.drift_status(scored)
_, meta = forecast.load_model()

st.title("AirSense Pune: next-day PM2.5")
st.caption(
    "City value = median of the daily means of all CPCB/MPCB stations within 25 km of Pune "
    f"that reported at least {M.MIN_HOURS} hours (a day needs {M.MIN_STATIONS}+ stations). "
    "Forecasts are issued each morning for the next day."
)

latest_day = city["pm25"].last_valid_index()
nxt = live.sort_values("issued").iloc[-1] if len(live) else None
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Measured {latest_day:%d %b}", f"{city.loc[latest_day, 'pm25']:.0f} µg/m³",
          help=f"{city.loc[latest_day, 'n_stations']} stations")
if nxt is not None:
    c2.metric(f"Forecast for {nxt['target_date']:%d %b}", f"{nxt['forecast']:.0f} µg/m³",
              f"{nxt['forecast'] - nxt['persistence']:+.0f} vs persistence", delta_color="inverse")
test = bt_json["horizons"][str(forecast.HORIZON)]["test"]
c3.metric("Backtest MAE (test months)", f"{test['mae_lgbm']:.2f}",
          f"{-test['gain_vs_persistence']:.1%} vs persistence {test['mae_persistence']:.2f}", delta_color="inverse")
if drift["alert"]:
    c4.error("Drift alert\n\n" + "\n\n".join(drift["reasons"]))
elif "live_mae" in drift:
    c4.success(f"No drift: live MAE {drift['live_mae']} vs expected {drift['expected_mae']}")
else:
    c4.info(f"Drift check {drift['state']}")

st.subheader("Measured vs forecast")
days = st.slider("Days shown", 30, 400, 120, step=10)
start = city.index.max() - pd.Timedelta(days=days)
meas = city.loc[city.index >= start, ["pm25"]].reset_index().rename(columns={"date": "day", "pm25": "value"})
meas["series"] = "measured"
b = bt[bt["target_date"] >= start][["target_date", "lgbm"]].rename(columns={"target_date": "day", "lgbm": "value"})
b["series"] = "backtest forecast"
l = live[live["target_date"] >= start][["target_date", "forecast"]].rename(columns={"target_date": "day", "forecast": "value"})
l["series"] = "live forecast"
chart_df = pd.concat([meas, b, l])
colors = alt.Scale(domain=["measured", "backtest forecast", "live forecast"], range=["#8d99ae", "#d1495b", "#f4a261"])
line = alt.Chart(chart_df).mark_line(strokeWidth=1.6).encode(
    x=alt.X("day:T", title=None), y=alt.Y("value:Q", title="PM2.5, µg/m³"),
    color=alt.Color("series:N", scale=colors, title=None),
    tooltip=["day:T", "series:N", alt.Tooltip("value:Q", format=".1f")],
)
pts = alt.Chart(chart_df[chart_df["series"] == "live forecast"]).mark_point(filled=True, size=60).encode(
    x="day:T", y="value:Q", color=alt.Color("series:N", scale=colors, legend=None)
)
st.altair_chart((line + pts).properties(height=340), use_container_width=True)

st.subheader("Live error vs backtest")
left, right = st.columns([2, 1])
with left:
    if scored.empty:
        st.info("No live forecast has been scored yet: a forecast is scored once its target day has been measured.")
    else:
        sc = scored.copy()
        sc["live MAE (30-day)"] = sc["err_model"].rolling(forecast.WINDOW, min_periods=1).mean()
        sc["persistence MAE (30-day)"] = sc["err_persistence"].rolling(forecast.WINDOW, min_periods=1).mean()
        by_month = {int(k): v for k, v in meta["backtest_mae_by_month"].items()}
        sc["expected (backtest)"] = sc["target_date"].dt.month.map(by_month)
        sc["alert line"] = forecast.ALERT_RATIO * sc["expected (backtest)"]
        long = sc.melt("target_date", ["live MAE (30-day)", "persistence MAE (30-day)", "expected (backtest)", "alert line"])
        st.altair_chart(
            alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("target_date:T", title=None), y=alt.Y("value:Q", title="MAE, µg/m³"),
                color=alt.Color("variable:N", title=None),
                strokeDash=alt.condition(alt.datum.variable == "alert line", alt.value([4, 4]), alt.value([1, 0])),
            ).properties(height=260),
            use_container_width=True,
        )
with right:
    st.markdown(
        f"""
**Alert rule.** Over the last {forecast.WINDOW} scored forecasts (at least {forecast.MIN_SCORED}),
alert if live MAE is more than **{forecast.ALERT_RATIO}×** the backtest MAE for the same
calendar months, or if the model is worse than persistence. The daily GitHub Action runs
the same check (`python -m airsense drift`) and fails on an alert, which emails the owner.

Scored live forecasts: **{drift['scored_forecasts']}** · model version **{meta['version']}**
(trained through {meta['trained_through']}, retrained on the 1st of each month).
"""
    )

st.subheader("Backtest by month (test period)")
months = pd.DataFrame(bt_json["horizons"][str(forecast.HORIZON)]["test_by_month"])
st.dataframe(months, hide_index=True, use_container_width=True)

st.subheader("Stations")
pm["date"] = pd.to_datetime(pm["date"])
last = pm.sort_values("date").groupby("sensor_id").tail(1)
s = stations.merge(last[["sensor_id", "date", "pm25", "observed_hours"]], on="sensor_id", how="left")
st.map(s.rename(columns={"lat": "latitude", "lon": "longitude"})[["latitude", "longitude"]], size=300)
st.dataframe(
    s[["name", "provider", "date", "pm25", "observed_hours"]].rename(columns={"date": "latest day", "pm25": "PM2.5"}),
    hide_index=True, use_container_width=True,
)

st.subheader("Collector runs")
st.dataframe(runs.tail(15).iloc[::-1], hide_index=True, use_container_width=True)
