"""Static dashboard for GitHub Pages: python -m airsense site --out site

Rebuilt by the pages workflow after every daily collect run, so the public page always shows
the latest measurement, tomorrow's forecast and the drift status. Same content as the
Streamlit dashboard (dashboard/app.py), without needing a server. Charts are Vega-Lite specs
rendered in the browser; only pandas is needed to build the page.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from airsense import config, forecast, model as M

COLORS = {"measured": "#8d99ae", "backtest forecast": "#d1495b", "live forecast": "#f4a261"}


def _records(df: pd.DataFrame) -> list[dict]:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return json.loads(out.to_json(orient="records"))


def _history_spec(city: pd.DataFrame, bt: pd.DataFrame, live: pd.DataFrame) -> dict:
    start = city.index.max() - pd.Timedelta(days=365)
    meas = city.loc[city.index >= start, ["pm25"]].reset_index().rename(columns={"date": "day", "pm25": "value"})
    meas["series"] = "measured"
    b = bt[bt["target_date"] >= start][["target_date", "lgbm"]].rename(columns={"target_date": "day", "lgbm": "value"})
    b["series"] = "backtest forecast"
    lv = live[["target_date", "forecast"]].rename(columns={"target_date": "day", "forecast": "value"})
    lv["series"] = "live forecast"
    data = _records(pd.concat([meas, b, lv]).dropna(subset=["value"]))
    color = {"field": "series", "type": "nominal", "title": None,
             "scale": {"domain": list(COLORS), "range": list(COLORS.values())},
             "legend": {"orient": "top"}}
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "width": "container", "height": 320, "data": {"values": data},
        "layer": [
            {"mark": {"type": "line", "strokeWidth": 1.6},
             "params": [{"name": "zoom", "select": "interval", "bind": "scales", "encodings": ["x"]}],
             "encoding": {"x": {"field": "day", "type": "temporal", "title": None},
                          "y": {"field": "value", "type": "quantitative", "title": "PM2.5, µg/m³"},
                          "color": color,
                          "tooltip": [{"field": "day", "type": "temporal"}, {"field": "series"},
                                      {"field": "value", "type": "quantitative", "format": ".1f"}]}},
            {"transform": [{"filter": "datum.series == 'live forecast'"}],
             "mark": {"type": "point", "filled": True, "size": 70},
             "encoding": {"x": {"field": "day", "type": "temporal"}, "y": {"field": "value", "type": "quantitative"},
                          "color": {**color, "legend": None}}},
        ],
    }


def _months_spec(months: pd.DataFrame) -> dict:
    long = months.melt("month", ["mae_persistence", "mae_lgbm"], var_name="method", value_name="mae")
    long["method"] = long["method"].map({"mae_persistence": "persistence", "mae_lgbm": "LightGBM"})
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "width": "container", "height": 220, "data": {"values": _records(long)},
        "mark": {"type": "bar"},
        "encoding": {
            "x": {"field": "month", "type": "ordinal", "title": None},
            "xOffset": {"field": "method"},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE, µg/m³"},
            "color": {"field": "method", "type": "nominal", "title": None, "legend": {"orient": "top"},
                      "scale": {"domain": ["persistence", "LightGBM"], "range": ["#8d99ae", "#d1495b"]}},
            "tooltip": [{"field": "month"}, {"field": "method"}, {"field": "mae", "format": ".2f"}],
        },
    }


def _table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape('' if pd.isna(v) else str(v))}</td>" for v in r) + "</tr>"
        for r in df.itertuples(index=False)
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def build(out: Path) -> Path:
    pm = pd.read_csv(config.PM25_CSV)
    city = M.city_series(pm)
    stations = pd.read_csv(config.STATIONS_CSV)
    bt = pd.read_csv(config.RESULTS_DIR / "backtest_predictions.csv", parse_dates=["issue_date", "target_date"])
    bt = bt[bt["horizon"] == forecast.HORIZON]
    bt_json = json.loads((config.RESULTS_DIR / "backtest.json").read_text())
    live = (pd.read_csv(config.FORECASTS_CSV, parse_dates=["issued", "target_date"])
            if config.FORECASTS_CSV.exists() else pd.DataFrame(columns=["issued", "target_date", "forecast", "persistence"]))
    runs = pd.read_csv(config.RUNS_CSV)
    scored = forecast.scored()
    drift = forecast.drift_status(scored)
    _, meta = forecast.load_model()

    latest_day = city["pm25"].last_valid_index()
    test = bt_json["horizons"][str(forecast.HORIZON)]["test"]
    months = pd.DataFrame(bt_json["horizons"][str(forecast.HORIZON)]["test_by_month"])
    nxt = live.sort_values("issued").iloc[-1] if len(live) else None

    cards = [
        (f"Measured {latest_day:%d %b %Y}", f"{city.loc[latest_day, 'pm25']:.0f} µg/m³",
         f"median of {int(city.loc[latest_day, 'n_stations'])} stations"),
    ]
    if nxt is not None:
        cards.append((f"Forecast for {nxt['target_date']:%d %b %Y}", f"{nxt['forecast']:.0f} µg/m³",
                      f"persistence says {nxt['persistence']:.0f}"))
    cards.append(("Backtest error (test months)", f"MAE {test['mae_lgbm']:.2f}",
                  f"{test['gain_vs_persistence']:.0%} below persistence ({test['mae_persistence']:.2f})"))
    if drift["alert"]:
        drift_card = ("Drift", "ALERT", "; ".join(drift["reasons"]), "alert")
    elif "live_mae" in drift:
        drift_card = ("Drift", "OK", f"live MAE {drift['live_mae']} vs expected {drift['expected_mae']}", "ok")
    else:
        drift_card = ("Drift check", "Warming up", drift["state"], "")
    cards_html = "".join(
        f'<div class="card"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div>'
        f'<div class="s">{html.escape(s)}</div></div>' for k, v, s in cards
    ) + (f'<div class="card {drift_card[3]}"><div class="k">{drift_card[0]}</div><div class="v">{drift_card[1]}</div>'
         f'<div class="s">{html.escape(drift_card[2])}</div></div>')

    if scored.empty:
        live_html = ("<p class='muted'>No live forecast has been scored yet. A forecast is scored once its target day "
                     "has been measured; the drift check starts after "
                     f"{forecast.MIN_SCORED} scored forecasts.</p>")
    else:
        recent = scored.tail(30)[["target_date", "forecast", "persistence", "measured", "err_model", "err_persistence"]]
        recent = recent.assign(target_date=recent["target_date"].dt.strftime("%Y-%m-%d")).round(1).iloc[::-1]
        live_html = _table(recent.rename(columns={"target_date": "day", "err_model": "model error",
                                                  "err_persistence": "persistence error"}))

    pm["date"] = pd.to_datetime(pm["date"])
    last = pm.sort_values("date").groupby("sensor_id").tail(1)
    st = stations.merge(last[["sensor_id", "date", "pm25"]], on="sensor_id", how="left")
    st = st.assign(date=st["date"].dt.strftime("%Y-%m-%d"))[["name", "provider", "date", "pm25"]]
    st = st.rename(columns={"date": "latest day", "pm25": "PM2.5"})
    months_tbl = months.rename(columns={"mae_persistence": "persistence MAE", "mae_lgbm": "LightGBM MAE",
                                        "train_rows": "training days"})
    built = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M IST")

    page = TEMPLATE.format(
        cards=cards_html,
        history=json.dumps(_history_spec(city, bt, live)),
        months=json.dumps(_months_spec(months)),
        months_table=_table(months_tbl),
        live=live_html,
        window=forecast.WINDOW, min_scored=forecast.MIN_SCORED, ratio=forecast.ALERT_RATIO,
        version=html.escape(str(meta["version"])), trained=html.escape(str(meta["trained_through"])),
        ci=f"{test['gain_95ci'][0]:.0%} to {test['gain_95ci'][1]:.0%}", days=test["days"],
        stations=_table(st), runs=_table(runs.tail(10).iloc[::-1]), built=built,
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AirSense Pune: next-day PM2.5 forecast</title>
<style>
  :root {{ --ink:#1f2430; --muted:#5f6675; --line:#e1e4ea; --bg:#f7f8fa; --ok:#2f7d32; --alert:#c62828; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--ink); background:var(--bg); }}
  main {{ max-width: 1040px; margin: 0 auto; padding: 28px 20px 48px; }}
  h1 {{ margin: 0 0 4px; font-size: 26px; }}
  h2 {{ margin: 32px 0 10px; font-size: 18px; }}
  .muted, .lede {{ color: var(--muted); }}
  .lede {{ margin: 0 0 20px; max-width: 80ch; }}
  .cards {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .card .k {{ color: var(--muted); font-size: 13px; }}
  .card .v {{ font-size: 26px; font-weight: 650; margin: 2px 0; font-variant-numeric: tabular-nums; }}
  .card .s {{ color: var(--muted); font-size: 13px; }}
  .card.ok .v {{ color: var(--ok); }} .card.alert .v {{ color: var(--alert); }}
  .panel {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .chart {{ width: 100%; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; background:#fff; }}
  th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); }}
  th {{ color: var(--muted); font-weight: 600; }}
  .scroll {{ overflow-x: auto; border:1px solid var(--line); border-radius:10px; }}
  footer {{ margin-top: 32px; color: var(--muted); font-size: 13px; }}
  a {{ color: #1d5fbf; }}
</style>
</head>
<body>
<main>
  <h1>AirSense Pune: next-day PM2.5</h1>
  <p class="lede">Every morning a GitHub Action collects yesterday's PM2.5 from the CPCB/MPCB stations within 25 km
    of Pune, checks the data, forecasts tomorrow's city-wide value with LightGBM and compares live error with the
    backtest. The city value is the median of the stations' daily means. This page is rebuilt after every run.</p>

  <div class="cards">{cards}</div>

  <h2>Measured vs forecast (last 12 months; drag to pan, scroll to zoom)</h2>
  <div class="panel"><div id="history" class="chart"></div></div>

  <h2>Backtest by month (test period, next-day forecasts)</h2>
  <p class="muted">Walk-forward: refit at the start of each month using only days already measured. Settings were
    chosen on Oct 2025 to Mar 2026 and not changed after. Over {days} test days the 95% interval for the gain over
    persistence is {ci} (block bootstrap over weeks).</p>
  <div class="panel"><div id="months" class="chart"></div></div>
  <div class="scroll" style="margin-top:10px">{months_table}</div>

  <h2>Live forecasts, scored</h2>
  <p class="muted">Alert rule: over the last {window} scored forecasts (at least {min_scored}), alert if the live MAE
    is more than {ratio}&times; the backtest MAE for the same calendar months, or if the model is worse than
    persistence. Model version {version}, trained through {trained}; it retrains on the 1st of each month.</p>
  {live}

  <h2>Stations</h2>
  <div class="scroll">{stations}</div>

  <h2>Collector runs</h2>
  <div class="scroll">{runs}</div>

  <footer>Built {built}. Data: OpenAQ (CPCB, MPCB) and Open-Meteo. Code:
    <a href="https://github.com/FlameBLIZZard/airsense-pune">github.com/FlameBLIZZard/airsense-pune</a></footer>
</main>
<script src="https://cdn.jsdelivr.net/npm/vega@5"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>
<script>
  const opts = {{ actions: false, renderer: "svg" }};
  vegaEmbed("#history", {history}, opts);
  vegaEmbed("#months", {months}, opts);
</script>
</body>
</html>
"""
