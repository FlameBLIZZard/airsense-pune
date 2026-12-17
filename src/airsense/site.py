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

# Palette shared with the portfolio: ink for what was measured, green for the model, grey for the baseline.
COLORS = {"measured": "#0A0A0A", "backtest forecast": "#16A34A", "live forecast": "#22C55E"}
FONT = "IBM Plex Sans, Segoe UI, system-ui, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, monospace"
VEGA_CONFIG = {
    "font": FONT,
    "view": {"stroke": None},
    "axis": {"labelFont": MONO, "labelFontSize": 11, "labelColor": "#5C5C5C", "titleFont": MONO, "titleFontSize": 11,
             "titleFontWeight": 500, "titleColor": "#0A0A0A", "domainColor": "#0A0A0A", "domainWidth": 2,
             "tickColor": "#0A0A0A", "gridColor": "#E5E5E5"},
    "legend": {"labelFont": MONO, "labelFontSize": 11, "symbolStrokeWidth": 3},
}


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
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json", "config": VEGA_CONFIG,
        "width": "container", "height": 340, "data": {"values": data},
        "layer": [
            {"mark": {"type": "line", "strokeWidth": 1.8},
             "params": [{"name": "zoom", "select": "interval", "bind": "scales", "encodings": ["x"]}],
             "encoding": {"x": {"field": "day", "type": "temporal", "title": None},
                          "y": {"field": "value", "type": "quantitative", "title": "PM2.5, µg/m³"},
                          "color": color,
                          "tooltip": [{"field": "day", "type": "temporal"}, {"field": "series"},
                                      {"field": "value", "type": "quantitative", "format": ".1f"}]}},
            {"transform": [{"filter": "datum.series == 'live forecast'"}],
             "mark": {"type": "square", "filled": True, "size": 120, "stroke": "#0A0A0A", "strokeWidth": 2},
             "encoding": {"x": {"field": "day", "type": "temporal"}, "y": {"field": "value", "type": "quantitative"},
                          "color": {**color, "legend": None}}},
        ],
    }


def _months_spec(months: pd.DataFrame) -> dict:
    long = months.melt("month", ["mae_persistence", "mae_lgbm"], var_name="method", value_name="mae")
    long["method"] = long["method"].map({"mae_persistence": "persistence", "mae_lgbm": "LightGBM"})
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json", "config": VEGA_CONFIG,
        "width": "container", "height": 240, "data": {"values": _records(long)},
        "mark": {"type": "bar", "stroke": "#0A0A0A", "strokeWidth": 1.5},
        "encoding": {
            "x": {"field": "month", "type": "ordinal", "title": None},
            "xOffset": {"field": "method"},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE, µg/m³"},
            "color": {"field": "method", "type": "nominal", "title": None, "legend": {"orient": "top"},
                      "scale": {"domain": ["persistence", "LightGBM"], "range": ["#E5E5E5", "#22C55E"]}},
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

    pm_now = f"{city.loc[latest_day, 'pm25']:.0f}"
    cards = [("", f"Measured · {latest_day:%d %b}", pm_now, "µg/m³",
              f"median of {int(city.loc[latest_day, 'n_stations'])} stations")]
    if nxt is not None:
        cards.append(("green", f"Forecast · {nxt['target_date']:%d %b}", f"{nxt['forecast']:.0f}", "µg/m³",
                      f"persistence says {nxt['persistence']:.0f}"))
    cards.append(("ink", "Backtest · test months", f"{test['gain_vs_persistence']:.0%}", "lower error",
                  f"MAE {test['mae_lgbm']:.2f} vs persistence {test['mae_persistence']:.2f}"))
    if drift["alert"]:
        cards.append(("ink", "Drift check", "ALERT", "", "; ".join(drift["reasons"])))
    elif "live_mae" in drift:
        cards.append(("green", "Drift check", "OK", "", f"live MAE {drift['live_mae']} vs expected {drift['expected_mae']}"))
    else:
        cards.append(("", "Drift check", "Warming up", "", drift["state"]))
    cards_html = "".join(
        f'<div class="card brut {cls}"><div class="k">{html.escape(k)}</div>'
        f'<div class="v{" long" if len(v) > 5 else ""}">{html.escape(v)}<small>{html.escape(u)}</small></div><div class="s">{html.escape(sub)}</div></div>'
        for cls, k, v, u, sub in cards
    )

    if scored.empty:
        live_html = ("<p class='muted brut' style='padding:16px 18px;max-width:none'>No live forecast has been scored yet. A forecast is scored once its target day "
                     "has been measured; the drift check starts after "
                     f"{forecast.MIN_SCORED} scored forecasts.</p>")
    else:
        recent = scored.tail(30)[["target_date", "forecast", "persistence", "measured", "err_model", "err_persistence"]]
        recent = recent.assign(target_date=recent["target_date"].dt.strftime("%Y-%m-%d")).round(1).iloc[::-1]
        live_html = "<div class='scroll'>" + _table(recent.rename(columns={"target_date": "day", "err_model": "model error",
                                                  "err_persistence": "persistence error"})) + "</div>"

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
<title>AirSense Pune · Aditya Bhoite</title>
<meta name="theme-color" content="#FFFFFF">
<meta name="description" content="Next-day PM2.5 forecast for Pune, issued every morning and scored against what was measured.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Anek+Devanagari:wdth,wght@75..125,400..800&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  /* Theme shared with Aditya Bhoite's portfolio: white paper, ink, one green; 3px ink blocks with hard shadows. */
  :root {{ --paper:#FFFFFF; --ink:#0A0A0A; --ink-2:#5C5C5C; --soft:#E5E5E5; --well:#F4F4F4;
          --green:#22C55E; --green-ink:#15803D; --green-wash:#DCFCE7; --ease:cubic-bezier(0.22,1,0.36,1);
          --display:"Anek Devanagari","Noto Sans Devanagari",system-ui,sans-serif;
          --sans:"IBM Plex Sans","Segoe UI",Roboto,system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace; }}
  * {{ box-sizing: border-box; }}
  html {{ background: var(--paper); }}
  body {{ margin:0; font: 400 1.0625rem/1.6 var(--sans); color:var(--ink); background:var(--paper); -webkit-font-smoothing: antialiased; }}
  ::selection {{ background: var(--green); color: var(--ink); }}
  :focus-visible {{ outline: 2px solid var(--green-ink); outline-offset: 3px; }}
  a {{ color: inherit; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 0 20px; }}
  .bar {{ border-bottom: 3px solid var(--ink); }}
  .bar .wrap {{ display:flex; align-items:center; justify-content:space-between; gap:16px; height:60px; }}
  .me {{ font: 800 1.35rem/1 var(--display); text-decoration:none; font-variation-settings: 'wdth' 110; }}
  .nav {{ display:flex; gap:18px; font: 500 0.8125rem/1 var(--mono); text-transform: uppercase; }}
  .nav a {{ text-decoration:none; position:relative; }}
  .nav a::after {{ content:''; position:absolute; left:0; right:0; bottom:-4px; height:2px; background:var(--green);
                  transform:scaleX(0); transform-origin:left; transition: transform 160ms var(--ease); }}
  .nav a:hover::after, .nav a[aria-current]::after {{ transform:scaleX(1); }}
  .tags {{ display:flex; flex-wrap:wrap; gap:10px; margin: 40px 0 8px; }}
  .tag {{ display:inline-flex; align-items:center; gap:6px; border:2px solid var(--ink); padding:2px 8px;
         font: 500 0.8125rem/1.3 var(--mono); text-transform:uppercase; }}
  .tag.live {{ background: var(--green); }}
  .dot {{ width:8px; height:8px; background: var(--ink); display:inline-block; animation: blink 1.6s steps(2) infinite; }}
  @keyframes blink {{ 50% {{ opacity: .2; }} }}
  h1 {{ font: 800 clamp(3.2rem, 10vw, 8rem)/0.85 var(--display); letter-spacing:-0.03em; margin: 22px 0 0;
       font-variation-settings: 'wdth' 125; }}
  h2 {{ font: 700 clamp(1.6rem, 3vw, 2.3rem)/1.05 var(--display); margin: 72px 0 14px; }}
  h2 .num {{ font: 500 0.8125rem/1 var(--mono); vertical-align: middle; margin-right: 10px; color: var(--ink-2); }}
  .lede {{ font-size: 1.2rem; line-height:1.5; max-width: 60ch; margin: 18px 0 40px; }}
  .lede mark {{ background: var(--green); color: var(--ink); padding: 0 4px; }}
  .muted {{ color: var(--ink-2); max-width: 75ch; }}
  .brut {{ border:3px solid var(--ink); box-shadow: 8px 8px 0 var(--ink); background: var(--paper); }}
  .cards {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 24px; }}
  .card {{ padding: 16px 18px; }}
  .card:nth-child(odd) {{ transform: rotate(-0.6deg); }} .card:nth-child(even) {{ transform: rotate(0.6deg); }}
  .card.green {{ background: var(--green); }}
  .card.ink {{ background: var(--ink); color: var(--paper); box-shadow: 8px 8px 0 var(--green); }}
  .card.ink .v {{ color: var(--green); }}
  .card .k {{ font: 500 0.75rem/1.3 var(--mono); text-transform: uppercase; opacity: .8; }}
  .card .v {{ font: 800 3.2rem/1 var(--display); margin: 10px 0 4px; font-variant-numeric: tabular-nums; }}
  .card .v.long {{ font-size: 2.3rem; }}
  .card .v small {{ font: 500 0.8125rem/1 var(--mono); margin-left: 8px; text-transform: uppercase; }}
  .card .s {{ font-size: 0.9rem; opacity: .85; }}
  .panel {{ padding: 18px; }}
  .chart {{ width: 100%; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.95rem; background: var(--paper); }}
  th, td {{ text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--soft); }}
  th {{ font: 500 0.75rem/1.3 var(--mono); text-transform: uppercase; background: var(--ink); color: var(--paper); border: 0; }}
  td {{ font-variant-numeric: tabular-nums; }}
  tbody tr:hover {{ background: var(--green-wash); }}
  .scroll {{ overflow-x: auto; border: 3px solid var(--ink); }}
  .split {{ display:grid; grid-template-columns: 1fr 1fr; gap: 36px; }}
  @media (max-width: 820px) {{ .split {{ grid-template-columns: 1fr; }} }}
  footer {{ margin: 80px 0 40px; padding-top: 20px; border-top: 3px solid var(--ink); display:flex; flex-wrap:wrap;
           justify-content:space-between; align-items:center; gap:16px; font: 500 0.8125rem/1.4 var(--mono); text-transform:uppercase; }}
  .bbtn {{ display:inline-flex; align-items:center; gap:8px; border:3px solid var(--ink); box-shadow:5px 5px 0 var(--ink);
          background: var(--ink); color: var(--green); padding: 10px 18px; text-decoration:none;
          font: 500 0.875rem/1 var(--mono); text-transform: uppercase;
          transition: transform 120ms var(--ease), box-shadow 120ms var(--ease); }}
  .bbtn:hover {{ transform: translate(-3px,-3px); box-shadow: 8px 8px 0 var(--ink); }}
  .bbtn:active {{ transform: translate(4px,4px); box-shadow: 0 0 0 var(--ink); }}
  @media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
</style>
</head>
<body>
<header class="bar"><div class="wrap">
  <a class="me" href="https://flameblizzard.github.io/">Aditya Bhoite</a>
  <nav class="nav" aria-label="Projects">
    <a href="https://flameblizzard.github.io/leaflens/">LeafLens</a>
    <a href="https://flameblizzard.github.io/airsense-pune/" aria-current="page">AirSense</a>
    <a href="https://flameblizzard.github.io/#work">All projects</a>
    <a href="https://github.com/FlameBLIZZard">GitHub ↗</a>
  </nav>
</div></header>
<main class="wrap">
  <div class="tags">
    <span class="tag live"><span class="dot"></span>Live · updated daily</span>
    <span class="tag">Time series</span>
    <span class="tag">MLOps</span>
  </div>
  <h1>AirSense Pune</h1>
  <p class="lede">Every morning at 9 a GitHub Action collects yesterday's PM2.5 from the government stations around Pune,
    checks the data, and forecasts <mark>tomorrow's</mark> city-wide value with LightGBM. Then it scores past forecasts against
    what was measured, and raises an alert if the model drifts.</p>

  <div class="cards">{cards}</div>

  <h2><span class="num">01</span>Measured vs forecast</h2>
  <p class="muted">Last 12 months. Ink is what the stations measured; green is the model. Drag to pan, scroll to zoom.</p>
  <div class="brut panel"><div id="history" class="chart"></div></div>

  <h2><span class="num">02</span>Does it beat "tomorrow = today"?</h2>
  <p class="muted">Walk-forward backtest: refit at the start of each month using only days already measured. Settings were
    chosen on Oct 2025 to Mar 2026 and not changed after. Over {days} test days the 95% interval for the gain over
    persistence is {ci} (block bootstrap over weeks).</p>
  <div class="brut panel"><div id="months" class="chart"></div></div>
  <div class="scroll" style="margin-top:28px">{months_table}</div>

  <h2><span class="num">03</span>Live forecasts, scored</h2>
  <p class="muted">Alert rule: over the last {window} scored forecasts (at least {min_scored}), alert if the live MAE is
    more than {ratio}&times; the backtest MAE for the same calendar months, or if the model is worse than persistence.
    Model version {version}, trained through {trained}; it retrains on the 1st of each month.</p>
  {live}

  <div class="split">
    <div><h2><span class="num">04</span>Stations</h2><div class="scroll">{stations}</div></div>
    <div><h2><span class="num">05</span>Collector runs</h2><div class="scroll">{runs}</div></div>
  </div>

  <footer>
    <span>Built {built} · data: OpenAQ (CPCB, MPCB), Open-Meteo · by Aditya Bhoite</span>
    <a class="bbtn" href="https://github.com/FlameBLIZZard/airsense-pune">Read the code ↗</a>
  </footer>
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
