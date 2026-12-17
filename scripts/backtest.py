"""Walk-forward backtest, tracked in MLflow.

    uv run --group train python scripts/backtest.py --tune   # grid on validation months only
    uv run --group train python scripts/backtest.py          # final numbers on the test months

Every configuration is one MLflow run (local store in ./mlruns, open it with
`uv run --group train mlflow ui`). The final numbers are also written to
results/backtest.json, so they can be read without MLflow.
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from airsense import config, model as M

RESULTS = config.RESULTS_DIR


def load():
    pm = pd.read_csv(config.PM25_CSV)
    w = pd.read_csv(config.WEATHER_CSV)
    fc = pd.read_csv(config.WEATHER_FC_DAY2_CSV)
    return M.city_series(pm), w, fc


def block_bootstrap_gain(p: pd.DataFrame, block: int = 7, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the relative MAE gain over persistence, resampling whole weeks
    so that day-to-day correlation does not make the interval look too narrow."""
    rng = np.random.default_rng(seed)
    e_l = np.abs(p["y"] - p["lgbm"]).to_numpy()
    e_p = np.abs(p["y"] - p["persistence"]).to_numpy()
    starts = np.arange(0, len(p) - block + 1)
    k = int(np.ceil(len(p) / block))
    gains = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, k)])[: len(p)]
        gains.append(1 - e_l[idx].mean() / e_p[idx].mean())
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def tune(city, w, fc):
    import mlflow

    mlflow.set_experiment("airsense-tune-validation")
    f = M.build_features(city, w, fc, horizon=2)
    rows = []
    grid = itertools.product(["level", "ratio"], [7, 15, 31], [300, 600, 1200], [10, 20, 40])
    for target, leaves, trees, mcs in grid:
        params = dict(num_leaves=leaves, n_estimators=trees, min_child_samples=mcs)
        p, _ = M.walk_forward(f, *M.VALIDATION, target=target, params=params)
        score = M.mae(p["y"], p["lgbm"])
        with mlflow.start_run(run_name=f"{target}-l{leaves}-t{trees}-m{mcs}"):
            mlflow.log_params({"target": target, **params, "horizon": 2})
            mlflow.log_metric("val_mae", score)
            mlflow.log_metric("val_mae_persistence", M.mae(p["y"], p["persistence"]))
        rows.append({"target": target, **params, "val_mae": round(score, 3)})
    df = pd.DataFrame(rows).sort_values("val_mae")
    df.to_csv(RESULTS / "tuning_validation.csv", index=False)
    print(df.head(10).to_string(index=False))
    print(f"persistence on validation: {M.mae(p['y'], p['persistence']):.3f}")


def final(city, w, fc):
    import mlflow

    mlflow.set_experiment("airsense-backtest")
    out = {"validation_months": list(M.VALIDATION), "test_from": M.TEST_FROM,
           "target": M.TARGET, "params": M.LGB_PARAMS, "horizons": {}}
    all_preds = []
    for h in (1, 2):
        f = M.build_features(city, w, fc, horizon=h)
        p, folds = M.walk_forward(f, M.VALIDATION[0])
        p["horizon"] = h
        all_preds.append(p)
        test = p[p.index >= M.TEST_FROM]
        val = p[p.index < M.TEST_FROM]
        res = {}
        for name, part in (("validation", val), ("test", test)):
            res[name] = {
                "days": int(len(part)),
                "first_issue": str(part.index.min().date()),
                "last_issue": str(part.index.max().date()),
                "mae_persistence": round(M.mae(part["y"], part["persistence"]), 3),
                "mae_mean7": round(M.mae(part["y"], part["mean7"]), 3),
                "mae_lgbm": round(M.mae(part["y"], part["lgbm"]), 3),
            }
            res[name]["gain_vs_persistence"] = round(
                1 - res[name]["mae_lgbm"] / res[name]["mae_persistence"], 4
            )
        lo, hi = block_bootstrap_gain(test)
        res["test"]["gain_95ci"] = [round(lo, 4), round(hi, 4)]
        res["test_by_month"] = [
            {"month": fo.month, "days": fo.n, "train_rows": fo.n_train,
             "mae_persistence": round(fo.mae_persistence, 3), "mae_lgbm": round(fo.mae_lgbm, 3)}
            for fo in folds if fo.month >= M.TEST_FROM
        ]
        out["horizons"][str(h)] = res
        with mlflow.start_run(run_name=f"final-h{h}"):
            mlflow.log_params({"horizon": h, "target": M.TARGET, **M.LGB_PARAMS})
            for part in ("validation", "test"):
                for k, v in res[part].items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{part}_{k}", v)
            for i, fo in enumerate(folds):
                mlflow.log_metric("fold_mae_lgbm", fo.mae_lgbm, step=i)
                mlflow.log_metric("fold_mae_persistence", fo.mae_persistence, step=i)
        t = res["test"]
        print(f"h={h}: test {t['days']} days, persistence {t['mae_persistence']:.2f}, "
              f"7-day mean {t['mae_mean7']:.2f}, LightGBM {t['mae_lgbm']:.2f}, "
              f"gain {t['gain_vs_persistence']:.1%} (95% CI {lo:.1%} to {hi:.1%})")
    preds = pd.concat(all_preds)
    preds.index.name = "issue_date"
    preds.round(2).to_csv(RESULTS / "backtest_predictions.csv")
    (RESULTS / "backtest.json").write_text(json.dumps(out, indent=2))
    plot(preds)


def plot(preds: pd.DataFrame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = preds[(preds["horizon"] == 2)].set_index("target_date").sort_index()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(p.index, p["y"], color="#222", lw=1.4, label="measured (city median)")
    ax.plot(p.index, p["persistence"], color="#999", lw=1, ls="--", label="persistence")
    ax.plot(p.index, p["lgbm"], color="#d1495b", lw=1.2, label="LightGBM")
    ax.axvspan(p.index.min(), pd.Timestamp(M.TEST_FROM + "-02"), color="#eee", zorder=0)
    ax.text(p.index.min(), ax.get_ylim()[1] * 0.93, "  validation", color="#666")
    ax.text(pd.Timestamp(M.TEST_FROM + "-05"), ax.get_ylim()[1] * 0.93, "test", color="#666")
    ax.set_ylabel("PM2.5, µg/m³")
    ax.set_title("Pune next-day PM2.5: walk-forward backtest (monthly refits)")
    ax.legend(loc="upper center", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "backtest_next_day.png", dpi=130)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    city, w, fc = load()
    tune(city, w, fc) if args.tune else final(city, w, fc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
