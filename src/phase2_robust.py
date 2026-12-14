"""PHASE 2 - Robust uncertainty evaluation (research core).

Answers three questions on top of Phase 1:
  1. Is each method calibrated for EACH store-item, or only on average?
  2. Does an ADAPTIVE conformal method (scaled by each item's own variability) fix that?
  3. Are the cost differences between methods real, or just noise?
     -> repeated over several time windows + bootstrap confidence intervals.

Methods compared at service levels 0.8 / 0.9 / 0.95:
  gaussian            point + z * per-item residual std
  conformal           point + global normalised residual quantile  (Phase 1)
  conformal_adaptive  point + residual quantile scaled by per-item std   (NEW)
  quantile            LightGBM trained with the quantile objective

Run:   python src/phase2_robust.py                 (full, ~15-40 min)
Quick: python src/phase2_robust.py --n-series 40 --windows 2
Outputs: outputs/phase2_summary.csv, phase2_series_coverage.csv, phase2_results.png
"""
import argparse

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FEATURES, OUT_DIR, lgbm_params, load_data, make_features

LEVELS = [0.8, 0.9, 0.95]
SHORTAGE_COST = {0.8: 4, 0.9: 9, 0.95: 19}   # p/(p+h) = level, with h = 1 (ASSUMED costs)
H = 1.0
METHODS = ["gaussian", "conformal", "conformal_adaptive", "quantile"]
SIGMA_FLOOR = 1.0


def conformal_q(scores, q):
    n = len(scores)
    k = min(np.ceil((n + 1) * q) / n, 1.0)
    return float(np.quantile(scores, k))


def run_window(df, test_end, test_days, calib_days, w):
    test_start = test_end - pd.Timedelta(days=test_days - 1)
    calib_start = test_start - pd.Timedelta(days=calib_days)
    train = df[df["date"] < calib_start]
    calib = df[(df["date"] >= calib_start) & (df["date"] < test_start)]
    test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
    print(f"\nWindow {w}: test {test_start.date()} -> {test_end.date()} | "
          f"train {len(train):,} calib {len(calib):,} test {len(test):,}")
    ytr = np.log1p(train["sales"])

    point = lgb.LGBMRegressor(**lgbm_params()).fit(train[FEATURES], ytr)
    p_cal = np.clip(np.expm1(point.predict(calib[FEATURES])), 0, None)
    p_te = np.clip(np.expm1(point.predict(test[FEATURES])), 0, None)
    res = calib["sales"].values - p_cal
    overall_std = max(res.std(), SIGMA_FLOOR)

    # gaussian: per-item std over the whole calibration period
    sig_g = pd.Series(res).groupby(calib["sid"].values).std()
    sg_te = sig_g.reindex(test["sid"].values).fillna(overall_std).values

    # conformal (global, normalised by forecast level)
    scores_c = res / (p_cal + 1.0)

    # adaptive conformal: sigma from the FIRST half of calibration,
    # conformal scores from the SECOND half (so sigma is not fitted on its own scores)
    mid = calib_start + pd.Timedelta(days=calib_days // 2)
    a = (calib["date"] < mid).values
    sig_a = pd.Series(res[a]).groupby(calib["sid"].values[a]).std().clip(lower=SIGMA_FLOOR)
    sa_b = sig_a.reindex(calib["sid"].values[~a]).fillna(overall_std).values
    scores_a = res[~a] / sa_b
    sa_te = sig_a.reindex(test["sid"].values).fillna(overall_std).values

    out = test[["date", "sid", "sales"]].copy()
    out["window"] = w
    out["pred"] = p_te
    for q in LEVELS:
        print(f"  quantile model q={q}")
        qm = lgb.LGBMRegressor(**lgbm_params(objective="quantile", alpha=q)).fit(
            train[FEATURES], ytr)
        out[f"gaussian_{q}"] = p_te + norm.ppf(q) * sg_te
        out[f"conformal_{q}"] = p_te + conformal_q(scores_c, q) * (p_te + 1.0)
        out[f"conformal_adaptive_{q}"] = p_te + conformal_q(scores_a, q) * sa_te
        out[f"quantile_{q}"] = np.expm1(qm.predict(test[FEATURES]))
    cols = [c for c in out.columns if c.split("_")[0] in ("gaussian", "conformal", "quantile")]
    out[cols] = np.ceil(out[cols].clip(lower=0))
    return out


def cost_vector(y, s, p):
    return H * np.maximum(s - y, 0) + p * np.maximum(y - s, 0)


def analyze(allp, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    sids = np.sort(allp["sid"].unique())
    rows, cov_tbl = [], {}
    for q in LEVELS:
        p = SHORTAGE_COST[q]
        per_series_cost, per_window_cost = {}, {}
        for m in METHODS:
            s, y = allp[f"{m}_{q}"].values, allp["sales"].values
            hit = pd.Series((y <= s).astype(float)).groupby(allp["sid"].values).mean().reindex(sids)
            cov_tbl[f"{m}_{q}"] = hit
            c = pd.Series(cost_vector(y, s, p))
            per_series_cost[m] = c.groupby(allp["sid"].values).sum().reindex(sids).values
            per_window_cost[m] = c.groupby(allp["window"].values).sum()
            rows.append(dict(level=q, method=m,
                             coverage=float((y <= s).mean()),
                             mean_abs_item_gap=float((hit - q).abs().mean()),
                             item_coverage_std=float(hit.std()),
                             total_cost=float(c.sum())))
        base = per_series_cost["gaussian"]
        idx = rng.integers(0, len(sids), size=(n_boot, len(sids)))
        bsum = base[idx].sum(axis=1)
        for r in rows[-len(METHODS):]:
            m = r["method"]
            if m == "gaussian":
                r.update(cost_vs_gaussian_pct=0.0, ci_low=0.0, ci_high=0.0, windows_better=np.nan)
                continue
            d = (per_series_cost[m][idx].sum(axis=1) - bsum) / bsum * 100
            r["cost_vs_gaussian_pct"] = float((per_series_cost[m].sum() - base.sum()) / base.sum() * 100)
            r["ci_low"], r["ci_high"] = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            r["windows_better"] = int((per_window_cost[m] < per_window_cost["gaussian"]).sum())
    res = pd.DataFrame(rows).round(4)
    cov = pd.DataFrame(cov_tbl).round(4)
    cov.index.name = "sid"
    return res, cov


def plot(res):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = {"gaussian": "#999999", "conformal": "#4C78A8",
              "conformal_adaptive": "#F58518", "quantile": "#54A24B"}
    w = 0.2
    for i, m in enumerate(METHODS):
        d = res[res["method"] == m].set_index("level").reindex(LEVELS)
        x = np.arange(len(LEVELS)) + (i - 1.5) * w
        ax[0].bar(x, d["mean_abs_item_gap"], w, label=m, color=colors[m])
        if m != "gaussian":
            err = [d["cost_vs_gaussian_pct"] - d["ci_low"], d["ci_high"] - d["cost_vs_gaussian_pct"]]
            ax[1].bar(x, d["cost_vs_gaussian_pct"], w, yerr=err, capsize=3, label=m, color=colors[m])
    for a in ax:
        a.set_xticks(range(len(LEVELS)))
        a.set_xticklabels([f"level {l}" for l in LEVELS])
    ax[0].set_title("Per-item calibration error (lower = better)")
    ax[0].set_ylabel("mean |item coverage - target|")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("Cost vs Gaussian, % (95% bootstrap CI)")
    ax[1].set_ylabel("% cost difference (negative = cheaper)")
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "phase2_results.png", dpi=150)


def main(n_series, windows, test_days, calib_days, n_boot, save_preds=False):
    df = make_features(load_data(n_series=n_series))
    df["sid"] = df["store"] * 1000 + df["item"]
    max_d = df["date"].max()
    parts = [run_window(df, max_d - pd.Timedelta(days=k * test_days), test_days, calib_days, k + 1)
             for k in range(windows)]
    allp = pd.concat(parts, ignore_index=True)
    if save_preds:
        allp.to_csv(OUT_DIR / "phase2_predictions.csv", index=False)
    res, cov = analyze(allp, n_boot)
    res.to_csv(OUT_DIR / "phase2_summary.csv", index=False)
    cov.to_csv(OUT_DIR / "phase2_series_coverage.csv")
    plot(res)
    pd.set_option("display.width", 200)
    print("\n=== PHASE 2 SUMMARY (pooled over all windows) ===")
    print(res.to_string(index=False))
    print("\nHow to read: mean_abs_item_gap = how far each item's real coverage is from the target "
          "(lower = better calibrated per item). cost_vs_gaussian_pct with a CI that includes 0 "
          "means the difference could be noise.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=None)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--test-days", type=int, default=90)
    ap.add_argument("--calib-days", type=int, default=90)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--save-preds", action="store_true", help="also save all predictions (large file)")
    a = ap.parse_args()
    main(a.n_series, a.windows, a.test_days, a.calib_days, a.boot, a.save_preds)
