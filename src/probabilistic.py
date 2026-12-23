"""STEP 2 - Probabilistic forecasting: three ways to get an upper-quantile stock level.

  gaussian  : point forecast + z * per-series residual std   (what your README does now)
  conformal : point forecast + calibrated, scale-normalised residual quantile
  quantile  : LightGBM trained directly with the quantile (pinball) objective

Run:  python src/probabilistic.py   (or --n-series 40 for a quick test)
Outputs: outputs/probabilistic_results.csv, outputs/research_predictions.csv, models/*.joblib
"""
import argparse

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from common import (FEATURES, MODEL_DIR, OUT_DIR, lgbm_params, load_data,
                    make_features, split_by_dates)

LEVELS = [0.5, 0.8, 0.9, 0.95]


def pinball(y, s, q):
    d = y - s
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def main(n_series, test_days, calib_days):
    df = make_features(load_data(n_series=n_series))
    train, calib, test = split_by_dates(df, test_days, calib_days)
    print(f"train {len(train):,} | calib {len(calib):,} | test {len(test):,}")
    ytr = np.log1p(train["sales"])

    point = lgb.LGBMRegressor(**lgbm_params()).fit(train[FEATURES], ytr)
    p_cal = np.clip(np.expm1(point.predict(calib[FEATURES])), 0, None)
    p_te = np.clip(np.expm1(point.predict(test[FEATURES])), 0, None)
    res = calib["sales"].values - p_cal

    # --- Gaussian: per-series residual std
    sig = (pd.DataFrame({"store": calib["store"].values, "item": calib["item"].values, "r": res})
           .groupby(["store", "item"])["r"].std().rename("sigma").reset_index())
    sig_te = test[["store", "item"]].merge(sig, on=["store", "item"], how="left")["sigma"]
    sig_te = sig_te.fillna(res.std()).values

    # --- Conformal: normalised residual scores
    scores = res / (p_cal + 1.0)
    n = len(scores)
    qhat = {}
    for q in LEVELS:
        k = min(np.ceil((n + 1) * q) / n, 1.0)
        qhat[q] = float(np.quantile(scores, k))

    # --- Quantile regression (log target; quantiles survive monotone transforms)
    qmodels = {}
    for q in LEVELS:
        print(f"training quantile model q={q}")
        qmodels[q] = lgb.LGBMRegressor(**lgbm_params(objective="quantile", alpha=q)).fit(
            train[FEATURES], ytr)

    out = test[["date", "store", "item", "sales"]].copy()
    out["pred"] = p_te
    for q in LEVELS:
        out[f"gaussian_{q}"] = p_te + norm.ppf(q) * sig_te
        out[f"conformal_{q}"] = p_te + qhat[q] * (p_te + 1.0)
        out[f"quantile_{q}"] = np.expm1(qmodels[q].predict(test[FEATURES]))
    cols = [c for c in out.columns if c.split("_")[0] in ("gaussian", "conformal", "quantile")]
    out[cols] = np.ceil(out[cols].clip(lower=0))
    out.to_csv(OUT_DIR / "research_predictions.csv", index=False)

    y = out["sales"].values
    rows = []
    for q in LEVELS:
        for m in ("gaussian", "conformal", "quantile"):
            s = out[f"{m}_{q}"].values
            rows.append(dict(method=m, target_level=q,
                             coverage=round(float(np.mean(y <= s)), 4),
                             coverage_error=round(float(np.mean(y <= s)) - q, 4),
                             pinball_loss=round(pinball(y, s, q), 4),
                             avg_leftover=round(float(np.mean(np.maximum(s - y, 0))), 3)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT_DIR / "probabilistic_results.csv", index=False)
    print("\n=== Does the stock level hit its target service level? ===")
    print(r.to_string(index=False))

    joblib.dump(point, MODEL_DIR / "point_model.joblib")
    joblib.dump(qmodels, MODEL_DIR / "quantile_models.joblib")
    joblib.dump(dict(features=FEATURES, sigma=sig, sigma_fallback=float(res.std()),
                     qhat=qhat, levels=LEVELS), MODEL_DIR / "calibration.joblib")
    print(f"\nSaved models to {MODEL_DIR}/ and predictions to {OUT_DIR}/research_predictions.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-days", type=int, default=90)
    ap.add_argument("--calib-days", type=int, default=90)
    ap.add_argument("--n-series", type=int, default=None)
    a = ap.parse_args()
    main(a.n_series, a.test_days, a.calib_days)
