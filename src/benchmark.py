"""STEP 1 - Multi-model benchmark with rolling-origin cross-validation.

Run:  python src/benchmark.py            (full data)
      python src/benchmark.py --n-series 40 --folds 2   (quick test)
Outputs: outputs/benchmark_results.csv, benchmark_summary.csv, benchmark.png
"""
import argparse
import time

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (FEATURES, OUT_DIR, lgbm_params, load_data, make_features,
                    mae, smape, wape)

try:
    import xgboost as xgb
except ImportError:
    xgb = None


def fit_predict_log(model, train, test, cols, fill=False):
    Xtr, Xte = train[cols], test[cols]
    if fill:
        Xtr, Xte = Xtr.fillna(0), Xte.fillna(0)
    model.fit(Xtr, np.log1p(train["sales"]))
    return np.clip(np.expm1(model.predict(Xte)), 0, None)


def get_models():
    lin_cols = [c for c in FEATURES if c not in ("store", "item")]
    models = {
        "Seasonal naive (lag 7)": lambda tr, te: te["lag_7"].values,
        "Avg of 3 weekly lags": lambda tr, te: te[["lag_7", "lag_14", "lag_21"]].mean(axis=1).values,
        "Ridge regression": lambda tr, te: fit_predict_log(
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)), tr, te, lin_cols, fill=True),
        "LightGBM": lambda tr, te: fit_predict_log(
            lgb.LGBMRegressor(**lgbm_params()), tr, te, FEATURES),
    }
    if xgb is not None:
        models["XGBoost"] = lambda tr, te: fit_predict_log(
            xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=8,
                             subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                             n_jobs=-1, random_state=42), tr, te, FEATURES)
    return models


def main(n_folds, test_days, n_series):
    df = make_features(load_data(n_series=n_series))
    print(f"Rows after feature engineering: {len(df):,}  "
          f"({df['date'].min().date()} -> {df['date'].max().date()})")
    max_d = df["date"].max()
    models = get_models()
    rows = []
    for k in range(n_folds):
        test_end = max_d - pd.Timedelta(days=k * test_days)
        test_start = test_end - pd.Timedelta(days=test_days - 1)
        train = df[df["date"] < test_start]
        test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
        print(f"\nFold {k+1}/{n_folds}: test {test_start.date()} -> {test_end.date()} "
              f"(train rows {len(train):,})")
        for name, fn in models.items():
            t0 = time.time()
            pred = fn(train, test)
            y = test["sales"].values
            rows.append(dict(fold=k + 1, test_start=test_start.date(), model=name,
                             SMAPE=smape(y, pred), MAE=mae(y, pred), WAPE=wape(y, pred),
                             seconds=round(time.time() - t0, 1)))
            print(f"  {name:26s} SMAPE {rows[-1]['SMAPE']:6.2f}  MAE {rows[-1]['MAE']:6.2f}  "
                  f"WAPE {rows[-1]['WAPE']:6.2f}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "benchmark_results.csv", index=False)
    summ = res.groupby("model")[["SMAPE", "MAE", "WAPE"]].agg(["mean", "std"]).round(3)
    summ = summ.sort_values(("SMAPE", "mean"))
    summ.to_csv(OUT_DIR / "benchmark_summary.csv")
    print("\n=== Mean over folds ===")
    print(summ)

    s = res.groupby("model")["SMAPE"].agg(["mean", "std"]).sort_values("mean")
    plt.figure(figsize=(8, 4))
    plt.barh(s.index, s["mean"], xerr=s["std"].fillna(0), color="#4C78A8")
    plt.xlabel("SMAPE % (lower is better, mean ± std over folds)")
    plt.title("Model benchmark - rolling-origin CV")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "benchmark.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--test-days", type=int, default=90)
    ap.add_argument("--n-series", type=int, default=None)
    a = ap.parse_args()
    main(a.folds, a.test_days, a.n_series)
