"""Shared helpers: data loading, feature engineering, metrics, time splits.

Every feature for day t only uses sales from day t-7 or earlier, so one model
can serve a 7-day-ahead forecast with no leakage.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 7
# Defaults = the Kaggle Store Item dataset. To run on another dataset (e.g. Rossmann) set
#   DEMAND_DATA, DEMAND_OUT, DEMAND_MODELS and (optionally) DEMAND_EXTRA before running.
DATA_PATH = Path(os.environ.get("DEMAND_DATA", "data/train.csv"))
OUT_DIR = Path(os.environ.get("DEMAND_OUT", "outputs"))
MODEL_DIR = Path(os.environ.get("DEMAND_MODELS", "models"))
EXTRA_FEATURES = [c for c in os.environ.get("DEMAND_EXTRA", "").split(",") if c]
OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "store", "item",
    "lag_7", "lag_8", "lag_14", "lag_21", "lag_28", "lag_364",
    "roll_mean_7", "roll_mean_14", "roll_mean_28", "roll_std_28",
    "dow", "month", "day", "doy", "woy", "is_weekend",
] + EXTRA_FEATURES


def load_data(path=DATA_PATH, n_series=None, seed=42):
    """Load Kaggle train.csv. Use n_series to run on a small sample (fast test)."""
    df = pd.read_csv(path, parse_dates=["date"])
    if n_series:
        keys = df[["store", "item"]].drop_duplicates().sample(n_series, random_state=seed)
        df = df.merge(keys, on=["store", "item"], how="inner")
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def make_features(df):
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)
    g = df.groupby(["store", "item"])["sales"]
    for lag in (7, 8, 14, 21, 28, 364):
        df[f"lag_{lag}"] = g.shift(lag)
    sg = g.shift(HORIZON).groupby([df["store"], df["item"]])
    for w in (7, 14, 28):
        df[f"roll_mean_{w}"] = sg.transform(lambda x, w=w: x.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = sg.transform(lambda x: x.rolling(28, min_periods=2).std())
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["day"] = d.dt.day
    df["doy"] = d.dt.dayofyear
    df["woy"] = d.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    # first year has no lag_364, drop it so every model sees identical rows
    df = df.dropna(subset=["lag_364"])
    if "open" in df.columns:        # closed days are known in advance: not a demand forecast
        df = df[df["open"] == 1]
    return df.reset_index(drop=True)


def split_by_dates(df, test_days=90, calib_days=90):
    """train | calibration | test, strictly in time order."""
    max_d = df["date"].max()
    test_start = max_d - pd.Timedelta(days=test_days - 1)
    calib_start = test_start - pd.Timedelta(days=calib_days)
    train = df[df["date"] < calib_start]
    calib = df[(df["date"] >= calib_start) & (df["date"] < test_start)]
    test = df[df["date"] >= test_start]
    return train, calib, test


def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = np.abs(y) + np.abs(p)
    return 100 * np.mean(np.where(d == 0, 0, 2 * np.abs(y - p) / np.where(d == 0, 1, d)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 100 * np.abs(y - p).sum() / y.sum()


def lgbm_params(**kw):
    p = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, min_child_samples=50,
             random_state=42, n_jobs=-1, verbose=-1)
    p.update(kw)
    return p
