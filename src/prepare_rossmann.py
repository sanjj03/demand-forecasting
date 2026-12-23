"""Convert Kaggle's Rossmann train.csv into the format used by this project.

1. Download train.csv from  https://www.kaggle.com/c/rossmann-store-sales/data
   and save it as  data/rossmann/train.csv
2. Run:  python src/prepare_rossmann.py
Creates data/rossmann_clean.csv with columns:
   date, store, item, sales, open, promo, school_holiday, state_holiday
(item is always 0: Rossmann gives one sales series per store.)
"""
import sys
from pathlib import Path

import pandas as pd

RAW = Path("data/rossmann/train.csv")
OUT = Path("data/rossmann_clean.csv")


def main():
    if not RAW.exists():
        sys.exit(f"Cannot find {RAW}. Download train.csv from Kaggle and put it there.")
    df = pd.read_csv(RAW, dtype={"StateHoliday": str}, parse_dates=["Date"])
    need = {"Store", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"Missing columns in train.csv: {sorted(missing)}")
    out = pd.DataFrame({
        "date": df["Date"],
        "store": df["Store"].astype(int),
        "item": 0,
        "sales": df["Sales"].astype(float),
        "open": df["Open"].astype(int),
        "promo": df["Promo"].astype(int),
        "school_holiday": df["SchoolHoliday"].astype(int),
        "state_holiday": df["StateHoliday"].str.strip().map({"0": 0, "a": 1, "b": 2, "c": 3}).fillna(0).astype(int),
    }).sort_values(["store", "item", "date"])
    out.to_csv(OUT, index=False)
    print(f"Saved {OUT}: {len(out):,} rows, {out['store'].nunique()} stores, "
          f"{out['date'].min().date()} -> {out['date'].max().date()}")
    print(f"Closed-store days: {(out['open'] == 0).mean():.1%} of rows (excluded from training/evaluation)")
    print(f"Open days with zero sales: {((out['open'] == 1) & (out['sales'] == 0)).sum()}")


if __name__ == "__main__":
    main()
