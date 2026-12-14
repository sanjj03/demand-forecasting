"""STEP 3 - Inventory simulation (newsvendor, daily stocking).

Each day you stock S units. Leftover costs h per unit, a shortage costs p per unit.
The optimal stock is the p/(p+h) quantile of demand. We compare how well each
method (gaussian / conformal / quantile / no safety stock) does on unseen data.

NOTE: h and p are ASSUMED costs, not real data - say so in your report.

Run:  python src/inventory_sim.py       (after probabilistic.py)
Outputs: outputs/inventory_results.csv, outputs/inventory_cost.png
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT_DIR

H = 1.0                      # holding / waste cost per leftover unit
P_VALUES = [1, 4, 9, 19]     # shortage cost per unit -> critical ratios 0.5, 0.8, 0.9, 0.95


def evaluate(y, s, h, p):
    s = np.ceil(s)
    leftover = np.maximum(s - y, 0)
    short = np.maximum(y - s, 0)
    return dict(total_cost=float(h * leftover.sum() + p * short.sum()),
                service_level=float(np.mean(y <= s)),
                fill_rate=float(1 - short.sum() / y.sum()),
                avg_leftover=float(leftover.mean()))


def main():
    d = pd.read_csv(OUT_DIR / "research_predictions.csv", parse_dates=["date"])
    y = d["sales"].values
    rows = []
    for p in P_VALUES:
        q = round(p / (p + H), 2)
        cr = {0.5: 0.5, 0.8: 0.8, 0.9: 0.9, 0.95: 0.95}[q]
        rows.append(dict(p=p, critical_ratio=cr, method="point forecast only",
                         **evaluate(y, d["pred"].values, H, p)))
        for m in ("gaussian", "conformal", "quantile"):
            rows.append(dict(p=p, critical_ratio=cr, method=m,
                             **evaluate(y, d[f"{m}_{cr}"].values, H, p)))
    r = pd.DataFrame(rows)
    base = r[r["method"] == "gaussian"].set_index("p")["total_cost"]
    r["cost_vs_gaussian_%"] = r.apply(
        lambda x: round(100 * (x["total_cost"] - base[x["p"]]) / base[x["p"]], 2), axis=1)
    r = r.round(4)
    r.to_csv(OUT_DIR / "inventory_results.csv", index=False)
    print(r.to_string(index=False))

    piv = r.pivot(index="p", columns="method", values="total_cost")
    piv.plot(marker="o", figsize=(7, 4))
    plt.ylabel("Total cost (lower is better)")
    plt.xlabel("Shortage cost p (holding cost h = 1)")
    plt.title("Inventory cost by safety-stock method")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "inventory_cost.png", dpi=150)


if __name__ == "__main__":
    main()
