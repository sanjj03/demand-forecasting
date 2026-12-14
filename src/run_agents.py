"""Run the multi-agent system.

One series:   python src/run_agents.py --store 1 --item 1
Backtest:     python src/run_agents.py --store 1 --item 1 --as-of 2017-12-24
Many series:  python src/run_agents.py --batch 20 --as-of 2017-12-24
Costs:        --holding 1 --shortage 9     (ASSUMED values)
"""
import argparse

import pandas as pd

from agents import Context, build_graph
from common import OUT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=int, default=1)
    ap.add_argument("--item", type=int, default=1)
    ap.add_argument("--as-of", default=None, help="last known date, e.g. 2017-12-24 (backtest)")
    ap.add_argument("--holding", type=float, default=1.0)
    ap.add_argument("--shortage", type=float, default=9.0)
    ap.add_argument("--batch", type=int, default=0, help="run for the first N series")
    a = ap.parse_args()

    ctx = Context()
    graph = build_graph(ctx)
    base = dict(holding_cost=a.holding, shortage_cost=a.shortage)
    if a.as_of:
        base["as_of"] = a.as_of

    if not a.batch:
        out = graph.invoke({**base, "store": a.store, "item": a.item})
        print(out["report"])
        return

    rows = []
    for (s, i) in list(ctx.groups)[: a.batch]:
        o = graph.invoke({**base, "store": s, "item": i})
        rows.append(dict(store=s, item=i, severity=o["severity"], level=o["level_used"],
                         week_expected=o["summary"]["week_expected"],
                         week_stock=o["summary"]["week_stock"],
                         week_safety=o["summary"]["week_safety"]))
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "agent_recommendations.csv", index=False)
    print(res.to_string(index=False))
    print(f"\nSeverity counts:\n{res['severity'].value_counts().to_string()}")
    print(f"\nSaved to outputs/agent_recommendations.csv")


if __name__ == "__main__":
    main()
