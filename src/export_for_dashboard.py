"""Run the agents for every store-item and save results to outputs/ for the dashboard.

Run once (about 2-5 minutes), and again whenever models or data change:
    python src/export_for_dashboard.py

Creates:
  outputs/agent_plan.csv       next-7-day plan per series, for 4 shortage-cost settings
  outputs/agent_backtest.csv   same plan made 7 days earlier, next to what really happened
  outputs/agent_reports.json   the Report Agent's text for each series and setting
  outputs/agent_meta.json      dates used

The agents are called directly (forecast and anomaly run once per series; the inventory
and report agents run once per cost setting), so the dashboard shows real agent output.
"""
import json

import pandas as pd

from agents import (Context, anomaly_agent, forecast_agent, inventory_agent,
                    report_agent)
from common import OUT_DIR

SHORTAGE_COSTS = [1, 4, 9, 19]      # ASSUMED; holding cost fixed at 1
HOLDING = 1.0


def run_series(nodes, store, item, as_of=None):
    fa, aa, ia, ra = nodes
    st = {"store": store, "item": item, "holding_cost": HOLDING, "shortage_cost": 9.0}
    if as_of:
        st["as_of"] = as_of
    st.update(fa(st))
    st.update(aa(st))
    out = {}
    for p in SHORTAGE_COSTS:
        s2 = dict(st, shortage_cost=float(p))
        s2.update(ia(s2))
        s2.update(ra(s2))
        out[p] = s2
    return out


def main():
    ctx = Context()
    nodes = (forecast_agent(ctx), anomaly_agent(ctx), inventory_agent(ctx), report_agent(ctx))
    last = max(g["date"].max() for g in ctx.groups.values())
    bt_asof = str((last - pd.Timedelta(days=7)).date())
    plan_rows, bt_rows, reports, skipped = [], [], {}, []

    for n, (s, i) in enumerate(ctx.groups, 1):
        try:
            fwd = run_series(nodes, s, i)
            bt = run_series(nodes, s, i, as_of=bt_asof)
        except ValueError as e:
            skipped.append((s, i, str(e)))
            continue
        for p, r in fwd.items():
            for d in r["plan"]:
                plan_rows.append(dict(store=s, item=i, shortage_cost=p, date=d["date"],
                                      expected=d["expected"], stock=d["stock"], safety=d["safety"],
                                      level=r["level_used"], severity=r["severity"]))
            reports[f"{s}-{i}-{p}"] = {"report": r["report"], "flags": r["flags"]}
        actual = ctx.groups[(s, i)].set_index("date")["sales"]
        for p, r in bt.items():
            for d in r["plan"]:
                bt_rows.append(dict(store=s, item=i, shortage_cost=p, date=d["date"],
                                    expected=d["expected"], stock=d["stock"],
                                    actual=float(actual.get(pd.Timestamp(d["date"]), float("nan"))),
                                    level=r["level_used"], severity=r["severity"]))
        if n % 50 == 0:
            print(f"  {n}/{len(ctx.groups)} series done")

    pd.DataFrame(plan_rows).to_csv(OUT_DIR / "agent_plan.csv", index=False)
    pd.DataFrame(bt_rows).to_csv(OUT_DIR / "agent_backtest.csv", index=False)
    (OUT_DIR / "agent_reports.json").write_text(json.dumps(reports))
    (OUT_DIR / "agent_meta.json").write_text(json.dumps(
        {"forward_from": str((last + pd.Timedelta(days=1)).date()), "data_end": str(last.date()),
         "backtest_as_of": bt_asof, "n_series": len(ctx.groups) - len(skipped),
         "shortage_costs": SHORTAGE_COSTS, "holding_cost": HOLDING}))
    print(f"Done. {len(ctx.groups) - len(skipped)} series exported, {len(skipped)} skipped.")
    for s, i, e in skipped[:5]:
        print("  skipped", s, i, e)


if __name__ == "__main__":
    main()
