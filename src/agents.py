"""PHASE 3 - Multi-agent inventory system (LangGraph).

Four agents, each with ONE job, passing results through a shared state:

  ForecastAgent  -> 7-day point forecast + quantile forecasts (uses your trained LightGBM models)
  AnomalyAgent   -> checks recent history and the forecast for unusual patterns
  InventoryAgent -> turns quantile forecasts into a stock plan (newsvendor rule); it
                    raises the service level one notch if the AnomalyAgent reports HIGH risk
  ReportAgent    -> writes a plain-language recommendation for a store manager

All numbers come from the models and simple statistics. No language model is needed.
Assumptions that are NOT learned from data (costs, anomaly thresholds) are marked ASSUMED.
"""
from typing import Any, Dict, List, TypedDict

import joblib
import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph

from common import FEATURES, HORIZON, MODEL_DIR, load_data, make_features

LEVELS = [0.5, 0.8, 0.9, 0.95]       # service levels the quantile models were trained for
MIN_HISTORY_DAYS = 420               # lag_364 needs >1 year of history

# ASSUMED anomaly thresholds (not tuned on data - say so in your report)
TREND_UP, TREND_DOWN = 1.25, 0.75
OUTLIER_Z = 3.0
VOLATILITY_RATIO = 1.5
LAST_YEAR_GAP = 0.40


class AgentState(TypedDict, total=False):
    store: int
    item: int
    as_of: str
    holding_cost: float
    shortage_cost: float
    forecast: List[Dict[str, Any]]
    flags: List[str]
    severity: str
    metrics: Dict[str, float]
    base_level: float
    level_used: float
    level_reason: str
    plan: List[Dict[str, Any]]
    summary: Dict[str, float]
    report: str


class Context:
    """Loads data and models once, so many series can be processed quickly."""

    def __init__(self, n_series=None):
        df = load_data(n_series=n_series)
        self.groups = {k: g.reset_index(drop=True) for k, g in df.groupby(["store", "item"])}
        self.point = joblib.load(MODEL_DIR / "point_model.joblib")
        self.qmodels = joblib.load(MODEL_DIR / "quantile_models.joblib")

    def history(self, store, item, as_of=None):
        g = self.groups[(store, item)]
        as_of = pd.Timestamp(as_of) if as_of else g["date"].max()
        return g[g["date"] <= as_of].copy(), as_of


# ---------------------------------------------------------------- Agent 1
def forecast_agent(ctx: Context):
    def node(state: AgentState) -> AgentState:
        hist, as_of = ctx.history(state["store"], state["item"], state.get("as_of"))
        hist = hist[hist["date"] >= as_of - pd.Timedelta(days=MIN_HISTORY_DAYS)]
        dates = pd.date_range(as_of + pd.Timedelta(days=1), periods=HORIZON)
        fut = pd.DataFrame({"date": dates, "store": state["store"], "item": state["item"],
                            "sales": np.nan})
        feats = make_features(pd.concat([hist[["date", "store", "item", "sales"]], fut],
                                        ignore_index=True))
        feats = feats[feats["date"].isin(dates)]
        if len(feats) < HORIZON:
            raise ValueError("Not enough history: need more than 1 year of data for this series.")
        X = feats[FEATURES]
        point = np.clip(np.expm1(ctx.point.predict(X)), 0, None)
        q = np.column_stack([np.expm1(ctx.qmodels[l].predict(X)) for l in LEVELS])
        q = np.maximum.accumulate(np.clip(q, 0, None), axis=1)      # no crossing quantiles
        rows = []
        for i, d in enumerate(feats["date"]):
            r = {"date": str(d.date()), "point": float(point[i])}
            r.update({f"q{int(l*100)}": float(q[i, j]) for j, l in enumerate(LEVELS)})
            rows.append(r)
        return {"forecast": rows, "as_of": str(as_of.date())}
    return node


# ---------------------------------------------------------------- Agent 2
def anomaly_agent(ctx: Context):
    def node(state: AgentState) -> AgentState:
        hist, as_of = ctx.history(state["store"], state["item"], state["as_of"])
        s = hist.set_index("date")["sales"]
        recent = s.iloc[-14:]
        base = s.iloc[-70:-14]
        flags, m = [], {}

        m["trend_ratio"] = float(recent.mean() / max(base.mean(), 1e-6))
        if m["trend_ratio"] > TREND_UP:
            flags.append(f"Demand is rising: last 14 days average {m['trend_ratio']:.2f}x the previous 8 weeks.")
        elif m["trend_ratio"] < TREND_DOWN:
            flags.append(f"Demand is falling: last 14 days average {m['trend_ratio']:.2f}x the previous 8 weeks.")

        dow_mean = base.groupby(base.index.dayofweek).mean()
        sigma = float((base - base.index.dayofweek.map(dow_mean).values).std()) or 1.0
        dev = recent - recent.index.dayofweek.map(dow_mean).values
        n_out = int((dev.abs() > OUTLIER_Z * sigma).sum())
        m["outlier_days"] = n_out
        if n_out:
            flags.append(f"{n_out} unusual day(s) in the last 14 days (more than {OUTLIER_Z:.0f} standard deviations from normal).")

        cv_recent = float(s.iloc[-28:].std() / max(s.iloc[-28:].mean(), 1e-6))
        cv_base = float(base.std() / max(base.mean(), 1e-6))
        m["volatility_ratio"] = cv_recent / max(cv_base, 1e-6)
        if m["volatility_ratio"] > VOLATILITY_RATIO:
            flags.append(f"Demand has become more volatile ({m['volatility_ratio']:.2f}x the earlier level).")

        # cross-check the ForecastAgent's output against the same week last year
        fc_total = sum(r["point"] for r in state["forecast"])
        ly_dates = [pd.Timestamp(r["date"]) - pd.Timedelta(days=364) for r in state["forecast"]]
        ly = s.reindex(ly_dates)
        if ly.notna().all() and ly.sum() > 0:
            m["forecast_vs_last_year"] = float(fc_total / ly.sum())
            if abs(m["forecast_vs_last_year"] - 1) > LAST_YEAR_GAP:
                flags.append(f"Forecast week differs from the same week last year ({m['forecast_vs_last_year']:.2f}x).")

        high = (len(flags) >= 2) or (n_out >= 2)
        severity = "high" if high else ("medium" if flags else "low")
        return {"flags": flags, "severity": severity, "metrics": m}
    return node


# ---------------------------------------------------------------- Agent 3
def inventory_agent(ctx: Context):
    def node(state: AgentState) -> AgentState:
        h, p = state["holding_cost"], state["shortage_cost"]
        cr = p / (p + h)                                   # newsvendor critical ratio
        base = min(LEVELS, key=lambda l: abs(l - cr))
        used, reason = base, f"Costs give a critical ratio of {cr:.2f}, so we stock the {int(base*100)}th percentile of daily demand."
        if state["severity"] == "high" and base < LEVELS[-1]:
            used = LEVELS[LEVELS.index(base) + 1]
            reason += f" Raised to the {int(used*100)}th percentile because recent demand looks unusual (high risk)."
        key = f"q{int(used*100)}"
        plan = []
        for r in state["forecast"]:
            stock = float(np.ceil(r[key]))
            plan.append({"date": r["date"], "expected": round(r["point"], 1),
                         "stock": int(stock), "safety": round(stock - r["point"], 1)})
        summary = {"week_expected": round(sum(r["expected"] for r in plan), 1),
                   "week_stock": int(sum(r["stock"] for r in plan)),
                   "week_safety": round(sum(r["safety"] for r in plan), 1)}
        return {"base_level": base, "level_used": used, "level_reason": reason,
                "plan": plan, "summary": summary}
    return node


# ---------------------------------------------------------------- Agent 4
def report_agent(ctx: Context):
    def node(state: AgentState) -> AgentState:
        s, i, sm = state["store"], state["item"], state["summary"]
        lines = [f"STOCK RECOMMENDATION - Store {s}, Item {i}",
                 f"Forecast period: {state['plan'][0]['date']} to {state['plan'][-1]['date']} "
                 f"(history up to {state['as_of']})", "",
                 f"Expected demand this week: about {sm['week_expected']:.0f} units.",
                 f"Recommended total stock: {sm['week_stock']} units "
                 f"({sm['week_safety']:.0f} units of safety stock on top of expected demand).",
                 f"Why: {state['level_reason']}", "", "Day-by-day plan:"]
        for r in state["plan"]:
            day = pd.Timestamp(r["date"]).strftime("%a %d %b")
            lines.append(f"  {day}: expect ~{r['expected']:.0f}, stock {r['stock']}")
        lines += ["", f"Demand risk check: {state['severity'].upper()}"]
        lines += [f"  - {f}" for f in state["flags"]] or ["  - No unusual patterns found."]

        hist_full = ctx.groups[(s, i)]
        actual = hist_full[hist_full["date"].isin(pd.to_datetime([r["date"] for r in state["plan"]]))]
        if len(actual) == len(state["plan"]):            # backtest mode: future is known
            stock = np.array([r["stock"] for r in state["plan"]])
            y = actual.sort_values("date")["sales"].values
            lines += ["", "BACKTEST (what really happened that week):",
                      f"  Actual demand: {int(y.sum())} units. Leftover stock: {int(np.maximum(stock - y, 0).sum())} units. "
                      f"Days with a shortage: {int((y > stock).sum())} of {len(y)}; units short: {int(np.maximum(y - stock, 0).sum())}."]
        lines += ["", "Note: holding/shortage costs are ASSUMED (holding "
                  f"{state['holding_cost']}, shortage {state['shortage_cost']}). "
                  "This is a recommendation; no orders are placed automatically."]
        return {"report": "\n".join(lines)}
    return node


# ---------------------------------------------------------------- Orchestrator
def build_graph(ctx: Context):
    g = StateGraph(AgentState)
    g.add_node("forecast", forecast_agent(ctx))
    g.add_node("anomaly", anomaly_agent(ctx))
    g.add_node("inventory", inventory_agent(ctx))
    g.add_node("report", report_agent(ctx))
    g.set_entry_point("forecast")
    g.add_edge("forecast", "anomaly")
    g.add_edge("anomaly", "inventory")
    g.add_edge("inventory", "report")
    g.add_edge("report", END)
    return g.compile()
