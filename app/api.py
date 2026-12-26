"""FastAPI service.

  GET /health                                         service status
  GET /forecast?store=1&item=1                        next 7 days of predicted sales (LightGBM)
  GET /recommendation?store=1&item=1&shortage_cost=9  stock plan from the 4-agent system

Run from the project root:   uvicorn app.api:app --reload
Then open:                   http://127.0.0.1:8000/docs
"""
import os
import sys
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)                      # the research code uses paths relative to the project root
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURES, build_forecast_frame, predict_units  # noqa: E402

app = FastAPI(
    title="Retail Demand Forecast API",
    version="2.0.0",
    description="7-day-ahead sales forecasts per store and item, plus stock recommendations "
                "from a multi-agent system (Forecast, Anomaly, Inventory and Report agents).",
)

model = joblib.load(ROOT / "models" / "lgbm_model.pkl")
history = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"])

# Agent system. Optional: if it cannot load, the original endpoints keep working.
agent_ctx, agent_graph, agent_error = None, None, None
try:
    from agents import Context, build_graph  # noqa: E402

    agent_ctx = Context()
    agent_graph = build_graph(agent_ctx)
except Exception as exc:  # noqa: BLE001
    agent_error = f"{type(exc).__name__}: {exc}"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "history_ends": str(history["date"].max().date()),
        "series": int(history[["store", "item"]].drop_duplicates().shape[0]),
        "agents": "ready" if agent_graph is not None else f"unavailable ({agent_error})",
    }


@app.get("/forecast")
def forecast(store: int, item: int):
    series = history[(history["store"] == store) & (history["item"] == item)]
    if series.empty:
        raise HTTPException(status_code=404, detail=f"No history for store={store}, item={item}")

    frame = build_forecast_frame(series)
    frame["forecast"] = predict_units(model, frame[FEATURES]).round(1)

    return {
        "store": store,
        "item": item,
        "horizon_days": 7,
        "forecast": [
            {"date": str(d.date()), "units": float(u)}
            for d, u in zip(frame["date"], frame["forecast"])
        ],
        "total_units_7d": round(float(frame["forecast"].sum()), 1),
    }


@app.get("/recommendation")
def recommendation(
    store: int,
    item: int,
    shortage_cost: float = Query(9.0, gt=0, description="cost of each unit short (ASSUMED)"),
    holding_cost: float = Query(1.0, gt=0, description="cost of each leftover unit (ASSUMED)"),
    as_of: Optional[str] = Query(None, description="last known date, e.g. 2017-12-24 (backtest)"),
):
    """Run the Forecast -> Anomaly -> Inventory -> Report agents for one store-item."""
    if agent_graph is None:
        raise HTTPException(status_code=503, detail=f"Agent system not available: {agent_error}")
    if (store, item) not in agent_ctx.groups:
        raise HTTPException(status_code=404, detail=f"No history for store={store}, item={item}")

    state = {"store": store, "item": item, "holding_cost": holding_cost,
             "shortage_cost": shortage_cost}
    if as_of:
        try:
            pd.Timestamp(as_of)
        except ValueError:
            raise HTTPException(status_code=400, detail="as_of must look like 2017-12-24")
        state["as_of"] = as_of
    try:
        out = agent_graph.invoke(state)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return {
        "store": store,
        "item": item,
        "history_ends": out["as_of"],
        "demand_risk": out["severity"],
        "risk_flags": out["flags"],
        "service_level_used": out["level_used"],
        "reason": out["level_reason"],
        "week_summary": out["summary"],
        "daily_plan": out["plan"],
        "report": out["report"],
    }
