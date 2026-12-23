"""Streamlit dashboard. Reads only the files in outputs/, so it can be deployed anywhere.

Run from the project root:   streamlit run app/dashboard.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="📈", layout="wide")


@st.cache_data
def load(name, dates=None):
    return pd.read_csv(OUT / name, parse_dates=dates)


@st.cache_data
def load_json(name):
    return json.loads((OUT / name).read_text())


def has(*names):
    return all((OUT / n).exists() for n in names)


def smape(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    denom = np.abs(y) + np.abs(p)
    safe = np.where(denom == 0, 1.0, denom)
    return float(np.mean(np.where(denom == 0, 0.0, 2 * np.abs(p - y) / safe)) * 100)


metrics = json.loads((OUT / "metrics.json").read_text())
test = load("test_predictions.csv", ["date"])
fcst = load("forecast_next7.csv", ["date"])
plan = load("inventory_plan.csv")
imp = load("feature_importance.csv")

st.title("📈 Retail Demand Forecasting Platform")
st.caption(
    f"7-day-ahead sales forecasts for {metrics['n_series']} store-item series "
    f"({metrics['n_rows_total']:,} daily records, {metrics['data_start']} to {metrics['data_end']})."
)

m = metrics["test"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Model SMAPE (unseen test)", f"{m['lightgbm']['smape']:.2f}%")
k2.metric("Naive baseline SMAPE", f"{m['naive_lag7']['smape']:.2f}%")
k3.metric("Error reduction vs naive", f"{metrics['smape_improvement_vs_naive_pct']:.1f}%")
k4.metric("Series forecast", f"{len(plan)}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Forecast vs actual", "Next 7 days & inventory", "Business insights (SQL)", "Model details",
     "Multi-agent recommendations", "Research results"]
)

# ---------------------------------------------------------------- tab 1
with tab1:
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", sorted(test["store"].unique()), key="store1")
    item = c2.selectbox("Item", sorted(test["item"].unique()), key="item1")
    d = test[(test["store"] == store) & (test["item"] == item)].sort_values("date")

    fig = go.Figure()
    fig.add_scatter(x=d["date"], y=d["sales"], mode="lines", name="Actual")
    fig.add_scatter(x=d["date"], y=d["pred_lgbm"], mode="lines", name="LightGBM forecast")
    fig.add_scatter(x=d["date"], y=d["pred_naive"], mode="lines", name="Naive (same day last week)",
                    line=dict(dash="dot"))
    fig.update_layout(title=f"Store {store}, item {item}: last 90 days (unseen by the model)",
                      xaxis_title="Date", yaxis_title="Units sold", height=450)
    st.plotly_chart(fig)

    s_model = smape(d["sales"], d["pred_lgbm"])
    s_naive = smape(d["sales"], d["pred_naive"])
    st.info(f"For this series: model SMAPE **{s_model:.2f}%** vs naive **{s_naive:.2f}%**.")

# ---------------------------------------------------------------- tab 2
with tab2:
    c1, c2 = st.columns(2)
    store2 = c1.selectbox("Store", sorted(plan["store"].unique()), key="store2")
    item2 = c2.selectbox("Item", sorted(plan["item"].unique()), key="item2")

    hist = test[(test["store"] == store2) & (test["item"] == item2)].sort_values("date").tail(28)
    f = fcst[(fcst["store"] == store2) & (fcst["item"] == item2)].sort_values("date")

    fig = go.Figure()
    fig.add_scatter(x=hist["date"], y=hist["sales"], mode="lines", name="Actual (last 28 days)")
    fig.add_scatter(x=f["date"], y=f["forecast"], mode="lines+markers", name="Forecast (next 7 days)",
                    line=dict(dash="dash"))
    fig.update_layout(title=f"Store {store2}, item {item2}: recent sales and next-week forecast",
                      xaxis_title="Date", yaxis_title="Units", height=420)
    st.plotly_chart(fig)

    st.subheader(f"Inventory plan for store {store2} (next 7 days)")
    view = plan[plan["store"] == store2].sort_values("recommended_stock", ascending=False)
    st.dataframe(view, hide_index=True)
    st.download_button("Download this plan (CSV)", view.to_csv(index=False),
                       file_name=f"inventory_plan_store_{store2}.csv", mime="text/csv")
    st.caption("Recommended stock = 7-day forecast + safety stock (about 95% service level, "
               "calculated from each series' recent forecast error).")

# ---------------------------------------------------------------- tab 3
with tab3:
    monthly = load("sql_monthly.csv")
    stores = load("sql_stores.csv")
    dow = load("sql_dow.csv")
    top = load("sql_top_items.csv")
    yearly = load("sql_yearly.csv")
    season = load("sql_seasonality.csv")

    st.plotly_chart(px.line(monthly, x="month", y="units", title="Monthly units sold"))

    a, b = st.columns(2)
    a.plotly_chart(px.bar(stores, x=stores["store"].astype(str), y="units", title="Units sold by store",
                          labels={"x": "Store"}))
    b.plotly_chart(px.bar(dow, x="day_of_week", y="avg_units", title="Average daily units by weekday"))

    c, d_ = st.columns(2)
    c.plotly_chart(px.bar(season, x="month_num", y="seasonality_index",
                          title="Seasonality index by month (1.0 = average)"))
    d_.plotly_chart(px.bar(top, x=top["item"].astype(str), y="units", title="Top 10 items by units",
                           labels={"x": "Item"}))

    st.subheader("Year-over-year growth")
    st.dataframe(yearly, hide_index=True)

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Model comparison on the last 90 days (not used for training or tuning)")
    table = pd.DataFrame(metrics["test"]).T.reset_index().rename(columns={"index": "model"})
    st.dataframe(table, hide_index=True)
    st.caption("SMAPE and WAPE: lower is better. Naive = same weekday last week.")

    st.subheader("Feature importance (LightGBM gain)")
    st.plotly_chart(px.bar(imp.sort_values("importance_pct"), x="importance_pct", y="feature",
                           orientation="h", labels={"importance_pct": "Importance (%)"}))

    shap_path = OUT / "shap_summary.png"
    if shap_path.exists():
        st.subheader("SHAP summary")
        st.image(str(shap_path), caption="SHAP values (log-sales scale): how each feature pushes predictions.")

    st.markdown(
        """
**Method.** Time-based split (train, 90-day validation, 90-day test) to avoid leakage; lag, rolling and
calendar features that only use data at least 7 days old; log-transformed target; three LightGBM
configurations compared on validation, the best one evaluated once on the test window and then refit on all
data for the production forecast.
"""
    )

# ---------------------------------------------------------------- tab 5 (NEW)
with tab5:
    if not has("agent_plan.csv", "agent_backtest.csv", "agent_reports.json", "agent_meta.json"):
        st.info("Agent results not found. Run `python src/export_for_dashboard.py` once, then refresh.")
    else:
        ap = load("agent_plan.csv", ["date"])
        ab = load("agent_backtest.csv", ["date"])
        reports = load_json("agent_reports.json")
        meta = load_json("agent_meta.json")

        st.subheader("Multi-agent stock recommendations")
        st.markdown(
            "Four agents work in sequence on a shared state: **Forecast** (7-day demand and uncertainty "
            "range) → **Anomaly** (checks recent history for unusual patterns) → **Inventory** (stock plan "
            "using the newsvendor rule; raises the service level one step when risk is high) → "
            "**Report** (plain-language recommendation)."
        )

        c1, c2, c3 = st.columns(3)
        store5 = c1.selectbox("Store", sorted(ap["store"].unique()), key="store5")
        item5 = c2.selectbox("Item", sorted(ap["item"].unique()), key="item5")
        p5 = c3.select_slider("Shortage cost per unit (holding cost = 1)",
                              options=meta["shortage_costs"], value=9, key="p5")

        sel = ap[(ap["store"] == store5) & (ap["item"] == item5) & (ap["shortage_cost"] == p5)].sort_values("date")
        rep = reports[f"{store5}-{item5}-{p5}"]

        k = st.columns(4)
        k[0].metric("Expected demand (7 days)", f"{sel['expected'].sum():.0f}")
        k[1].metric("Recommended stock", f"{sel['stock'].sum():.0f}")
        k[2].metric("Service level used", f"{int(round(sel['level'].iloc[0] * 100))}th percentile")
        k[3].metric("Demand risk", sel["severity"].iloc[0].upper())

        fig = go.Figure()
        fig.add_bar(x=sel["date"], y=sel["stock"], name="Recommended stock", opacity=0.55)
        fig.add_scatter(x=sel["date"], y=sel["expected"], mode="lines+markers", name="Expected demand")
        fig.update_layout(title=f"Store {store5}, item {item5}: plan for {meta['forward_from']} onwards",
                          xaxis_title="Date", yaxis_title="Units", height=380)
        st.plotly_chart(fig)

        if rep["flags"]:
            for flag in rep["flags"]:
                st.warning(flag)
        else:
            st.success("Anomaly Agent: no unusual patterns found.")
        with st.expander("Full report written by the Report Agent"):
            st.text(rep["report"])

        st.markdown("---")
        st.subheader("Backtest: the same plan made one week earlier vs what really happened")
        bt = ab[(ab["store"] == store5) & (ab["item"] == item5) & (ab["shortage_cost"] == p5)].sort_values("date")
        fig = go.Figure()
        fig.add_bar(x=bt["date"], y=bt["stock"], name="Recommended stock", opacity=0.55)
        fig.add_scatter(x=bt["date"], y=bt["actual"], mode="lines+markers", name="Actual demand")
        fig.update_layout(title=f"Plan made on {meta['backtest_as_of']} vs actual demand",
                          xaxis_title="Date", yaxis_title="Units", height=340)
        st.plotly_chart(fig)
        leftover = float(np.maximum(bt["stock"] - bt["actual"], 0).sum())
        short_days = int((bt["actual"] > bt["stock"]).sum())
        st.info(f"This item: leftover stock **{leftover:.0f}** units; shortage on **{short_days}** of {len(bt)} days.")

        btp = ab[ab["shortage_cost"] == p5]
        served = float((btp["actual"] <= btp["stock"]).mean() * 100)
        fill = float(1 - np.maximum(btp["actual"] - btp["stock"], 0).sum() / btp["actual"].sum()) * 100
        a1, a2, a3 = st.columns(3)
        a1.metric("Series in backtest", f"{btp[['store', 'item']].drop_duplicates().shape[0]}")
        a2.metric("Days with no shortage", f"{served:.1f}%")
        a3.metric("Fill rate", f"{fill:.1f}%")
        st.caption("Backtest covers a single week, so treat these figures as a demonstration. "
                   "Holding and shortage costs are assumed, not real retailer data.")

        st.markdown("---")
        st.subheader("Demand-risk overview (all series)")
        sev = (ap.drop_duplicates(["store", "item"])["severity"]
               .value_counts().reindex(["low", "medium", "high"]).fillna(0).reset_index())
        sev.columns = ["severity", "series"]
        st.plotly_chart(px.bar(sev, x="severity", y="series", title="Series by demand-risk level",
                               color="severity",
                               color_discrete_map={"low": "#54A24B", "medium": "#F2B134", "high": "#E45756"}))
        high = (ap[(ap["shortage_cost"] == p5) & (ap["severity"] == "high")]
                .groupby(["store", "item"], as_index=False)
                .agg(week_expected=("expected", "sum"), week_stock=("stock", "sum")))
        st.write(f"**High-risk series ({len(high)}):**")
        st.dataframe(high.round(1), hide_index=True)
        st.caption("Anomaly thresholds (e.g. 25% trend change, 3 standard deviations) are assumed "
                   "values set in src/agents.py, not tuned on data.")

# ---------------------------------------------------------------- tab 6 (NEW)
with tab6:
    st.subheader("Research results")
    st.markdown(
        "Experiments behind the project: a multi-model benchmark, three ways of estimating forecast "
        "uncertainty, and an inventory simulation that judges each method by cost and service level."
    )

    st.markdown("### 1. Model benchmark (rolling-origin cross-validation)")
    if has("benchmark_results.csv"):
        br = load("benchmark_results.csv")
        summ = (br.groupby("model")[["SMAPE", "MAE", "WAPE"]].mean().round(2)
                .sort_values("SMAPE").reset_index())
        st.dataframe(summ, hide_index=True)
        st.caption(f"Mean over {br['fold'].nunique()} time folds. Lower is better. "
                   "Models that score almost the same should be treated as tied.")
        if has("benchmark.png"):
            st.image(str(OUT / "benchmark.png"))
    else:
        st.info("Run `python src/benchmark.py` to create these results.")

    st.markdown("### 2. Does each uncertainty method hit its target service level?")
    if has("probabilistic_results.csv"):
        st.dataframe(load("probabilistic_results.csv"), hide_index=True)
        st.caption("coverage should be close to target_level. pinball_loss: lower is better. "
                   "Single test window; see section 4 for the repeated test.")
    else:
        st.info("Run `python src/probabilistic.py` to create these results.")

    st.markdown("### 3. Inventory simulation (newsvendor, daily stocking)")
    if has("inventory_results.csv"):
        st.dataframe(load("inventory_results.csv"), hide_index=True)
        if has("inventory_cost.png"):
            st.image(str(OUT / "inventory_cost.png"))
        st.caption("Holding cost = 1 and shortage costs of 1, 4, 9 and 19 are ASSUMED values. "
                   "'Point forecast only' means no safety stock.")
    else:
        st.info("Run `python src/inventory_sim.py` to create these results.")

    st.markdown("### 4. Robust comparison: 3 time windows with bootstrap confidence intervals")
    if has("phase2_summary.csv"):
        st.dataframe(load("phase2_summary.csv"), hide_index=True)
        if has("phase2_results.png"):
            st.image(str(OUT / "phase2_results.png"))
        st.caption("mean_abs_item_gap: how far each item's real coverage is from the target (lower is better). "
                   "cost_vs_gaussian_pct: if the confidence interval (ci_low to ci_high) includes 0, "
                   "the difference may be noise. conformal_adaptive scales corrections by each item's own variability.")
    else:
        st.info("Run `python src/phase2_robust.py` to create these results.")

    st.markdown("### 5. Second dataset: Rossmann Store Sales (validation)")
    ross, ross_base = ROOT / "outputs_ross", ROOT / "outputs_ross_base"
    if not (ross / "benchmark_results.csv").exists():
        st.info("Rossmann results not found. See the Rossmann steps in the project notes.")
    else:
        def _bench(folder):
            b = pd.read_csv(folder / "benchmark_results.csv")
            return b.groupby("model")[["SMAPE"]].mean().round(2)
        with_f = _bench(ross).rename(columns={"SMAPE": "SMAPE (with promo and holiday features)"})
        if (ross_base / "benchmark_results.csv").exists():
            table = _bench(ross_base).rename(columns={"SMAPE": "SMAPE (sales history only)"}).join(with_f)
        else:
            table = with_f
        st.dataframe(table.sort_values(table.columns[-1]).reset_index(), hide_index=True)
        st.caption("Same pipeline, different retailer: 1,115 drugstores, open days only. "
                   "Promotions and holidays are known in advance, so they can be used as features. "
                   "Lower SMAPE is better.")
        if (ross / "phase2_summary.csv").exists():
            st.write("**Uncertainty methods on Rossmann (repeated windows, bootstrap CIs)**")
            st.dataframe(pd.read_csv(ross / "phase2_summary.csv"), hide_index=True)
            if (ross / "phase2_results.png").exists():
                st.image(str(ross / "phase2_results.png"))
