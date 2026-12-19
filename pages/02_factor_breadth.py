"""Synthetic calibration dashboard for factor breadth hypotheses H25-H27."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.factor_breadth import evaluate_factor_breadth
from qr_project.multifactor import build_characteristics, standardize_characteristics

st.set_page_config(
    page_title="Factor Breadth Lab | QR Project 1",
    page_icon="📐",
    layout="wide",
)
st.title("Factor Breadth Lab")
st.caption("SPECTRAL FACTOR REDUNDANCY / EFFECTIVE BREADTH / STRESS SENSITIVITY")

with st.sidebar:
    st.header("Calibration controls")
    n_assets = st.slider("Synthetic securities", 20, 100, 40, 5)
    years = st.slider("History (years)", 5, 20, 10)
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=41)


@st.cache_data(show_spinner=False)
def run_calibration(n_assets: int, years: int, seed: int):
    daily = generate_daily_returns(
        n_assets=n_assets, n_days=252 * years, seed=seed
    )
    prices = to_monthly_prices(daily)
    raw = build_characteristics(prices)
    factors = standardize_characteristics(raw)
    returns = prices.pct_change(fill_method=None)
    summary, diagnostics = evaluate_factor_breadth(factors, returns)
    return summary, diagnostics


summary, diagnostics = run_calibration(n_assets, years, int(seed))
st.warning(
    "This page currently uses synthetic price characteristics only. It validates "
    "the spectral diagnostics and dashboard plumbing; it is not empirical evidence "
    "about factor crowding or a live-market volatility regime."
)

supported = int(summary["Status"].eq("Supported").sum())
insufficient = int(summary["Status"].eq("Insufficient evidence").sum())
left, middle, right = st.columns(3)
left.metric("Predeclared tests", len(summary))
middle.metric("Supported", supported)
right.metric("Insufficient evidence", insufficient)

st.subheader("H25–H27 hypothesis results")
st.dataframe(
    summary.style.format({
        "Effect": "{:.4f}", "HAC t-stat": "{:.2f}",
        "p-value": "{:.4f}", "q-value": "{:.4f}",
    }),
    use_container_width=True,
)

st.subheader("Factor spectrum through time")
fig = px.line(
    diagnostics[["effective_rank", "top_eigenvalue_share"]],
    title="Effective rank and dominant eigenvalue share",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Factor redundancy and market state")
left, right = st.columns(2)
with left:
    fig = px.line(
        diagnostics[["mean_abs_factor_correlation"]],
        title="Mean absolute pairwise factor correlation",
    )
    st.plotly_chart(fig, use_container_width=True)
with right:
    fig = px.scatter(
        diagnostics,
        x="lagged_market_volatility",
        y="effective_rank",
        title="H25 · Effective rank versus lagged volatility",
        trendline="ols",
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Predictive breadth diagnostic")
fig = px.scatter(
    diagnostics,
    x="effective_rank",
    y="next_month_cross_sectional_dispersion",
    title="H27 · Effective rank versus next-month cross-sectional dispersion",
    trendline="ols",
)
st.plotly_chart(fig, use_container_width=True)

st.download_button(
    "Download H25–H27 summary and monthly diagnostics",
    data=summary.join(diagnostics).to_csv().encode("utf-8"),
    file_name="factor_breadth_H25_H27.csv",
    mime="text/csv",
)
