"""Dashboard for out-of-sample momentum signal persistence H28-H30."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.factors import momentum_signal
from qr_project.signal_persistence import evaluate_signal_persistence

st.set_page_config(
    page_title="Signal Persistence | QR Project 1",
    page_icon="📈",
    layout="wide",
)
st.title("Signal Persistence Lab")
st.caption("WALK-FORWARD IC FORECASTS / TEMPORAL PERSISTENCE / BENCHMARKED OOS SKILL")

with st.sidebar:
    st.header("Calibration controls")
    n_assets = st.slider("Synthetic securities", 20, 100, 40, 5)
    years = st.slider("History (years)", 5, 20, 12)
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=73)


@st.cache_data(show_spinner=False)
def run_calibration(n_assets: int, years: int, seed: int):
    daily = generate_daily_returns(
        n_assets=n_assets, n_days=252 * years, seed=seed
    )
    prices = to_monthly_prices(daily)
    signal = momentum_signal(prices, lookback=12, skip=1)
    return evaluate_signal_persistence(signal, prices)


summary, diagnostics = run_calibration(n_assets, years, int(seed))
st.warning(
    "Synthetic calibration only. This page validates the forecasting pipeline; "
    "it is not evidence that momentum IC is forecastable in live markets."
)
left, middle, right = st.columns(3)
left.metric("Predeclared tests", len(summary))
middle.metric("Supported", int(summary["Status"].eq("Supported").sum()))
right.metric("OOS forecast months", int(diagnostics["ar1_forecast"].notna().sum()))

st.subheader("H28-H30 results")
st.dataframe(
    summary.style.format({
        "Effect": "{:.4f}", "HAC t-stat": "{:.2f}",
        "p-value": "{:.4f}", "q-value": "{:.4f}",
        "OOS R-squared": "{:.3f}",
    }),
    use_container_width=True,
)

st.subheader("Realised and forecast rank IC")
forecast_columns = [
    "momentum_rank_ic_1m", "ar1_forecast", "expanding_mean_forecast"
]
fig = px.line(
    diagnostics[forecast_columns],
    title="One-step-ahead momentum IC forecasts",
)
fig.add_hline(y=0, line_dash="dash", line_color="gray")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Persistence diagnostics")
left, right = st.columns(2)
with left:
    fig = px.scatter(
        diagnostics,
        x="lagged_rank_ic_1m",
        y="momentum_rank_ic_1m",
        trendline="ols",
        title="H28 · Prior-month IC versus current IC",
    )
    st.plotly_chart(fig, use_container_width=True)
with right:
    fig = px.scatter(
        diagnostics,
        x="trailing_12m_mean_rank_ic",
        y="momentum_rank_ic_1m",
        trendline="ols",
        title="H29 · Trailing IC state versus current IC",
    )
    st.plotly_chart(fig, use_container_width=True)

loss = diagnostics["benchmark_minus_ar1_squared_error"].dropna()
fig = px.line(
    loss.cumsum(),
    title="H30 · Cumulative squared-error improvement over expanding mean",
)
fig.add_hline(y=0, line_dash="dash", line_color="gray")
st.plotly_chart(fig, use_container_width=True)

st.download_button(
    "Download H28-H30 summary and diagnostics",
    data=summary.join(diagnostics).to_csv().encode("utf-8"),
    file_name="signal_persistence_H28_H30.csv",
    mime="text/csv",
)
