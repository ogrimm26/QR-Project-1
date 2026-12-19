"""Readable research dashboard for the H01 12-1 momentum deep dive."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.momentum_deep_dive import evaluate_h01_momentum

st.set_page_config(
    page_title="H01 Momentum Deep Dive | QR Project 1",
    page_icon="📊",
    layout="wide",
)
st.title("H01 · 12–1 Momentum")
st.caption("SIGNAL DEFINITION / CROSS-SECTIONAL EVIDENCE / NEUTRALISATION / PORTFOLIO ECONOMICS")

with st.sidebar:
    st.header("Calibration controls")
    assets = st.slider("Synthetic securities", 20, 150, 60, 10)
    years = st.slider("History (years)", 8, 25, 15)
    cost_bps = st.slider("One-way trading cost (bps)", 0, 50, 10)
    quantile = st.slider("Long / short quantile", 0.05, 0.40, 0.20, 0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=73)

st.subheader("Use a real monthly panel or synthetic calibration")
st.markdown(
    "Upload a wide monthly adjusted-price panel. The first column must be dates; "
    "remaining columns are stable security identifiers. Optional market-cap and "
    "industry panels must have exactly the same dates and columns."
)
price_file = st.file_uploader("Monthly adjusted prices CSV", type=["csv"], key="h01_prices")
cap_file = st.file_uploader("Point-in-time market capitalisation CSV (optional)", type=["csv"], key="h01_cap")
industry_file = st.file_uploader("Point-in-time industry labels CSV (optional)", type=["csv"], key="h01_industry")


def read_panel(upload, *, numeric: bool):
    frame = pd.read_csv(upload)
    if frame.shape[1] < 2:
        raise ValueError("CSV needs a date column and at least one asset column.")
    date_column = frame.columns[0]
    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
    frame = frame.set_index(date_column).sort_index()
    if frame.index.has_duplicates:
        raise ValueError("CSV contains duplicate monthly dates.")
    if numeric:
        frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame


if price_file is not None:
    try:
        prices = read_panel(price_file, numeric=True)
        market_cap = read_panel(cap_file, numeric=True) if cap_file is not None else None
        industries = read_panel(industry_file, numeric=False) if industry_file is not None else None
        summary, diagnostics, quantiles, portfolio = evaluate_h01_momentum(
            prices, market_cap=market_cap, industries=industries,
            min_assets=max(10, min(30, prices.shape[1] // 4)),
            cost_bps=cost_bps, quantile=quantile,
        )
        empirical = True
        st.info(
            "Uploaded-data mode. Results are only as credible as the supplied "
            "adjusted prices, stable identifiers, historical universe, delisting "
            "returns, and point-in-time control panels."
        )
    except Exception as exc:
        st.error(f"Could not evaluate uploaded panels: {exc}")
        st.stop()
else:
    @st.cache_data(show_spinner=False)
    def run_calibration(assets: int, years: int, cost_bps: int, quantile: float, seed: int):
        daily = generate_daily_returns(
            n_assets=assets, n_days=252 * years, seed=seed
        )
        synthetic_prices = to_monthly_prices(daily)
        results = evaluate_h01_momentum(
            synthetic_prices, min_assets=max(10, assets // 4),
            cost_bps=cost_bps, quantile=quantile,
            bootstrap_repetitions=1000, seed=seed,
        )
        return (synthetic_prices,) + results

    prices, summary, diagnostics, quantiles, portfolio = run_calibration(
        assets, years, cost_bps, quantile, int(seed)
    )
    empirical = False
    st.warning(
        "Synthetic calibration only. The generated universe has no calibrated "
        "momentum premium. These outputs validate timing, inference, and portfolio "
        "plumbing; they are not empirical evidence. Upload real panels to run the "
        "neutralisation and empirical workflow."
    )

usable = diagnostics["rank_ic"].dropna()
net = portfolio["net_return"].dropna()
left, middle, right, final = st.columns(4)
left.metric("Usable IC months", len(usable))
middle.metric("Mean rank IC", f"{usable.mean():.4f}" if len(usable) else "—")
right.metric("Mean net L/S return", f"{net.mean():.2%}" if len(net) else "—")
final.metric("Median monthly turnover", f"{portfolio['turnover'].median():.1%}")

st.subheader("Research definition")
st.markdown(
    r"""
    At formation month $t$, the signal is
    [
    MOM_{t}^{12-1}=\frac{P_{t-2}}{P_{t-13}}-1,
    ]
    which excludes the most recently completed month $t-1$. It predicts
    the holding-period return $P_{t+1}/P_t-1$. The same formation and
    outcome convention is used for ICs, quantiles, and the long–short test.
    """
)

st.subheader("Primary evidence")
st.dataframe(
    summary.style.format({
        "Mean": "{:.4f}", "HAC t-stat": "{:.2f}", "p-value": "{:.4f}",
        "Block-bootstrap 95% low": "{:.4f}",
        "Block-bootstrap 95% high": "{:.4f}",
    }),
    use_container_width=True,
)

left, right = st.columns(2)
with left:
    fig = px.line(
        diagnostics[["rank_ic"]].rolling(36, min_periods=18).mean(),
        title="36-month rolling mean rank IC",
        labels={"value": "Rank IC", "index": "Formation month"},
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)
with right:
    fig = px.line(
        quantiles[["Q1", "Q2", "Q3", "Q4", "Q5"]],
        title="Forward returns by momentum quintile",
        labels={"value": "Forward return", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Portfolio implementation")
wealth = (1 + portfolio[["gross_return", "net_return"]].fillna(0)).cumprod()
fig = px.line(
    wealth,
    title="Dollar-neutral 100% long / 100% short wealth",
    labels={"value": "Growth of 1 unit", "index": "Formation month"},
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    fig = px.line(
        portfolio[["turnover", "cost"]],
        title="One-way turnover and proportional cost",
        labels={"value": "Turnover / cost", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)
with right:
    fig = px.line(
        portfolio[["gross_return", "net_return"]],
        title="Gross versus net monthly returns",
        labels={"value": "Return", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)

st.caption("The isolated H01 p-values are nominal diagnostics. For family-level decisions, use the BH-adjusted H01 q-value in the main 15-hypothesis suite; do not select significant robustness variants after the fact.")

st.subheader("Methodological interpretation")
st.markdown(
    """
    - **Rank IC** measures cross-sectional ordering, not portfolio profitability.
    - **HAC inference** allows serial dependence in monthly IC; the block-bootstrap
      interval is a complementary dependence-aware uncertainty check.
    - **Size/industry-neutral ICs** are reported only when matching point-in-time
      control panels are uploaded.
    - **Q5−Q1** tests monotonicity; the long–short portfolio additionally exposes
      turnover and a transparent proportional cost assumption.
    - This is not yet a capacity or execution model: borrow fees, financing,
      market impact, liquidity limits, and delisting recovery uncertainty remain.
    """
)

st.download_button(
    "Download H01 summary and monthly research outputs",
    data=summary.join(diagnostics).join(quantiles).join(portfolio).to_csv().encode("utf-8"),
    file_name="H01_momentum_deep_dive.csv",
    mime="text/csv",
)
