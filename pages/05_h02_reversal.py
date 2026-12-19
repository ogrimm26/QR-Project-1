"""Readable research dashboard for the H02 short-term reversal deep dive."""
import pandas as pd
import plotly.express as px
import streamlit as st

from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.reversal_deep_dive import evaluate_h02_reversal

st.set_page_config(
    page_title="H02 Reversal Deep Dive | QR Project 1",
    page_icon="↩️",
    layout="wide",
)
st.title("H02 · Short-term reversal")
st.caption("LATEST-MONTH LOSERS / MICROSTRUCTURE CONTAMINATION / LIQUIDITY / NET IMPLEMENTATION")

with st.sidebar:
    st.header("Calibration controls")
    assets = st.slider("Synthetic securities", 30, 150, 60, 10)
    years = st.slider("History (years)", 8, 25, 15)
    cost_bps = st.slider("One-way trading cost (bps)", 0, 100, 20, 5)
    quantile = st.slider("Long / short quantile", 0.05, 0.40, 0.20, 0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=91)

st.subheader("Use empirical panels or synthetic calibration")
st.markdown(
    "Monthly adjusted prices are required. Optional daily adjusted prices allow "
    "the formation month to be split into its earlier portion and final five trading "
    "sessions. Optional market-cap, industry and dollar-volume panels must be "
    "point-in-time and have the same monthly dates and security columns."
)
price_file = st.file_uploader("Monthly adjusted prices CSV", type=["csv"], key="h02_prices")
daily_file = st.file_uploader("Daily adjusted prices CSV (optional)", type=["csv"], key="h02_daily")
midquote_file = st.file_uploader("Daily closing midquote prices CSV (optional)", type=["csv"], key="h02_midquotes")
cap_file = st.file_uploader("Point-in-time market capitalisation CSV (optional)", type=["csv"], key="h02_cap")
industry_file = st.file_uploader("Point-in-time industry labels CSV (optional)", type=["csv"], key="h02_industry")
volume_file = st.file_uploader("Point-in-time dollar volume CSV (optional)", type=["csv"], key="h02_volume")


def read_panel(upload, *, numeric: bool):
    frame = pd.read_csv(upload)
    if frame.shape[1] < 2:
        raise ValueError("CSV needs a date column and at least one asset column.")
    date_column = frame.columns[0]
    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
    frame = frame.set_index(date_column).sort_index()
    if frame.index.has_duplicates:
        raise ValueError("CSV contains duplicate dates.")
    if numeric:
        frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame


if price_file is not None:
    try:
        prices = read_panel(price_file, numeric=True)
        daily_prices = read_panel(daily_file, numeric=True) if daily_file is not None else None
        daily_midquotes = read_panel(midquote_file, numeric=True) if midquote_file is not None else None
        market_cap = read_panel(cap_file, numeric=True) if cap_file is not None else None
        industries = read_panel(industry_file, numeric=False) if industry_file is not None else None
        dollar_volume = read_panel(volume_file, numeric=True) if volume_file is not None else None
        summary, diagnostics, quantiles, portfolio = evaluate_h02_reversal(
            prices, daily_prices=daily_prices, daily_midquotes=daily_midquotes,
            market_cap=market_cap, industries=industries,
            dollar_volume=dollar_volume,
            min_assets=max(10, min(30, prices.shape[1] // 4)),
            cost_bps=cost_bps, quantile=quantile,
        )
        st.info(
            "Uploaded-data mode. Daily and monthly prices should use the same "
            "adjustment convention and permanent security identifiers. The "
            "quality of conclusions depends on survivorship-aware membership, "
            "delisting returns, and point-in-time liquidity/control panels."
        )
    except Exception as exc:
        st.error(f"Could not evaluate uploaded panels: {exc}")
        st.stop()
else:
    @st.cache_data(show_spinner=False)
    def run_calibration(assets: int, years: int, cost_bps: int, quantile: float, seed: int):
        daily_returns = generate_daily_returns(
            n_assets=assets, n_days=252 * years, seed=seed
        )
        daily_prices = (1.0 + daily_returns).cumprod()
        monthly_prices = to_monthly_prices(daily_returns)
        results = evaluate_h02_reversal(
            monthly_prices, daily_prices=daily_prices,
            min_assets=max(10, assets // 4), cost_bps=cost_bps,
            quantile=quantile, bootstrap_repetitions=1000, seed=seed,
        )
        return (monthly_prices,) + results

    prices, summary, diagnostics, quantiles, portfolio = run_calibration(
        assets, years, cost_bps, quantile, int(seed)
    )
    st.warning(
        "Synthetic calibration only. The generator does not encode a reversal "
        "premium or realistic bid–ask bounce, spreads, or market impact. These "
        "outputs validate timing and software behaviour, not market evidence."
    )

primary = summary.loc["Rank Ic"]
usable = diagnostics["rank_ic"].dropna()
net = portfolio["net_return"].dropna()
a, b, c, d = st.columns(4)
a.metric("Usable IC months", len(usable))
b.metric("Mean primary rank IC", f"{primary['Mean']:.4f}")
c.metric("Primary HAC t-stat", f"{primary['HAC t-stat']:.2f}")
d.metric("Mean net L/S return", f"{net.mean():.2%}" if len(net) else "—")

st.subheader("Research definition")
st.markdown(
    r"""
    At formation month $t$, the reversal score is
    \[
    REV_{i,t}^{1m}=-\left(\frac{P_{i,t}}{P_{i,t-1}}-1\right).
    \]
    A high score means a poor return over the most recently completed month.
    It predicts the next holding-period return
    \[
    R_{i,t\rightarrow t+1}=\frac{P_{i,t+1}}{P_{i,t}}-1.
    \]
    """
)

st.subheader("Primary result and predeclared diagnostics")
st.caption(
    "Only the raw latest-completed-month reversal rank IC is the confirmatory H02 test. "
    "Winsorisation, liquidity buckets, neutralisation, daily subperiods and "
    "alternative lags are mechanism/sensitivity diagnostics. Their nominal "
    "p-values are not independent discoveries."
)
st.dataframe(
    summary.style.format({
        "Mean": "{:.4f}", "HAC t-stat": "{:.2f}",
        "Nominal p-value": "{:.4f}",
        "Block-bootstrap 95% low": "{:.4f}",
        "Block-bootstrap 95% high": "{:.4f}",
    }),
    use_container_width=True,
)

left, right = st.columns(2)
with left:
    fig = px.line(
        diagnostics[["rank_ic"]].rolling(36, min_periods=18).mean(),
        title="36-month rolling primary rank IC",
        labels={"value": "Rank IC", "index": "Formation month"},
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)
with right:
    columns = [c for c in (
        "rank_ic", "winsorized_rank_ic", "one_month_stale_rank_ic"
    ) if c in diagnostics]
    fig = px.line(
        diagnostics[columns].rolling(12, min_periods=6).mean(),
        title="Current-month reversal versus stale-signal diagnostic",
        labels={"value": "Rank IC", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)

if "midquote_rank_ic" in diagnostics:
    st.subheader("Trade-close versus midquote reversal")
    st.markdown(
        "The midquote series is a daily closing bid–ask midpoint. Its monthly "
        "reversal signal and forward return are both computed from midquotes. "
        "If close-price reversal is strong but midquote reversal is weak, that "
        "is consistent with transaction-price bounce. This comparison requires "
        "reliable, synchronised closing quotes and consistent corporate-action "
        "adjustments."
    )
    fig = px.line(
        diagnostics[["rank_ic", "midquote_rank_ic"]].rolling(12, min_periods=6).mean(),
        title="Rolling rank IC: adjusted closes versus closing midquotes",
        labels={"value": "Rank IC", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)

if {"pre_final_5d_rank_ic", "final_5d_rank_ic"}.issubset(diagnostics.columns):
    st.subheader("Microstructure diagnostic: earlier month versus final five sessions")
    st.markdown(
        "The two lines are rank ICs for reversal measured before the final five "
        "trading sessions and during those final five sessions. A result confined "
        "to the final sessions is consistent with microstructure contamination, "
        "but is not proof of bid–ask bounce. Daily bid/ask quotes and trade data "
        "would be needed for a stronger identification."
    )
    fig = px.line(
        diagnostics[["pre_final_5d_rank_ic", "final_5d_rank_ic"]].rolling(
            12, min_periods=6
        ).mean(),
        title="Rolling IC by within-month reversal component",
        labels={"value": "Rank IC", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)

if {"low_liquidity_rank_ic", "high_liquidity_rank_ic"}.issubset(diagnostics.columns):
    st.subheader("Liquidity-conditioned reversal")
    fig = px.line(
        diagnostics[["low_liquidity_rank_ic", "high_liquidity_rank_ic"]].rolling(
            12, min_periods=6
        ).mean(),
        title="Low- versus high-dollar-volume terciles",
        labels={"value": "Rank IC", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Portfolio economics")
left, right = st.columns(2)
with left:
    fig = px.line(
        (1 + portfolio[["gross_return", "net_return"]].fillna(0)).cumprod(),
        title="Dollar-neutral 100% long / 100% short wealth",
        labels={"value": "Growth of 1 unit", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)
with right:
    fig = px.line(
        portfolio[["turnover", "cost"]],
        title="One-way turnover and proportional cost",
        labels={"value": "Turnover / cost", "index": "Formation month"},
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Trading-cost sensitivity")
cost_sweep = pd.DataFrame({
    f"{bps} bps": (
        1 + (
            portfolio["gross_return"]
            - portfolio["turnover"].fillna(0.0) * bps / 10_000.0
        ).fillna(0.0)
    ).cumprod()
    for bps in (0, 10, 20, 50, 100)
})
fig = px.line(
    cost_sweep,
    title="Cumulative wealth under proportional one-way cost scenarios",
    labels={"value": "Growth of 1 unit", "index": "Formation month"},
)
st.plotly_chart(fig, use_container_width=True)
st.caption(
    "Cost curves are transparent bps scenarios applied to measured one-way "
    "turnover. They are not estimated effective spreads or market-impact costs."
)

st.subheader("Interpretation")
st.markdown(
    """
    - **Rank IC** tests cross-sectional ordering. It is not portfolio P&L.
    - **Liquidity concentration** can reflect compensation for supplying
      immediacy, but can also reflect wider spreads and more severe price noise.
    - **Final-five-session concentration** is a warning sign for microstructure
      contamination, not a standalone bid–ask-bounce test.
    - **Net portfolio returns** use a transparent proportional turnover cost.
      Borrow fees, financing, spread asymmetry, market impact, capacity and
      intramonth execution are not yet modelled.
    - **Neutralised ICs** require genuine point-in-time size and industry panels.
    - The primary H02 result must be interpreted using the BH-adjusted q-value
      from the main H01–H15 family, not by selecting a favourable diagnostic.
    """
)

st.download_button(
    "Download H02 summary and monthly diagnostics",
    data=summary.join(diagnostics).join(quantiles).join(portfolio).to_csv().encode("utf-8"),
    file_name="H02_reversal_deep_dive.csv",
    mime="text/csv",
)
