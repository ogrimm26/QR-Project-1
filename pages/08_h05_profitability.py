"""H05 profitability and quality dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st
from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.fundamentals import generate_synthetic_filings
from qr_project.h05_profitability import evaluate_h05_profitability

st.set_page_config(page_title="H05 Profitability | QR Project 1", page_icon="📈", layout="wide")
st.title("H05 · Profitability and quality")
st.caption("POINT-IN-TIME ACCOUNTING / INCREMENTAL INFORMATION / VALUE INTERACTION")
with st.sidebar:
    assets=st.slider("Synthetic securities",30,150,60,10)
    years=st.slider("History (years)",8,25,15)
    cost=st.slider("One-way trading cost (bps)",0,100,20,5)
    seed=st.number_input("Random seed",min_value=0,max_value=100000,value=105)
price_file=st.file_uploader("Monthly adjusted total-return prices CSV",type=["csv"])
market_file=st.file_uploader("Unadjusted market prices CSV (recommended)",type=["csv"])
filing_file=st.file_uploader("Point-in-time filing vintages CSV",type=["csv"])

def read_panel(upload):
    frame=pd.read_csv(upload)
    if frame.shape[1]<2:raise ValueError("Price CSV needs date and security columns")
    frame.iloc[:,0]=pd.to_datetime(frame.iloc[:,0],errors="raise")
    frame=frame.set_index(frame.columns[0]).sort_index()
    if frame.index.has_duplicates:raise ValueError("Duplicate dates")
    return frame.apply(pd.to_numeric,errors="coerce")

if price_file is None:
    daily=generate_daily_returns(n_assets=assets,n_days=252*years,seed=int(seed))
    prices=to_monthly_prices(daily)
    filings=generate_synthetic_filings(prices,seed=int(seed)+1,revision_probability=.2)
    market=prices
    st.warning("Synthetic calibration only. Firm margins are persistent by construction, but the generator does not link profitability to future stock returns.")
else:
    try:
        prices=read_panel(price_file);market=read_panel(market_file) if market_file is not None else prices
        if filing_file is None:st.error("Empirical prices require a filing-vintage CSV.");st.stop()
        filings=pd.read_csv(filing_file)
    except Exception as exc:st.error(str(exc));st.stop()
try:
    summary,diag,quint,portfolio,signals,interactions=evaluate_h05_profitability(
        prices,filings,market_prices=market,cost_bps=cost,
        min_assets=max(10,min(30,prices.shape[1]//4)))
except Exception as exc:st.error(f"Evaluation failed: {exc}");st.stop()
if market_file is None and price_file is not None:st.warning("Adjusted prices are being used as a market-cap proxy; supply unadjusted prices.")
primary=summary.loc["Gross profit / assets (primary)"];spread=summary.loc["Q5 minus Q1 return"]
a,b,c,d=st.columns(4);a.metric("Primary mean rank IC",f"{primary['mean']:.4f}");b.metric("HAC t-stat",f"{primary['hac_t']:.2f}");c.metric("Profitability Q5−Q1",f"{spread['mean']:.2%}");d.metric("Mean turnover",f"{portfolio.turnover.mean():.1%}")
st.subheader("Signal definition and timing")
st.latex(r"GP/A_{i,t}=GrossProfit_{i,\tau(i,t)}/Assets_{i,\tau(i,t)}")
st.caption("Only filing vintages available by formation date t are used; the target is t to t+1.")
st.subheader("Primary result and alternative definitions")
st.dataframe(summary.style.format({"mean":"{:.4f}","hac_t":"{:.2f}","p_value":"{:.4f}","Block bootstrap 95% low":"{:.4f}","Block bootstrap 95% high":"{:.4f}"}),use_container_width=True)
left,right=st.columns(2)
with left:
    fig=px.line(diag[["rank_ic"]].rolling(36,min_periods=18).mean(),title="36-month rolling profitability rank IC");fig.add_hline(y=0,line_dash="dash");st.plotly_chart(fig,use_container_width=True)
with right:
    fig=px.line(quint.rolling(12,min_periods=6).mean(),title="12-month average forward return by profitability quintile");st.plotly_chart(fig,use_container_width=True)
st.subheader("Does profitability help within value stocks?")
if interactions.empty:st.info("Insufficient cross-sectional observations for the value interaction.")
else:
    fig=px.line(interactions.rolling(12,min_periods=6).mean(),title="High-minus-low profitability return spread, split by valuation")
    fig.add_hline(y=0,line_dash="dash");st.plotly_chart(fig,use_container_width=True);st.dataframe(interactions.tail(12),use_container_width=True)
st.subheader("Dollar-neutral profitability sleeve")
fig=px.line(portfolio[["wealth"]],title="Net long-short wealth after proportional costs");st.plotly_chart(fig,use_container_width=True);st.dataframe(portfolio.tail(12),use_container_width=True)
st.info("Raw gross profitability is primary. Alternative ratios and neutralisations are diagnostics. Synthetic output is not evidence. Borrow, financing, market impact and capacity are omitted.")
st.caption("Methodology: docs/H05_PROFITABILITY_DEEP_DIVE.md")
