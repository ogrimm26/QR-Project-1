"""H06 conservative investment dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st
from qr_project.data import generate_daily_returns,to_monthly_prices
from qr_project.fundamentals import generate_synthetic_filings
from qr_project.h06_investment import evaluate_h06_conservative_investment

st.set_page_config(page_title="H06 Investment | QR Project 1",page_icon="📉",layout="wide")
st.title("H06 · Conservative investment")
st.caption("POINT-IN-TIME ASSET GROWTH / PROFITABILITY INTERACTION / IMPLEMENTATION COSTS")
with st.sidebar:
    assets=st.slider("Synthetic securities",30,150,60,10)
    years=st.slider("History (years)",8,25,15)
    cost=st.slider("One-way trading cost (bps)",0,100,20,5)
    seed=st.number_input("Random seed",min_value=0,max_value=100000,value=106)
price_file=st.file_uploader("Monthly adjusted total-return prices CSV",type=["csv"])
market_file=st.file_uploader("Unadjusted market prices CSV (recommended)",type=["csv"])
filing_file=st.file_uploader("Point-in-time filing vintages CSV",type=["csv"])

def read_panel(upload):
    f=pd.read_csv(upload)
    if f.shape[1]<2:raise ValueError("Price CSV needs date and security columns")
    f.iloc[:,0]=pd.to_datetime(f.iloc[:,0],errors="raise");f=f.set_index(f.columns[0]).sort_index()
    if f.index.has_duplicates:raise ValueError("Duplicate dates")
    return f.apply(pd.to_numeric,errors="coerce")

if price_file is None:
    daily=generate_daily_returns(n_assets=assets,n_days=252*years,seed=int(seed))
    prices=to_monthly_prices(daily);filings=generate_synthetic_filings(prices,seed=int(seed)+1,revision_probability=.2);market=prices
    st.warning("Synthetic calibration only. Firm growth parameters are persistent by construction but independent of simulated future returns.")
else:
    try:
        prices=read_panel(price_file);market=read_panel(market_file) if market_file is not None else prices
        if filing_file is None:st.error("Empirical prices require a filing-vintage CSV.");st.stop()
        filings=pd.read_csv(filing_file)
    except Exception as exc:st.error(str(exc));st.stop()
try:
    summary,diag,quint,portfolio,signals,inter=evaluate_h06_conservative_investment(prices,filings,market_prices=market,cost_bps=cost,min_assets=max(10,min(30,prices.shape[1]//4)))
except Exception as exc:st.error(f"Evaluation failed: {exc}");st.stop()
if market_file is None and price_file is not None:st.warning("Adjusted prices are being used as a market-cap proxy; supply unadjusted prices.")
primary=summary.loc["Negative asset growth (primary)"];spread=summary.loc["Conservative minus aggressive return"]
a,b,c,d=st.columns(4);a.metric("Primary mean rank IC",f"{primary['mean']:.4f}");b.metric("HAC t-stat",f"{primary['hac_t']:.2f}");c.metric("Conservative−aggressive",f"{spread['mean']:.2%}");d.metric("Mean turnover",f"{portfolio.turnover.mean():.1%}")
st.subheader("Signal definition")
st.latex(r"CI_{i,t}=-\left(\frac{Assets_{i,\tau(t)}}{Assets_{i,\tau(t)-1y}}-1\right)")
st.caption("Latest filing vintage known at t; annual fiscal-period comparison; forward return t to t+1.")
st.subheader("Primary result and neutralisation diagnostics")
st.dataframe(summary.style.format({"mean":"{:.4f}","hac_t":"{:.2f}","p_value":"{:.4f}","Block bootstrap 95% low":"{:.4f}","Block bootstrap 95% high":"{:.4f}"}),use_container_width=True)
left,right=st.columns(2)
with left:
    fig=px.line(diag[["rank_ic"]].rolling(36,min_periods=18).mean(),title="36-month rolling conservative-investment rank IC");fig.add_hline(y=0,line_dash="dash");st.plotly_chart(fig,use_container_width=True)
with right:
    fig=px.line(quint.rolling(12,min_periods=6).mean(),title="12-month average return by asset-growth quintile");st.plotly_chart(fig,use_container_width=True)
st.subheader("Does profitability condition the investment effect?")
if inter.empty:st.info("Insufficient cross-sectional observations for the interaction.")
else:
    fig=px.line(inter.rolling(12,min_periods=6).mean(),title="Conservative-minus-aggressive spread by profitability group");fig.add_hline(y=0,line_dash="dash");st.plotly_chart(fig,use_container_width=True);st.dataframe(inter.tail(12),use_container_width=True)
st.subheader("Dollar-neutral conservative-investment sleeve")
fig=px.line(portfolio[["wealth"]],title="Net long-short wealth after proportional costs");st.plotly_chart(fig,use_container_width=True);st.dataframe(portfolio.tail(12),use_container_width=True)
st.info("Raw negative asset growth is primary. Neutralisations and conditional spreads are diagnostics. Synthetic output is not empirical evidence; borrow, financing, market impact and capacity are omitted.")
st.caption("Methodology: docs/H06_CONSERVATIVE_INVESTMENT_DEEP_DIVE.md")
