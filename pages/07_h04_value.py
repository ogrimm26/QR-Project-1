"""H04 point-in-time value premium dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st
from qr_project.data import generate_daily_returns,to_monthly_prices
from qr_project.fundamentals import generate_synthetic_filings
from qr_project.h04_value import evaluate_h04_value
st.set_page_config(page_title="H04 Value | QR Project 1",page_icon="📚",layout="wide")
st.title("H04 · Value premium")
st.caption("POINT-IN-TIME BOOK-TO-MARKET / ACCOUNTING VINTAGES / QUALITY CONTROLS")
with st.sidebar:
    assets=st.slider("Synthetic securities",30,150,60,10); years=st.slider("History (years)",8,25,15)
    cost=st.slider("One-way trading cost (bps)",0,100,20,5); seed=st.number_input("Random seed",min_value=0,max_value=100000,value=104)
    exclude=st.checkbox("Exclude financial SIC divisions 60–69",value=True)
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
    daily=generate_daily_returns(n_assets=assets,n_days=252*years,seed=int(seed));prices=to_monthly_prices(daily)
    filings=generate_synthetic_filings(prices,seed=int(seed),revision_probability=.2);market=prices
    st.warning("Synthetic calibration only. The generator does not encode a value premium.")
else:
    try:
        prices=read_panel(price_file);market=read_panel(market_file) if market_file is not None else prices
        if filing_file is None:st.error("Empirical prices require a filing-vintage CSV.");st.stop()
        filings=pd.read_csv(filing_file)
    except Exception as exc:st.error(str(exc));st.stop()
try:
    summary,diag,quint,portfolio,signals=evaluate_h04_value(prices,filings,market_prices=market,exclude_financials=exclude,cost_bps=cost,min_assets=max(10,min(30,prices.shape[1]//4)))
except Exception as exc:st.error(f"Evaluation failed: {exc}");st.stop()
if market_file is None and price_file is not None:st.warning("Adjusted prices are being used as a market-cap proxy; supply unadjusted prices for empirical work.")
primary=summary.loc["Raw book-to-market"];spread=summary.loc["Q5 minus Q1 return"]
a,b,c,d=st.columns(4);a.metric("Primary mean rank IC",f"{primary['mean']:.4f}");b.metric("HAC t-stat",f"{primary['hac_t']:.2f}");c.metric("Value Q5−Q1 return",f"{spread['mean']:.2%}");d.metric("Mean turnover",f"{portfolio.turnover.mean():.1%}")
st.subheader("Signal definition")
st.latex(r"BM_{i,t}=BE_{i,\tau(i,t)}/(P_{i,t}\times Shares_{i,\tau(i,t)})")
st.caption("Only filing vintages available by t are used. Forward return is t to t+1. Non-positive book equity is excluded.")
st.subheader("Primary result and neutralisation diagnostics")
st.dataframe(summary.style.format({"mean":"{:.4f}","hac_t":"{:.2f}","p_value":"{:.4f}","Bootstrap 95% low":"{:.4f}","Bootstrap 95% high":"{:.4f}"}),use_container_width=True)
left,right=st.columns(2)
with left:
    fig=px.line(diag[["rank_ic"]].rolling(36,min_periods=18).mean(),title="36-month rolling raw value rank IC");fig.add_hline(y=0,line_dash="dash");st.plotly_chart(fig,use_container_width=True)
with right:
    fig=px.line(quint.rolling(12,min_periods=6).mean(),title="12-month average forward return by B/M quintile");st.plotly_chart(fig,use_container_width=True)
st.subheader("Dollar-neutral value portfolio")
fig=px.line(portfolio[["wealth"]],title="Net long-short wealth after proportional costs");st.plotly_chart(fig,use_container_width=True)
st.dataframe(portfolio.tail(12),use_container_width=True)
st.info("Raw B/M rank IC is primary. Neutralised signals and Q5−Q1 are diagnostics. This is not factor-model alpha; short borrow, financing, market impact and capacity are omitted.")
st.caption("Methodology: docs/H04_VALUE_DEEP_DIVE.md")
