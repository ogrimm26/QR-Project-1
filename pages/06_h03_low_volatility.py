"""H03 low-volatility premium research dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st
from qr_project.data import generate_daily_returns,to_monthly_prices
from qr_project.h03_low_volatility import evaluate_h03_low_volatility
st.set_page_config(page_title="H03 Low Volatility | QR Project 1",page_icon="📉",layout="wide")
st.title("H03 · Low-volatility premium")
st.caption("TOTAL RISK / MARKET BETA / RESIDUAL RISK / DEFENSIVE PORTFOLIO")
with st.sidebar:
    assets=st.slider("Synthetic securities",30,150,60,10)
    years=st.slider("History (years)",8,25,15)
    cost=st.slider("One-way trading cost (bps)",0,100,20,5)
    seed=st.number_input("Random seed",min_value=0,max_value=100000,value=103)
st.markdown("Upload monthly adjusted prices. Optional controls must be point-in-time panels with identical dates and security identifiers.")
uploads={"market_cap":st.file_uploader("Market capitalisation CSV"),"industries":st.file_uploader("Industry labels CSV"),"profitability":st.file_uploader("Profitability CSV"),"leverage":st.file_uploader("Leverage CSV")}
price_file=st.file_uploader("Monthly adjusted prices CSV")
def read_panel(upload,numeric=True):
    f=pd.read_csv(upload)
    if f.shape[1]<2: raise ValueError("CSV needs date and security columns")
    f.iloc[:,0]=pd.to_datetime(f.iloc[:,0],errors="raise"); f=f.set_index(f.columns[0]).sort_index()
    if f.index.has_duplicates: raise ValueError("Duplicate dates")
    return f.apply(pd.to_numeric,errors="coerce") if numeric else f
if price_file is None:
    daily=generate_daily_returns(n_assets=assets,n_days=252*years,seed=int(seed)); prices=to_monthly_prices(daily)
    controls={}; st.warning("Synthetic calibration only: the generator does not encode a low-volatility premium.")
else:
    try:
        prices=read_panel(price_file); controls={}
        for name,upload in uploads.items():
            if upload is not None: controls[name]=read_panel(upload,numeric=name!="industries")
    except Exception as exc: st.error(str(exc)); st.stop()
try:
    summary,diag,quint,portfolio=evaluate_h03_low_volatility(prices,cost_bps=cost,min_assets=max(10,min(30,prices.shape[1]//4)),**controls)
except Exception as exc: st.error(f"Evaluation failed: {exc}"); st.stop()
primary=summary.loc["Raw low volatility"]; spread=summary.loc["Q1 minus Q5 return"]
a,b,c,d=st.columns(4); a.metric("Primary mean rank IC",f"{primary['mean']:.4f}"); b.metric("HAC t-stat",f"{primary['hac_t']:.2f}"); c.metric("Q1−Q5 return",f"{spread['mean']:.2%}"); d.metric("Mean turnover",f"{portfolio.turnover.mean():.1%}")
st.subheader("Signal definition")
st.latex(r"LOWVOL_{i,t}=-\operatorname{SD}(r_{i,t-12},\ldots,r_{i,t-1})")
st.caption("Risk estimate ends at t−1; target return is from formation date t to t+1.")
st.subheader("Primary result and neutralisation diagnostics")
st.dataframe(summary.style.format({"mean":"{:.4f}","hac_t":"{:.2f}","p_value":"{:.4f}","Bootstrap 95% low":"{:.4f}","Bootstrap 95% high":"{:.4f}"}),use_container_width=True)
left,right=st.columns(2)
with left:
    fig=px.line(diag[["rank_ic"]].rolling(36,min_periods=18).mean(),title="36-month rolling primary rank IC"); fig.add_hline(y=0,line_dash="dash"); st.plotly_chart(fig,use_container_width=True)
with right:
    fig=px.line(diag[["mean_total_volatility","mean_beta","mean_idiosyncratic_volatility"]].rolling(12,min_periods=6).mean(),title="Average risk decomposition"); st.plotly_chart(fig,use_container_width=True)
st.subheader("Next-month returns by volatility quintile")
fig=px.line(quint.rolling(12,min_periods=6).mean(),title="12-month mean return by quintile"); st.plotly_chart(fig,use_container_width=True)
st.subheader("Long-only low-volatility sleeve")
fig=px.line(portfolio[["wealth"]],title="Net wealth after proportional costs"); st.plotly_chart(fig,use_container_width=True)
st.dataframe(portfolio.tail(12),use_container_width=True)
st.info("Total volatility is the primary signal. Beta, residual risk, neutralised scores and portfolio spreads are diagnostics. The beta proxy is leave-one-out equal-weighted, not a traded multi-factor model.")
st.caption("Methodology: docs/H03_LOW_VOLATILITY_DEEP_DIVE.md")
