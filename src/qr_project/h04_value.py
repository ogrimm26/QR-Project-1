"""H04 point-in-time book-to-market value premium research engine."""
from __future__ import annotations
import numpy as np
import pandas as pd
from qr_project.fundamentals import build_pit_fundamental_characteristics, build_pit_neutralization_panels
from qr_project.research import information_coefficients
from qr_project.hypotheses import _hac_mean_irregular

def _resid(signal,control):
    out=pd.DataFrame(np.nan,index=signal.index,columns=signal.columns)
    for date in signal.index:
        p=pd.concat([signal.loc[date].rename("y"),control.loc[date]],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<=p.shape[1]+2: continue
        x=np.column_stack([np.ones(len(p)),p.drop(columns="y").to_numpy(float)]); y=p.y.to_numpy(float)
        out.loc[date,p.index]=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    return out

def _industry_resid(signal,industry):
    out=pd.DataFrame(np.nan,index=signal.index,columns=signal.columns)
    for date in signal.index:
        d=pd.get_dummies(industry.loc[date],prefix="industry",dtype=float)
        p=pd.concat([signal.loc[date].rename("y"),d],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<=d.shape[1]+2: continue
        x=np.column_stack([np.ones(len(p)),p.drop(columns="y").to_numpy(float)]); y=p.y.to_numpy(float)
        out.loc[date,p.index]=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    return out

def _stats(s):
    s=s.dropna()
    if len(s)<5:return {"mean":np.nan,"hac_t":np.nan,"p_value":np.nan,"months":len(s)}
    z=_hac_mean_irregular(s)
    return {"mean":z["mean"],"hac_t":z["t_stat"],"p_value":z["p_value"],"months":int(z["observations"])}

def _boot(s,nrep,seed,block=6):
    x=s.dropna().to_numpy(float)
    if len(x)<max(12,2*block):return np.nan,np.nan
    rng=np.random.default_rng(seed); n=len(x); out=np.empty(nrep)
    for k in range(nrep):
        sample=[]
        while len(sample)<n:
            start=int(rng.integers(n)); sample.extend(x[(start+np.arange(block))%n])
        out[k]=np.mean(sample[:n])
    return tuple(np.quantile(out,[.025,.975]).astype(float))

def _quintiles(signal,forward):
    out=pd.DataFrame(np.nan,index=signal.index,columns=["Q1 low B/M","Q2","Q3","Q4","Q5 high B/M"])
    for date in signal.index:
        p=pd.concat([signal.loc[date].rename("s"),forward.loc[date].rename("r")],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<10:continue
        bins=pd.qcut(p.s.rank(method="first"),5,labels=False); g=p.groupby(bins,observed=True).r.mean()
        if len(g)==5:out.loc[date]=g.to_numpy()
    return out

def evaluate_h04_value(prices,filings,*,market_prices=None,exclude_financials=True,cost_bps=20.,min_assets=10,bootstrap_repetitions=1000,seed=29):
    """Test raw point-in-time B/M against returns from formation t to t+1."""
    if not isinstance(prices,pd.DataFrame) or prices.empty or not prices.index.is_monotonic_increasing or prices.index.has_duplicates:raise ValueError("prices must have sorted unique dates")
    if (prices.where(prices.notna())<=0).any().any():raise ValueError("observed prices must be positive")
    if cost_bps<0 or min_assets<5:raise ValueError("invalid costs or minimum universe")
    market_prices=prices if market_prices is None else market_prices
    if not market_prices.index.equals(prices.index) or not market_prices.columns.equals(prices.columns):raise ValueError("market_prices must have exactly the same axes as prices")
    f=build_pit_fundamental_characteristics(prices,filings,market_prices=market_prices)
    cap,industry=build_pit_neutralization_panels(prices,filings,market_prices=market_prices)
    score=f["book_to_market"].copy()
    if exclude_financials:
        fin=industry.apply(lambda c:c.astype("string").str.fullmatch(r"6[0-9]",na=False))
        score=score.mask(fin)
    forward=prices.shift(-1).div(prices).sub(1.)
    signals={"Raw book-to-market":score,
      "Size-neutral":_resid(score,np.log(cap.where(cap>0))),
      "Industry-neutral":_industry_resid(score,industry),
      "Profitability-neutral":_resid(score,f["gross_profitability"]),
      "Investment-neutral":_resid(score,f["asset_growth"]),
      "Leverage-neutral":_resid(score,f["leverage"]),\n      "Momentum-neutral":_resid(score,prices.shift(1).div(prices.shift(13)).sub(1.)),\n      "Reversal-neutral":_resid(score,-prices.pct_change(fill_method=None))}
    rows=[]; ics={}
    for name,sig in signals.items():
        ic=information_coefficients(sig,forward)["Rank IC"];ics[name]=ic
        lo,hi=_boot(ic,bootstrap_repetitions,seed)
        rows.append({"Signal":name,**_stats(ic),"Bootstrap 95% low":lo,"Bootstrap 95% high":hi,"Role":"Primary" if name=="Raw book-to-market" else "Diagnostic"})
    quint=_quintiles(score,forward); spread=quint["Q5 high B/M"]-quint["Q1 low B/M"]
    lo,hi=_boot(spread,bootstrap_repetitions,seed+1)
    rows.append({"Signal":"Q5 minus Q1 return",**_stats(spread),"Bootstrap 95% low":lo,"Bootstrap 95% high":hi,"Role":"Portfolio diagnostic"})
    summary=pd.DataFrame(rows).set_index("Signal")
    weights=pd.DataFrame(0.,index=prices.index,columns=prices.columns)
    for date in prices.index:
        v=score.loc[date].dropna()
        if len(v)<min_assets:weights.loc[date]=np.nan;continue
        n=max(1,int(np.ceil(len(v)/5))); longs=v.nlargest(n).index; shorts=v.nsmallest(n).index
        weights.loc[date,longs]=.5/len(longs);weights.loc[date,shorts]=-.5/len(shorts)
    turnover=weights.fillna(0.).diff().abs().sum(axis=1)/2
    gross=(weights*forward).sum(axis=1,min_count=1);net=gross-turnover*cost_bps/10000.
    portfolio=pd.DataFrame({"gross_return":gross,"net_return":net,"turnover":turnover,"net_exposure":weights.sum(axis=1),"gross_exposure":weights.abs().sum(axis=1),"wealth":(1+net.fillna(0.)).cumprod()})
    diagnostics=pd.DataFrame({"eligible_assets":score.notna().sum(axis=1),"median_book_to_market":score.median(axis=1),"mean_market_cap":cap.where(score.notna()).mean(axis=1),"rank_ic":ics["Raw book-to-market"],"q5_minus_q1":spread})
    diagnostics.attrs["market_price_basis"]="unadjusted prices supplied" if market_prices is not prices else "price panel proxy; supply unadjusted prices for production"
    return summary,diagnostics,quint,portfolio,signals
