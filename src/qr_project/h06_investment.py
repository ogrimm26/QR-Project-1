"""H06 point-in-time conservative investment research engine."""
from __future__ import annotations
import numpy as np
import pandas as pd
from qr_project.fundamentals import build_pit_fundamental_characteristics, build_pit_neutralization_panels
from qr_project.hypotheses import _hac_mean_irregular
from qr_project.research import information_coefficients

def _resid(signal,controls):
    out=pd.DataFrame(np.nan,index=signal.index,columns=signal.columns)
    for date in signal.index:
        p=pd.concat([signal.loc[date].rename("y")]+[x.loc[date].rename(f"x{i}") for i,x in enumerate(controls)],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<=p.shape[1]+2:continue
        x=np.column_stack([np.ones(len(p)),p.iloc[:,1:].to_numpy(float)])
        out.loc[date,p.index]=p.y.to_numpy(float)-x@np.linalg.lstsq(x,p.y.to_numpy(float),rcond=None)[0]
    return out

def _industry_resid(signal,industry):
    out=pd.DataFrame(np.nan,index=signal.index,columns=signal.columns)
    for date in signal.index:
        d=pd.get_dummies(industry.loc[date],dtype=float)
        p=pd.concat([signal.loc[date].rename("y"),d],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<=d.shape[1]+2:continue
        x=np.column_stack([np.ones(len(p)),p.iloc[:,1:].to_numpy(float)])
        out.loc[date,p.index]=p.y.to_numpy(float)-x@np.linalg.lstsq(x,p.y.to_numpy(float),rcond=None)[0]
    return out

def _stats(s):
    s=s.dropna()
    if len(s)<5:return {"mean":np.nan,"hac_t":np.nan,"p_value":np.nan,"months":len(s)}
    z=_hac_mean_irregular(s)
    return {"mean":float(z["mean"]),"hac_t":float(z["t_stat"]),"p_value":float(z["p_value"]),"months":int(z["observations"])}

def _boot(s,nrep,seed,block=6):
    x=s.dropna().to_numpy(float)
    if len(x)<max(12,2*block):return np.nan,np.nan
    rng=np.random.default_rng(seed);out=np.empty(nrep)
    for k in range(nrep):
        sample=[]
        while len(sample)<len(x):
            start=int(rng.integers(len(x)));sample.extend(x[(start+np.arange(block))%len(x)])
        out[k]=np.mean(sample[:len(x)])
    return tuple(np.quantile(out,[.025,.975]).astype(float))

def _quintiles(signal,forward):
    names=["Q1 aggressive","Q2","Q3","Q4","Q5 conservative"]
    out=pd.DataFrame(np.nan,index=signal.index,columns=names)
    for date in signal.index:
        p=pd.concat([signal.loc[date].rename("s"),forward.loc[date].rename("r")],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<10:continue
        bins=pd.qcut(p.s.rank(method="first"),5,labels=False);g=p.groupby(bins,observed=True).r.mean()
        if len(g)==5:out.loc[date]=g.to_numpy()
    return out

def evaluate_h06_conservative_investment(prices,filings,*,market_prices=None,cost_bps=20.,min_assets=10,bootstrap_repetitions=1000,seed=61):
    """Test negative one-year PIT asset growth against t-to-t+1 returns."""
    if not isinstance(prices,pd.DataFrame) or prices.empty or not prices.index.is_monotonic_increasing or prices.index.has_duplicates:raise ValueError("prices must have sorted unique dates")
    if (prices.where(prices.notna())<=0).any().any():raise ValueError("observed prices must be positive")
    if cost_bps<0 or min_assets<5 or bootstrap_repetitions<100:raise ValueError("invalid costs, minimum universe, or bootstrap repetitions")
    market_prices=prices if market_prices is None else market_prices
    if not market_prices.index.equals(prices.index) or not market_prices.columns.equals(prices.columns):raise ValueError("market_prices must have exactly the same axes as prices")
    f=build_pit_fundamental_characteristics(prices,filings,market_prices=market_prices)
    cap,industry=build_pit_neutralization_panels(prices,filings,market_prices=market_prices)
    raw=f["asset_growth"].copy() # Negative YoY growth: higher values are more conservative.
    forward=prices.shift(-1).div(prices).sub(1.)
    profitability=f["gross_profitability"];value=f["book_to_market"]
    momentum=prices.shift(1).div(prices.shift(13)).sub(1.)
    signals={
      "Negative asset growth (primary)":raw,
      "Size-neutral":_resid(raw,[np.log(cap.where(cap>0))]),
      "Profitability-neutral":_resid(raw,[profitability]),
      "Value-neutral":_resid(raw,[value]),
      "Momentum-neutral":_resid(raw,[momentum]),
      "Profitability + value-neutral":_resid(raw,[profitability,value]),
      "Industry-neutral":_industry_resid(raw,industry)}
    rows=[];ics={}
    for i,(name,sig) in enumerate(signals.items()):
        ic=information_coefficients(sig,forward)["Rank IC"];ics[name]=ic;lo,hi=_boot(ic,bootstrap_repetitions,seed+i)
        rows.append({"Signal":name,**_stats(ic),"Block bootstrap 95% low":lo,"Block bootstrap 95% high":hi,"Role":"Primary" if i==0 else "Diagnostic"})
    quint=_quintiles(raw,forward);spread=quint["Q5 conservative"]-quint["Q1 aggressive"];lo,hi=_boot(spread,bootstrap_repetitions,seed+20)
    rows.append({"Signal":"Conservative minus aggressive return",**_stats(spread),"Block bootstrap 95% low":lo,"Block bootstrap 95% high":hi,"Role":"Portfolio diagnostic"})
    # Compare conservative/aggressive spreads in high and low profitability groups.
    interaction_rows=[]
    for date in prices.index:
        p=pd.concat([raw.loc[date].rename("investment"),profitability.loc[date].rename("profit"),forward.loc[date].rename("ret")],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<20:continue
        pr=p.profit.rank(pct=True)
        for label,mask in (("High profitability",pr>=.5),("Low profitability",pr<.5)):
            q=p.loc[mask]
            if len(q)<10:continue
            bins=pd.qcut(q.investment.rank(method="first"),2,labels=False);means=q.groupby(bins,observed=True).ret.mean()
            if len(means)==2:interaction_rows.append({"date":date,"profitability_group":label,"conservative_minus_aggressive":float(means.iloc[-1]-means.iloc[0])})
    interactions=pd.DataFrame(interaction_rows)
    if not interactions.empty:interactions=interactions.pivot(index="date",columns="profitability_group",values="conservative_minus_aggressive").reindex(prices.index)
    weights=pd.DataFrame(0.,index=prices.index,columns=prices.columns)
    for date in prices.index:
        cross=raw.loc[date].dropna()
        if len(cross)<min_assets:weights.loc[date]=np.nan;continue
        n=max(1,int(np.ceil(len(cross)/5)));longs=cross.nlargest(n).index;shorts=cross.nsmallest(n).index
        weights.loc[date,longs]=.5/len(longs);weights.loc[date,shorts]=-.5/len(shorts)
    turnover=weights.fillna(0.).diff().abs().sum(axis=1)/2;gross=(weights*forward).sum(axis=1,min_count=1);net=gross-turnover*cost_bps/10000.
    portfolio=pd.DataFrame({"gross_return":gross,"net_return":net,"turnover":turnover,"net_exposure":weights.sum(axis=1),"gross_exposure":weights.abs().sum(axis=1),"wealth":(1+net.fillna(0.)).cumprod()})
    diagnostics=pd.DataFrame({"eligible_assets":raw.notna().sum(axis=1),"median_asset_growth":-raw.median(axis=1),"rank_ic":ics["Negative asset growth (primary)"],"conservative_minus_aggressive":spread})
    diagnostics.attrs["market_price_basis"]="unadjusted prices supplied" if market_prices is not prices else "price panel proxy; supply unadjusted prices for production"
    return pd.DataFrame(rows).set_index("Signal"),diagnostics,quint,portfolio,signals,interactions
