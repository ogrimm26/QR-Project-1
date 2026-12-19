"""H03 low-volatility premium: total risk, beta, residual risk and implementation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from qr_project.research import information_coefficients
from qr_project.hypotheses import _hac_mean_irregular

def _valid(x, name):
    if not isinstance(x, pd.DataFrame) or x.empty or not x.index.is_monotonic_increasing or x.index.has_duplicates or not x.columns.is_unique:
        raise ValueError(f"{name} must have sorted unique dates and unique assets")

def _residualize(signal, control):
    out = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for date in signal.index:
        pair = pd.concat([signal.loc[date].rename("y"), control.loc[date]], axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(pair) <= pair.shape[1] + 2: continue
        x = np.column_stack([np.ones(len(pair)), pair.drop(columns="y").to_numpy(float)])
        y = pair.y.to_numpy(float)
        out.loc[date, pair.index] = y - x @ np.linalg.lstsq(x,y,rcond=None)[0]
    return out

def _stats(s):
    s=s.dropna()
    if len(s)<5: return {"mean":np.nan,"hac_t":np.nan,"p_value":np.nan,"months":len(s)}
    z=_hac_mean_irregular(s)
    return {"mean":z["mean"],"hac_t":z["t_stat"],"p_value":z["p_value"],"months":int(z["observations"])}

def _bootstrap(s, repetitions, seed, block=6):
    x=s.dropna().to_numpy(float)
    if len(x)<max(12,2*block): return np.nan,np.nan
    rng=np.random.default_rng(seed); draws=np.empty(repetitions); n=len(x)
    for b in range(repetitions):
        sample=[]
        while len(sample)<n:
            start=int(rng.integers(n)); sample.extend(x[(start+np.arange(block))%n])
        draws[b]=np.mean(sample[:n])
    return tuple(np.quantile(draws,[.025,.975]).astype(float))

def _quintiles(score, forward):
    out=pd.DataFrame(np.nan,index=score.index,columns=["Q1 low risk","Q2","Q3","Q4","Q5 high risk"])
    for date in score.index:
        p=pd.concat([score.loc[date].rename("s"),forward.loc[date].rename("r")],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
        if len(p)<10: continue
        bins=pd.qcut(p.s.rank(method="first"),5,labels=False)
        g=p.groupby(bins,observed=True).r.mean()
        if len(g)==5: out.loc[date]=g.to_numpy()
    return out

def evaluate_h03_low_volatility(prices, *, market_cap=None, industries=None, profitability=None, leverage=None, lookback=12, beta_lookback=36, min_assets=10, cost_bps=20., bootstrap_repetitions=1000, seed=17):
    """Use returns through t-1 to predict the return from formation t to t+1."""
    _valid(prices,"prices")
    if (prices.where(prices.notna())<=0).any().any(): raise ValueError("observed prices must be positive")
    if lookback<6 or beta_lookback<12 or min_assets<5 or cost_bps<0: raise ValueError("invalid configuration")
    dates,assets=prices.index,prices.columns
    panels={"market_cap":market_cap,"industries":industries,"profitability":profitability,"leverage":leverage}
    for name,p in panels.items():
        if p is not None:
            _valid(p,name)
            if not p.index.equals(dates) or not p.columns.equals(assets): raise ValueError(f"{name} must have exactly the same axes as prices")
    ret=prices.pct_change(fill_method=None); forward=prices.shift(-1).div(prices).sub(1)
    known=ret.shift(1)
    total_vol=known.rolling(lookback,min_periods=lookback).std(ddof=1)
    score=-total_vol
    beta=pd.DataFrame(np.nan,index=dates,columns=assets); idio=pd.DataFrame(np.nan,index=dates,columns=assets)
    minobs=max(12,beta_lookback//2)
    for a in assets:
        other_count=known.notna().sum(axis=1)-known[a].notna().astype(int)
        market=(known.sum(axis=1,min_count=1)-known[a].fillna(0.0)).div(other_count.where(other_count>0))
        cov=known[a].rolling(beta_lookback,min_periods=minobs).cov(market)
        var=market.rolling(beta_lookback,min_periods=minobs).var()
        beta[a]=cov.div(var.where(var>0))
        residual=known[a]-beta[a]*market
        idio[a]=residual.rolling(lookback,min_periods=lookback).std(ddof=1)
    signals={"Raw low volatility":score}
    if market_cap is not None: signals["Size-neutral"]=_residualize(score,np.log(market_cap.where(market_cap>0)).to_frame("log_size"))
    if profitability is not None: signals["Profitability-neutral"]=_residualize(score,profitability.add_prefix("profit_"))
    if leverage is not None: signals["Leverage-neutral"]=_residualize(score,leverage.add_prefix("leverage_"))
    if industries is not None:
        out=pd.DataFrame(np.nan,index=dates,columns=assets)
        for date in dates:
            d=pd.get_dummies(industries.loc[date].reindex(assets),prefix="industry",dtype=float)
            pair=pd.concat([score.loc[date].rename("y"),d],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
            if len(pair)>d.shape[1]+2:
                x=np.column_stack([np.ones(len(pair)),pair.drop(columns="y").to_numpy(float)])
                y=pair.y.to_numpy(float)
                out.loc[date,pair.index]=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
        signals["Industry-neutral"]=out
    # Beta is a continuous control and a separate low-beta benchmark.
    signals["Beta-neutral"]=_residualize(score,beta)
    rows=[]; iccols={}
    for name,sig in signals.items():
        ic=information_coefficients(sig,forward)["Rank IC"]; iccols[name]=ic
        lo,hi=_bootstrap(ic,bootstrap_repetitions,seed)
        rows.append({"Signal":name,**_stats(ic),"Bootstrap 95% low":lo,"Bootstrap 95% high":hi,"Role":"Primary" if name=="Raw low volatility" else "Diagnostic"})
    quint=_quintiles(score,forward); spread=quint["Q1 low risk"]-quint["Q5 high risk"]
    lo,hi=_bootstrap(spread,bootstrap_repetitions,seed+1)
    rows.append({"Signal":"Q1 minus Q5 return",**_stats(spread),"Bootstrap 95% low":lo,"Bootstrap 95% high":hi,"Role":"Portfolio diagnostic"})
    beta_quint=_quintiles(-beta,forward); beta_spread=beta_quint["Q1 low risk"]-beta_quint["Q5 high risk"]
    rows.append({"Signal":"Low-beta Q1 minus Q5",**_stats(beta_spread),"Bootstrap 95% low":np.nan,"Bootstrap 95% high":np.nan,"Role":"Benchmark diagnostic"})
    summary=pd.DataFrame(rows).set_index("Signal")
    weights=pd.DataFrame(0.,index=dates,columns=assets)
    for date in dates:
        v=score.loc[date].dropna()
        if len(v)<min_assets: weights.loc[date]=np.nan; continue
        selected=v.nlargest(max(1,int(np.ceil(len(v)/5)))).index
        weights.loc[date,selected]=1/len(selected)
    turnover=weights.fillna(0).diff().abs().sum(axis=1)/2
    gross=(weights.shift(1)*ret).sum(axis=1,min_count=1)
    net=gross-turnover.shift(1).fillna(0.0)*cost_bps/10000
    portfolio=pd.DataFrame({"gross_return":gross,"net_return":net,"turnover":turnover,"wealth":(1+net.fillna(0)).cumprod()})
    diagnostics=pd.DataFrame({"mean_total_volatility":total_vol.mean(axis=1),"mean_beta":beta.mean(axis=1),"mean_idiosyncratic_volatility":idio.mean(axis=1),"rank_ic":iccols["Raw low volatility"],"q1_minus_q5":spread,"low_beta_q1_minus_q5":beta_spread})
    return summary,diagnostics,quint,portfolio
