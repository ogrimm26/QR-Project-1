import numpy as np
import pandas as pd
import pytest
from qr_project.h03_low_volatility import evaluate_h03_low_volatility

def prices(seed=3, months=100, assets=30):
    rng=np.random.default_rng(seed); dates=pd.date_range("2010-01-31",periods=months,freq="ME")
    r=rng.normal(.006,.04,(months,assets))
    return pd.DataFrame(100*np.cumprod(1+r,axis=0),index=dates,columns=[f"S{i}" for i in range(assets)])

def test_h03_risk_window_excludes_formation_month_return():
    p=prices(); q=p.copy(); q.iloc[60]*=1.8
    a=evaluate_h03_low_volatility(p,bootstrap_repetitions=100)[1]
    b=evaluate_h03_low_volatility(q,bootstrap_repetitions=100)[1]
    pd.testing.assert_series_equal(a["mean_total_volatility"].iloc[60:61],b["mean_total_volatility"].iloc[60:61])

def test_h03_reports_distinct_total_beta_and_residual_risk():
    s,d,q,p=evaluate_h03_low_volatility(prices(),bootstrap_repetitions=100)
    assert {"mean_total_volatility","mean_beta","mean_idiosyncratic_volatility"}<=set(d)
    assert {"Q1 low risk","Q5 high risk"}<=set(q)
    assert {"Raw low volatility","Q1 minus Q5 return","Low-beta Q1 minus Q5"}<=set(s.index)
    assert {"gross_return","net_return","turnover","wealth"}==set(p)

def test_h03_rejects_misaligned_control():
    p=prices(); bad=pd.DataFrame(1.,index=p.index[:-1],columns=p.columns)
    with pytest.raises(ValueError,match="same axes"): evaluate_h03_low_volatility(p,market_cap=bad)

def test_h03_costs_never_increase_net_return():
    p=prices()
    free=evaluate_h03_low_volatility(p,cost_bps=0,bootstrap_repetitions=100)[3]
    costly=evaluate_h03_low_volatility(p,cost_bps=50,bootstrap_repetitions=100)[3]
    ok=free.gross_return.notna() & costly.net_return.notna()
    assert (costly.loc[ok,"net_return"]<=free.loc[ok,"gross_return"]+1e-12).all()

def test_h03_future_prices_do_not_change_past_risk_estimates():
    p=prices(); q=p.copy(); q.loc[q.index[70]:]*=1.2
    a=evaluate_h03_low_volatility(p,bootstrap_repetitions=100)[1]
    b=evaluate_h03_low_volatility(q,bootstrap_repetitions=100)[1]
    pd.testing.assert_frame_equal(a.loc[:p.index[70],["mean_total_volatility"]],b.loc[:p.index[70],["mean_total_volatility"]])

def test_h03_point_in_time_controls_are_accepted():
    p=prices(); rng=np.random.default_rng(44)
    cap=pd.DataFrame(rng.lognormal(10,1,p.shape),index=p.index,columns=p.columns)
    labels=np.where(np.arange(p.shape[1])%3==0,"Tech",np.where(np.arange(p.shape[1])%3==1,"Finance","Health"))\n    industry=pd.DataFrame(np.tile(labels,(len(p),1)),index=p.index,columns=p.columns)
    profit=pd.DataFrame(rng.normal(size=p.shape),index=p.index,columns=p.columns)
    lev=pd.DataFrame(rng.normal(size=p.shape),index=p.index,columns=p.columns)
    summary,_,_,_=evaluate_h03_low_volatility(p,market_cap=cap,industries=industry,profitability=profit,leverage=lev,bootstrap_repetitions=100)
    assert {"Size-neutral","Industry-neutral","Profitability-neutral","Leverage-neutral","Beta-neutral"}<=set(summary.index)
