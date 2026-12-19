import numpy as np
import pandas as pd
import pytest
from qr_project.h04_value import evaluate_h04_value
from qr_project.fundamentals import build_pit_fundamental_characteristics

def _fixture(months=72,assets=25):
    rng=np.random.default_rng(91); dates=pd.date_range("2010-01-31",periods=months,freq="ME"); cols=[f"A{i}" for i in range(assets)]
    p=pd.DataFrame(100*np.cumprod(1+rng.normal(.004,.04,(months,assets)),axis=0),index=dates,columns=cols); rows=[]
    for j,a in enumerate(cols):
        for q,end in enumerate(pd.date_range("2008-12-31",periods=months//3+3,freq="QE")):
            rows.append({"asset":a,"fiscal_period_end":end,"available_date":end+pd.Timedelta(days=40),"revision":0,"book_equity":100.+j*5+q,"total_assets":200.+j*4+q,"revenue":80.,"gross_profit":30.+j,"operating_income":15.+j,"total_debt":50.+j,"shares_outstanding":10.+j*.1,"sic":2000+(j%5)*1000})
    return p,pd.DataFrame(rows)

def test_h04_future_filing_vintages_do_not_change_prior_signal():
    p,f=_fixture(); a=evaluate_h04_value(p,f,bootstrap_repetitions=100)[4]["Raw book-to-market"]
    altered=f.copy(); altered.loc[altered.available_date>p.index[40],"book_equity"]*=100
    b=evaluate_h04_value(p,altered,bootstrap_repetitions=100)[4]["Raw book-to-market"]
    pd.testing.assert_frame_equal(a.loc[:p.index[40]],b.loc[:p.index[40]])

def test_h04_excludes_nonpositive_book_equity():
    p,f=_fixture(months=24,assets=12); f.loc[f.asset.eq("A0"),"book_equity"]=-10
    bm=build_pit_fundamental_characteristics(p,f)["book_to_market"]
    assert bm["A0"].isna().all()

def test_h04_long_short_weights_are_dollar_neutral_and_costs_reduce_returns():
    p,f=_fixture(); free=evaluate_h04_value(p,f,cost_bps=0,bootstrap_repetitions=100)[3]; paid=evaluate_h04_value(p,f,cost_bps=50,bootstrap_repetitions=100)[3]
    assert np.nanmax(np.abs(free.net_exposure))<1e-10
    assert np.nanmax(free.gross_exposure)<=1+1e-10
    ok=free.gross_return.notna()&paid.net_return.notna()
    assert (paid.loc[ok,"net_return"]<=free.loc[ok,"gross_return"]+1e-12).all()

def test_h04_reports_neutralisation_and_quintile_diagnostics():
    p,f=_fixture(); s,d,q,port,signals=evaluate_h04_value(p,f,bootstrap_repetitions=100)
    assert {"Size-neutral","Industry-neutral","Profitability-neutral","Investment-neutral","Leverage-neutral","Momentum-neutral","Reversal-neutral"}<=set(s.index)
    assert {"Q1 low B/M","Q5 high B/M"}<=set(q.columns)
    assert {"eligible_assets","median_book_to_market","rank_ic","q5_minus_q1"}<=set(d.columns)
    assert {"gross_return","net_return","turnover","wealth"}<=set(port.columns)
    expected=build_pit_fundamental_characteristics(p,f)["book_to_market"]
    # Financial SIC divisions 60–69 are excluded across every asset and date.
    financial_assets=[f"A{i}" for i in range(p.shape[1]) if i % 5 == 4]
    expected.loc[:,financial_assets]=np.nan
    pd.testing.assert_frame_equal(signals["Raw book-to-market"],expected)

def test_h04_rejects_market_price_axis_mismatch():
    p,f=_fixture()
    with pytest.raises(ValueError,match="same axes"):evaluate_h04_value(p,f,market_prices=p.iloc[:-1],bootstrap_repetitions=100)
