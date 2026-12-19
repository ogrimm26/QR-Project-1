import numpy as np
import pandas as pd
import pytest
from qr_project.fundamentals import build_pit_fundamental_characteristics
from qr_project.h06_investment import evaluate_h06_conservative_investment

def _fixture(months=84,assets=30):
    rng=np.random.default_rng(206);dates=pd.date_range("2010-01-31",periods=months,freq="ME");names=[f"A{i}" for i in range(assets)]
    prices=pd.DataFrame(100*np.cumprod(1+rng.normal(.003,.04,(months,assets)),axis=0),index=dates,columns=names);rows=[]
    periods=pd.date_range("2007-12-31",periods=months//3+8,freq="QE")
    for j,asset in enumerate(names):
        base=1000+20*j
        for q,period in enumerate(periods):
            total=base*(1+(.004+j*.0005))**q
            rows.append({"asset":asset,"fiscal_period_end":period,"available_date":period+pd.Timedelta(days=45+j%20),"revision":0,"book_equity":total*.45,"total_assets":total,"revenue":total*.35,"gross_profit":total*.10,"operating_income":total*.05,"total_debt":total*.2,"shares_outstanding":10+j*.2,"sic":2000+(j%5)*1000})
    return prices,pd.DataFrame(rows)

def test_h06_asset_growth_is_negative_year_over_year_change():
    dates=pd.date_range("2021-05-31",periods=1,freq="ME");p=pd.DataFrame({"A":[10.]},index=dates)
    periods=pd.date_range("2020-03-31",periods=5,freq="QE");rows=[]
    for i,period in enumerate(periods):
        rows.append({"asset":"A","fiscal_period_end":period,"available_date":period+pd.Timedelta(days=20),"revision":0,"book_equity":50.,"total_assets":100.+10*i,"revenue":50.,"gross_profit":20.,"operating_income":10.,"total_debt":30.,"shares_outstanding":10.})
    x=build_pit_fundamental_characteristics(p,pd.DataFrame(rows))
    assert x["asset_growth"].iloc[0,0]==pytest.approx(-(140./100.-1.))

def test_h06_future_filings_cannot_change_historical_signal():
    p,f=_fixture();a=evaluate_h06_conservative_investment(p,f,bootstrap_repetitions=100)[4]["Negative asset growth (primary)"]
    changed=f.copy();changed.loc[changed.available_date>p.index[45],"total_assets"]*=5
    b=evaluate_h06_conservative_investment(p,changed,bootstrap_repetitions=100)[4]["Negative asset growth (primary)"]
    pd.testing.assert_frame_equal(a.loc[:p.index[45]],b.loc[:p.index[45]])

def test_h06_reports_controls_and_profitability_interaction():
    p,f=_fixture();s,d,q,port,signals,inter=evaluate_h06_conservative_investment(p,f,bootstrap_repetitions=100)
    assert {"Negative asset growth (primary)","Size-neutral","Profitability-neutral","Value-neutral","Momentum-neutral","Profitability + value-neutral","Industry-neutral"}<=set(s.index)
    assert {"Q1 aggressive","Q5 conservative"}<=set(q.columns)
    assert {"gross_return","net_return","turnover","wealth"}<=set(port.columns)
    expected_spread = q["Q5 conservative"] - q["Q1 aggressive"]
    assert s.loc["Conservative minus aggressive return", "mean"] == pytest.approx(expected_spread.mean(), nan_ok=True)
    assert "eligible_assets" in d
    assert {"High profitability","Low profitability"}<=set(inter.columns)

def test_h06_rejects_invalid_costs_and_axes():
    p,f=_fixture()
    with pytest.raises(ValueError,match="invalid costs"):evaluate_h06_conservative_investment(p,f,cost_bps=-1,bootstrap_repetitions=100)
    with pytest.raises(ValueError,match="same axes"):evaluate_h06_conservative_investment(p,f,market_prices=p.iloc[:-1],bootstrap_repetitions=100)
