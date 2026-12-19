import numpy as np
import pandas as pd
import pytest
from qr_project.fundamentals import build_pit_fundamental_characteristics
from qr_project.h05_profitability import evaluate_h05_profitability

def _fixture(months=72,assets=25):
    rng=np.random.default_rng(171);dates=pd.date_range("2010-01-31",periods=months,freq="ME");names=[f"A{i}" for i in range(assets)]
    prices=pd.DataFrame(100*np.cumprod(1+rng.normal(.004,.04,(months,assets)),axis=0),index=dates,columns=names);rows=[]
    for j,asset in enumerate(names):
        for q,period in enumerate(pd.date_range("2008-12-31",periods=months//3+4,freq="QE")):
            av=200+3*j+2*q
            rows.append({"asset":asset,"fiscal_period_end":period,"available_date":period+pd.Timedelta(days=40),"revision":0,"book_equity":av*(.3+j/100),"total_assets":av,"revenue":av*.4,"gross_profit":av*(.08+j*.002+rng.normal(0,.002)),"operating_income":av*(.04+j*.001),"total_debt":av*.25,"shares_outstanding":10+j*.1,"sic":2000+(j%5)*1000})
    return prices,pd.DataFrame(rows)

def test_h05_uses_point_in_time_filing_vintages():
    p,f=_fixture();a=evaluate_h05_profitability(p,f,bootstrap_repetitions=100)[4]["Gross profit / assets (primary)"]
    changed=f.copy();changed.loc[changed.available_date>p.index[40],"gross_profit"]*=20
    b=evaluate_h05_profitability(p,changed,bootstrap_repetitions=100)[4]["Gross profit / assets (primary)"]
    pd.testing.assert_frame_equal(a.loc[:p.index[40]],b.loc[:p.index[40]])

def test_h05_accounting_ratios_use_correct_denominators():
    dates=pd.date_range("2020-01-31",periods=2,freq="ME");p=pd.DataFrame({"A":[10.,10.]},index=dates)
    f=pd.DataFrame([{"asset":"A","fiscal_period_end":pd.Timestamp("2019-12-31"),"available_date":pd.Timestamp("2020-01-15"),"revision":0,"book_equity":50.,"total_assets":100.,"revenue":80.,"gross_profit":25.,"operating_income":10.,"total_debt":20.,"shares_outstanding":10.}])
    x=build_pit_fundamental_characteristics(p,f)
    assert x["gross_profitability"].loc[dates[0],"A"]==pytest.approx(.25)
    assert x["return_on_assets"].loc[dates[0],"A"]==pytest.approx(.10)
    assert x["operating_profitability"].loc[dates[0],"A"]==pytest.approx(.20)

def test_h05_reports_controls_and_value_interaction():
    p,f=_fixture();s,d,q,port,signals,interaction=evaluate_h05_profitability(p,f,bootstrap_repetitions=100)
    assert {"Gross profit / assets (primary)","Operating income / book equity","Operating income / assets (ROA)","Profitability persistence (4Q change)","Size-neutral","Value-neutral","Momentum-neutral","Value + momentum-neutral","Industry-neutral"}<=set(s.index)
    assert {"Q1 low profitability","Q5 high profitability"}<=set(q.columns)
    assert {"gross_return","net_return","turnover","wealth"}<=set(port.columns)
    assert "eligible_assets" in d and {"Cheap firms","Expensive firms"}<=set(interaction.columns)
    assert signals["Gross profit / assets (primary)"].notna().any().any()

def test_h05_rejects_market_price_axis_mismatch():
    p,f=_fixture()
    with pytest.raises(ValueError,match="same axes"):evaluate_h05_profitability(p,f,market_prices=p.iloc[:-1],bootstrap_repetitions=100)
