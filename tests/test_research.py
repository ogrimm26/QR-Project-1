import numpy as np
import pandas as pd
import pytest

from qr_project.backtest import backtest, top_quantile_weights
from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.factors import momentum_signal
from qr_project.metrics import performance_summary


def test_synthetic_data_is_reproducible():
    a = generate_daily_returns(n_assets=4, n_days=100, seed=11)
    b = generate_daily_returns(n_assets=4, n_days=100, seed=11)
    pd.testing.assert_frame_equal(a, b)


def test_monthly_prices_are_month_end_and_positive():
    prices = to_monthly_prices(generate_daily_returns(n_assets=3, n_days=100))
    assert prices.index.is_month_end.all()
    assert (prices > 0).all().all()


def test_momentum_skips_latest_month():
    prices = pd.DataFrame({"A": np.arange(1.0, 16.0)})
    signal = momentum_signal(prices, lookback=3, skip=1)
    # At formation t=5, skip month 5 and use the 3-month return P_4/P_1 - 1.
    assert signal.iloc[4, 0] == pytest.approx(3.0)


def test_top_quantile_is_equal_weighted():
    signal = pd.DataFrame([[1.0, 3.0, 2.0, 4.0]], columns=list("ABCD"))
    weights = top_quantile_weights(signal, quantile=0.5)
    assert weights.iloc[0].sum() == pytest.approx(1.0)
    assert weights.loc[0, "D"] == pytest.approx(0.5)
    assert weights.loc[0, "B"] == pytest.approx(0.5)


def test_backtest_uses_previous_period_weights():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    returns = pd.DataFrame({"A": [0.10, 0.20, 0.30], "B": [0.0, 0.0, 0.0]}, index=dates)
    weights = pd.DataFrame({"A": [1.0, 0.0, 1.0], "B": [0.0, 1.0, 0.0]}, index=dates)
    result = backtest(returns, weights, cost_bps=0.0)
    assert result["gross_return"].tolist() == pytest.approx([0.0, 0.20, 0.0])


def test_transaction_costs_reflect_drift_aware_turnover_and_timing():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    weights = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
        index=dates, columns=["A", "B"],
    )
    result = backtest(returns, weights, cost_bps=20.0)
    # Cash-to-A initial deployment is one unit of one-way traded notional.
    assert result.loc[dates[0], "turnover"] == pytest.approx(0.0)
    assert result.loc[dates[1], "turnover"] == pytest.approx(1.0)
    assert result.loc[dates[1], "cost"] == pytest.approx(0.002)
    # A-to-B rotation is charged with B's subsequent holding-period return.
    expected_rotation_turnover = 1.0 / 0.998
    assert result.loc[dates[2], "turnover"] == pytest.approx(
        expected_rotation_turnover
    )
    assert result.loc[dates[2], "cost"] == pytest.approx(
        expected_rotation_turnover * 0.0002
    )


def test_performance_summary_known_return():
    returns = pd.Series([0.01] * 12)
    stats = performance_summary(returns)
    expected = 1.01**12 - 1.0
    assert stats["Total Return"] == pytest.approx(expected)
    assert stats["CAGR"] == pytest.approx(expected)
    assert stats["Maximum Drawdown"] == pytest.approx(0.0)


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        top_quantile_weights(pd.DataFrame([[1.0]]), quantile=0.0)
    with pytest.raises(ValueError):
        momentum_signal(pd.DataFrame({"A": [1.0, 2.0]}), lookback=0)
