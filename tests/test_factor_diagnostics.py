import numpy as np
import pandas as pd
import pytest

from qr_project.research import (
    drawdown_series,
    forward_returns,
    hac_mean_test,
    information_coefficients,
    quantile_portfolio_returns,
)


def test_forward_returns_are_aligned_to_next_period():
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]})
    result = forward_returns(prices)
    assert result.iloc[0, 0] == pytest.approx(0.10)
    assert result.iloc[1, 0] == pytest.approx(0.10)
    assert np.isnan(result.iloc[2, 0])


def test_information_coefficient_detects_perfect_order():
    index = pd.date_range("2020-01-31", periods=6, freq="ME")
    signal = pd.DataFrame(
        np.tile([1.0, 2.0, 3.0, 4.0], (6, 1)),
        index=index, columns=list("ABCD"),
    )
    realised = signal * 0.01
    result = information_coefficients(signal, realised)
    assert (result["IC"] > 0.999).all()
    assert (result["Rank IC"] > 0.999).all()


def test_quantile_portfolios_sort_monotonic_returns():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    signal = pd.DataFrame(
        np.tile(np.arange(1.0, 11.0), (3, 1)),
        index=index, columns=[f"A{i}" for i in range(10)],
    )
    realised = signal * 0.01
    result = quantile_portfolio_returns(signal, realised, n_quantiles=5)
    assert result.loc[index[0], "Q5"] > result.loc[index[0], "Q1"]
    assert result.loc[index[0], "Long-Short"] > 0


def test_hac_mean_test_returns_valid_inference():
    values = pd.Series(np.sin(np.arange(60)) * 0.01 + 0.002)
    result = hac_mean_test(values)
    assert np.isfinite(result["t_stat"])
    assert 0 <= result["p_value"] <= 1
    assert result["observations"] == 60


def test_drawdown_is_nonpositive():
    returns = pd.Series([0.10, -0.20, 0.05, 0.10])
    drawdown = drawdown_series(returns)
    assert (drawdown <= 0).all()
    assert drawdown.min() < 0
