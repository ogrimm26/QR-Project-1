import pandas as pd
import pytest

from qr_project.backtest import backtest, equal_weight_benchmark, top_quantile_weights


def test_backtest_rejects_missing_return_for_held_asset():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    weights = pd.DataFrame({"A": [1.0, 0.0]}, index=dates)
    returns = pd.DataFrame({"A": [0.0, float("nan")]}, index=dates)

    with pytest.raises(ValueError, match="missing return for held asset A"):
        backtest(returns, weights)


def test_backtest_accepts_explicit_zero_cash_return_after_liquidation():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    weights = pd.DataFrame({"A": [1.0, 0.0, 0.0]}, index=dates)
    returns = pd.DataFrame({"A": [0.0, -0.5, 0.0]}, index=dates)

    result = backtest(returns, weights, cost_bps=0.0)

    assert result.loc[dates[1], "gross_return"] == pytest.approx(-0.5)
    assert result.loc[dates[2], "gross_return"] == pytest.approx(0.0)


def test_top_quantile_weights_respects_eligibility_and_normalises():
    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    signal = pd.DataFrame([[100.0, 2.0, 1.0]], index=dates, columns=["X", "A", "B"])
    eligible = pd.DataFrame([[False, True, True]], index=dates, columns=signal.columns)

    result = top_quantile_weights(signal, quantile=1.0, eligible=eligible)

    assert result.loc[dates[0], "X"] == 0.0
    assert result.loc[dates[0], "A"] == pytest.approx(0.5)
    assert result.loc[dates[0], "B"] == pytest.approx(0.5)


def test_equal_weight_benchmark_respects_eligibility():
    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    returns = pd.DataFrame([[0.1, 0.2]], index=dates, columns=["A", "B"])
    eligible = pd.DataFrame([[True, False]], index=dates, columns=returns.columns)

    result = equal_weight_benchmark(returns, eligible=eligible)

    assert result.loc[dates[0], "A"] == pytest.approx(1.0)
    assert result.loc[dates[0], "B"] == 0.0
