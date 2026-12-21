"""Deterministic guards for research-label and inference contracts."""

import numpy as np
import pandas as pd
import pytest

from qr_project.research import (
    forward_returns,
    hac_mean_test,
    information_coefficients,
    quantile_portfolio_returns,
)


def test_forward_returns_are_strictly_forward_aligned():
    dates = pd.date_range("2024-01-31", periods=4, freq="ME")
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0, 108.9]}, index=dates)

    one_month = forward_returns(prices, horizon=1)
    two_month = forward_returns(prices, horizon=2)

    assert one_month.loc[dates[0], "A"] == pytest.approx(0.10)
    assert two_month.loc[dates[0], "A"] == pytest.approx(-0.01)
    assert np.isnan(one_month.loc[dates[-1], "A"])
    assert np.isnan(two_month.loc[dates[-2]:, "A"]).all()


@pytest.mark.parametrize("horizon", [0, -1])
def test_forward_returns_reject_nonpositive_horizon(horizon):
    prices = pd.DataFrame({"A": [100.0, 101.0]})

    with pytest.raises(ValueError, match="horizon must be positive"):
        forward_returns(prices, horizon=horizon)


def test_information_coefficients_reject_misaligned_axes():
    dates = pd.date_range("2024-01-31", periods=2, freq="ME")
    signal = pd.DataFrame([[1.0, 2.0], [2.0, 1.0]], index=dates, columns=["A", "B"])
    returns = signal.rename(columns={"B": "C"})

    with pytest.raises(ValueError, match="identical axes"):
        information_coefficients(signal, returns)


def test_information_coefficients_are_nan_for_degenerate_cross_sections():
    dates = pd.date_range("2024-01-31", periods=1, freq="ME")
    signal = pd.DataFrame([[1.0, 1.0, 1.0]], index=dates, columns=list("ABC"))
    returns = pd.DataFrame([[0.1, 0.2, 0.3]], index=dates, columns=list("ABC"))

    result = information_coefficients(signal, returns)

    assert result.loc[dates[0]].isna().all()


def test_quantile_portfolio_returns_keep_monotone_signal_ordering():
    dates = pd.date_range("2024-01-31", periods=1, freq="ME")
    columns = list("ABCDEFGH")
    signal = pd.DataFrame([range(8)], index=dates, columns=columns)
    returns = pd.DataFrame([[x / 100 for x in range(8)]], index=dates, columns=columns)

    result = quantile_portfolio_returns(signal, returns, n_quantiles=4)

    assert result.loc[dates[0], "Q1"] < result.loc[dates[0], "Q2"]
    assert result.loc[dates[0], "Q2"] < result.loc[dates[0], "Q3"]
    assert result.loc[dates[0], "Q3"] < result.loc[dates[0], "Q4"]
    assert result.loc[dates[0], "Long-Short"] == pytest.approx(0.06)


def test_hac_mean_test_rejects_invalid_lag_configuration():
    series = pd.Series(np.arange(10, dtype=float))

    with pytest.raises(ValueError, match="max_lags"):
        hac_mean_test(series, max_lags=10)



def test_forward_returns_reject_nonpositive_or_infinite_observed_prices():
    with pytest.raises(ValueError, match="finite and strictly positive"):
        forward_returns(pd.DataFrame({"A": [100.0, 0.0, 101.0]}))
    with pytest.raises(ValueError, match="finite and strictly positive"):
        forward_returns(pd.DataFrame({"A": [100.0, np.inf, 101.0]}))


def test_information_coefficients_treat_infinities_as_missing():
    dates = pd.date_range("2024-01-31", periods=1, freq="ME")
    signal = pd.DataFrame(
        [[1.0, 2.0, np.inf, 4.0, 3.0]], index=dates, columns=list("ABCDE")
    )
    returns = pd.DataFrame(
        [[0.1, 0.2, 0.3, np.inf, 0.3]], index=dates, columns=list("ABCDE")
    )

    result = information_coefficients(signal, returns)

    assert result.loc[dates[0], "IC"] == pytest.approx(1.0)
    assert result.loc[dates[0], "Rank IC"] == pytest.approx(1.0)


def test_hac_mean_test_ignores_infinite_values_as_missing():
    values = pd.Series([0.1, 0.2, np.inf, -np.inf, 0.3, 0.4, 0.5, 0.6])

    result = hac_mean_test(values, max_lags=1)

    assert result["observations"] == 6
    assert np.isfinite(result["p_value"])



def test_quantile_portfolios_treat_infinities_as_missing():
    dates = pd.date_range("2024-01-31", periods=1, freq="ME")
    signal = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0, np.inf, 6.0]],
        index=dates,
        columns=list("ABCDEF"),
    )
    returns = pd.DataFrame(
        [[0.01, 0.02, 0.03, 0.04, 0.05, np.inf]],
        index=dates,
        columns=list("ABCDEF"),
    )

    result = quantile_portfolio_returns(signal, returns, n_quantiles=2)

    assert result.loc[dates[0], "Q1"] == pytest.approx(0.015)
    assert result.loc[dates[0], "Q2"] == pytest.approx(0.035)
    assert result.loc[dates[0], "Long-Short"] == pytest.approx(0.02)


def test_hac_mean_test_uses_calendar_span_for_sparse_monthly_bandwidth():
    dates = pd.date_range("2015-01-31", periods=120, freq="ME")
    values = pd.Series(
        np.sin(np.arange(120) / 7.0) + 0.15,
        index=dates,
    )
    sparse = values.drop(index=dates[::3])

    result = hac_mean_test(sparse)

    expected_lags = int(4 * (120 / 100) ** (2 / 9))
    assert result["observations"] == len(sparse)
    assert result["hac_lags"] == expected_lags
    assert np.isfinite(result["hac_std_error"])
    assert np.isfinite(result["p_value"])


def test_hac_mean_test_does_not_compress_missing_calendar_months():
    dates = pd.date_range("2015-01-31", periods=48, freq="ME")
    values = pd.Series(
        np.cos(np.arange(48) / 4.0) + 0.2,
        index=dates,
    )
    sparse = values.drop(index=dates[[4, 5, 17, 18, 19, 34]])

    calendar_aware = hac_mean_test(sparse, max_lags=3)
    compressed = hac_mean_test(pd.Series(sparse.to_numpy()), max_lags=3)

    assert calendar_aware["hac_std_error"] != pytest.approx(
        compressed["hac_std_error"]
    )
    assert calendar_aware["observations"] == compressed["observations"]


@pytest.mark.parametrize(
    "dates",
    [
        pd.DatetimeIndex(["2020-01-31", "2020-02-29", "2020-02-15", "2020-04-30", "2020-05-31"]),
        pd.DatetimeIndex(["2020-01-31", "2020-02-29", "2020-02-29", "2020-04-30", "2020-05-31"]),
    ],
)
def test_hac_mean_test_rejects_unordered_or_duplicate_months(dates):
    values = pd.Series(np.arange(5, dtype=float), index=dates)

    with pytest.raises(ValueError, match="strictly increasing by month"):
        hac_mean_test(values)


def test_hac_mean_test_validates_lags_against_calendar_span():
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")
    sparse = pd.Series(np.arange(6, dtype=float), index=dates[[0, 4, 8, 12, 16, 23]])

    with pytest.raises(ValueError, match="calendar span"):
        hac_mean_test(sparse, max_lags=24)
