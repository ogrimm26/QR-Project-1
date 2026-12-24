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



def test_long_short_weights_are_dollar_neutral_and_gross_two():
    from qr_project.backtest import long_short_weights

    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    signal = pd.DataFrame(
        [[-2.0, -1.0, 0.0, 1.0, 2.0]],
        index=dates,
        columns=list("ABCDE"),
    )

    weights = long_short_weights(signal, quantile=0.20)

    assert weights.loc[dates[0], "A"] == pytest.approx(-1.0)
    assert weights.loc[dates[0], "E"] == pytest.approx(1.0)
    assert weights.loc[dates[0]].sum() == pytest.approx(0.0)
    assert weights.loc[dates[0]].abs().sum() == pytest.approx(2.0)


def test_long_short_weights_respects_eligibility_and_skips_too_small_cross_sections():
    from qr_project.backtest import long_short_weights

    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    signal = pd.DataFrame(
        [[100.0, 3.0, 2.0, 1.0, -100.0], [1.0, float("nan"), float("nan"), float("nan"), float("nan")]],
        index=dates,
        columns=list("ABCDE"),
    )
    eligible = pd.DataFrame(
        [[False, True, True, True, False], [True, True, True, True, True]],
        index=dates,
        columns=signal.columns,
    )

    weights = long_short_weights(signal, quantile=0.25, eligible=eligible)

    assert weights.loc[dates[0], "A"] == 0.0
    assert weights.loc[dates[0], "E"] == 0.0
    assert weights.loc[dates[0]].sum() == pytest.approx(0.0)
    assert weights.loc[dates[1]].abs().sum() == 0.0


def test_long_short_backtest_uses_prior_weights_and_charges_initial_deployment():
    from qr_project.backtest import backtest_long_short

    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    weights = pd.DataFrame(
        [[1.0, -1.0], [1.0, -1.0]],
        index=dates,
        columns=["LONG", "SHORT"],
    )
    returns = pd.DataFrame(
        [[0.0, 0.0], [0.10, -0.05]],
        index=dates,
        columns=weights.columns,
    )

    result = backtest_long_short(returns, weights, cost_bps=10.0)

    assert result.loc[dates[0], "gross_return"] == pytest.approx(0.0)
    assert result.loc[dates[1], "gross_return"] == pytest.approx(0.15)
    assert result.loc[dates[0], "turnover"] == pytest.approx(0.0)
    # Initial deployment from cash is charged alongside the first holding return.
    assert result.loc[dates[1], "turnover"] == pytest.approx(1.0)
    assert result.loc[dates[1], "cost"] == pytest.approx(0.001)
    assert result.loc[dates[1], "net_return"] == pytest.approx(0.149)
    assert result.loc[dates[1], "net_exposure"] == pytest.approx(0.0)
    assert result.loc[dates[1], "gross_exposure"] == pytest.approx(2.0)


def test_long_short_backtest_rejects_missing_short_position_return():
    from qr_project.backtest import backtest_long_short

    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    weights = pd.DataFrame(
        [[1.0, -1.0], [0.0, 0.0]],
        index=dates,
        columns=["LONG", "SHORT"],
    )
    returns = pd.DataFrame(
        [[0.0, 0.0], [0.10, float("nan")]],
        index=dates,
        columns=weights.columns,
    )

    with pytest.raises(ValueError, match="missing return for held asset SHORT"):
        backtest_long_short(returns, weights)



def test_long_short_weights_keeps_one_asset_per_sleeve_for_small_quantiles():
    from qr_project.backtest import long_short_weights

    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    signal = pd.DataFrame(
        [list(range(10))],
        index=dates,
        columns=[f"A{i}" for i in range(10)],
    )

    weights = long_short_weights(signal, quantile=0.05)

    assert (weights.loc[dates[0]] != 0.0).sum() == 2
    assert weights.loc[dates[0]].sum() == pytest.approx(0.0)
    assert weights.loc[dates[0]].abs().sum() == pytest.approx(2.0)



def test_long_only_backtest_charges_rebalance_cost_with_new_holdings_return():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    weights = pd.DataFrame(
        {"A": [1.0, 0.0, 1.0], "B": [0.0, 1.0, 0.0]},
        index=dates,
    )
    returns = pd.DataFrame(
        {"A": [0.0, 0.10, 0.20], "B": [0.0, 0.05, -0.10]},
        index=dates,
    )

    result = backtest(returns, weights, cost_bps=10.0)

    # The first date is the formation timestamp: no old position earned
    # returns and no new position has yet incurred its holding-period cost.
    assert result.loc[dates[0], "gross_return"] == pytest.approx(0.0)
    assert result.loc[dates[0], "turnover"] == pytest.approx(0.0)
    assert result.loc[dates[0], "cost"] == pytest.approx(0.0)
    # Initial deployment from cash is charged alongside the first held return.
    assert result.loc[dates[1], "gross_return"] == pytest.approx(0.10)
    assert result.loc[dates[1], "turnover"] == pytest.approx(1.0)
    assert result.loc[dates[1], "cost"] == pytest.approx(0.001)
    # The switch from A to B is charged in the period B earns its return.
    assert result.loc[dates[2], "gross_return"] == pytest.approx(-0.10)
    expected_switch_turnover = 0.5 * (
        abs(0.0 - 1.1 / 1.099) + abs(1.0 - 0.0)
        + abs(0.0 - (1.0 - 1.1 / 1.099))
    )
    assert result.loc[dates[2], "turnover"] == pytest.approx(expected_switch_turnover)
    assert result.loc[dates[2], "cost"] == pytest.approx(
        expected_switch_turnover * 0.001
    )



def test_long_only_turnover_uses_drifted_pretrade_weights():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    weights = pd.DataFrame(
        {"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]},
        index=dates,
    )
    returns = pd.DataFrame(
        {"A": [0.0, 0.20, 0.0], "B": [0.0, 0.00, 0.0]},
        index=dates,
    )

    result = backtest(returns, weights, cost_bps=100.0)

    # A's gain and the deployment cost both change post-return NAV.
    expected_turnover = 0.5 * (
        abs(0.5 - 0.6 / 1.09)
        + abs(0.5 - 0.5 / 1.09)
        + abs(0.0 - (1.0 - 0.6 / 1.09 - 0.5 / 1.09))
    )
    assert result.loc[dates[2], "turnover"] == pytest.approx(expected_turnover)
    assert result.loc[dates[2], "cost"] == pytest.approx(
        expected_turnover * 0.01
    )


def test_long_short_turnover_uses_drifted_pretrade_weights():
    from qr_project.backtest import backtest_long_short

    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    weights = pd.DataFrame(
        {"LONG": [1.0, 1.0, 1.0], "SHORT": [-1.0, -1.0, -1.0]},
        index=dates,
    )
    returns = pd.DataFrame(
        {"LONG": [0.0, 0.10, 0.0], "SHORT": [0.0, -0.05, 0.0]},
        index=dates,
    )

    result = backtest_long_short(returns, weights, cost_bps=100.0)

    expected_turnover = 0.5 * (
        abs(1.0 - 1.10 / 1.14) + abs(-1.0 - (-0.95 / 1.14))
    )
    assert result.loc[dates[2], "turnover"] == pytest.approx(expected_turnover)



def test_backtest_rejects_infinite_target_weights():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    weights = pd.DataFrame({"A": [float("inf"), 1.0]}, index=dates)
    returns = pd.DataFrame({"A": [0.0, 0.0]}, index=dates)

    with pytest.raises(ValueError, match="weights must not contain infinite"):
        backtest(returns, weights)


def test_equal_weight_benchmark_excludes_infinite_returns():
    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    returns = pd.DataFrame(
        {"A": [0.1], "B": [float("inf")], "C": [0.2]}, index=dates
    )

    weights = equal_weight_benchmark(returns)

    assert weights.loc[dates[0], "A"] == pytest.approx(0.5)
    assert weights.loc[dates[0], "B"] == 0.0
    assert weights.loc[dates[0], "C"] == pytest.approx(0.5)



def test_long_short_backtest_rejects_infinite_held_return():
    from qr_project.backtest import backtest_long_short

    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    weights = pd.DataFrame({"LONG": [1.0, 0.0]}, index=dates)
    returns = pd.DataFrame({"LONG": [0.0, float("inf")]}, index=dates)

    with pytest.raises(ValueError, match="missing return for held asset LONG"):
        backtest_long_short(returns, weights)


def test_forward_aligned_long_short_uses_same_date_weights_and_forward_labels():
    from qr_project.backtest import backtest_forward_aligned_long_short

    dates = pd.date_range("2022-01-31", periods=2, freq="ME")
    weights = pd.DataFrame(
        [[1.0, -1.0], [-1.0, 1.0]],
        index=dates,
        columns=["A", "B"],
    )
    forward = pd.DataFrame(
        [[0.10, -0.05], [0.02, -0.01]],
        index=dates,
        columns=weights.columns,
    )

    result = backtest_forward_aligned_long_short(forward, weights, cost_bps=10.0)

    assert result.loc[dates[0], "gross_return"] == pytest.approx(0.15)
    assert result.loc[dates[0], "turnover"] == pytest.approx(1.0)
    assert result.loc[dates[0], "cost"] == pytest.approx(0.001)
    assert result.loc[dates[0], "net_return"] == pytest.approx(0.149)
    assert result.loc[dates[0], "gross_exposure"] == pytest.approx(2.0)
    assert result.loc[dates[0], "net_exposure"] == pytest.approx(0.0)
    assert result.loc[dates[1], "gross_return"] == pytest.approx(-0.03)


def test_forward_aligned_long_short_rejects_missing_return_on_current_holding():
    from qr_project.backtest import backtest_forward_aligned_long_short

    dates = pd.date_range("2022-01-31", periods=2, freq="ME")
    weights = pd.DataFrame(
        [[1.0, -1.0], [0.0, 0.0]],
        index=dates,
        columns=["A", "B"],
    )
    forward = pd.DataFrame(
        [[0.10, float("nan")], [0.0, 0.0]],
        index=dates,
        columns=weights.columns,
    )

    with pytest.raises(ValueError, match="missing forward return for held asset B"):
        backtest_forward_aligned_long_short(forward, weights)



def test_backtest_exposure_scaler_holds_residual_cash():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    weights = pd.DataFrame(
        [[0.5, 0.5]] * 3, index=dates, columns=["A", "B"]
    )
    returns = pd.DataFrame(
        [[0.0, 0.0], [0.2, 0.2], [0.3, 0.3]],
        index=dates,
        columns=weights.columns,
    )
    exposure = pd.Series([0.5, 0.25, 0.25], index=dates)

    result = backtest(returns, weights, cost_bps=0.0, exposure=exposure)

    assert result.loc[dates[1], "gross_return"] == pytest.approx(0.10)
    assert result.loc[dates[2], "gross_return"] == pytest.approx(0.075)
    assert result.loc[dates[1], "turnover"] == pytest.approx(0.5)
    assert result.loc[dates[2], "turnover"] > 0.0


def test_backtest_rejects_invalid_exposure_scalers():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    weights = pd.DataFrame([[1.0], [1.0]], index=dates, columns=["A"])
    returns = pd.DataFrame([[0.0], [0.1]], index=dates, columns=["A"])
    with pytest.raises(ValueError, match="lie in"):
        backtest(
            returns, weights,
            exposure=pd.Series([1.0, 1.1], index=dates),
        )
