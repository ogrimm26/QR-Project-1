import numpy as np
import pandas as pd
import pytest

from qr_project.momentum_risk import (
    build_momentum_risk_scalers,
    build_momentum_risk_states,
    evaluate_momentum_risk_overlays,
)


def _risk_panels():
    rng = np.random.default_rng(131)
    dates = pd.date_range("2012-01-31", periods=96, freq="ME")
    assets = [f"A{i}" for i in range(30)]
    common_market = rng.normal(loc=0.003, scale=0.05, size=(96, 1))
    idiosyncratic = rng.normal(scale=0.03, size=(96, 30))
    returns = pd.DataFrame(
        common_market + idiosyncratic,
        index=dates,
        columns=assets,
    )
    signal = pd.DataFrame(
        rng.normal(size=(96, 30)), index=dates, columns=assets
    )
    return returns, signal


def test_momentum_risk_states_are_strictly_lagged():
    returns, _ = _risk_panels()
    options = {
        "volatility_window": 12,
        "skewness_window": 36,
        "min_skewness_observations": 24,
    }
    baseline = build_momentum_risk_states(returns, **options)
    cutoff = returns.index[60]
    changed = returns.copy()
    changed.loc[cutoff:] = changed.loc[cutoff:] * 4.0
    perturbed = build_momentum_risk_states(changed, **options)

    pd.testing.assert_series_equal(
        baseline.loc[cutoff], perturbed.loc[cutoff]
    )
    assert baseline.loc[: returns.index[23], "market_skewness"].isna().all()
    assert baseline.loc[returns.index[24], "market_skewness"].notna()


def test_risk_scalers_decrease_with_higher_volatility_and_downside_risk():
    states = pd.DataFrame({
        "market_volatility": [0.05, 0.10, 0.20],
        "market_drawdown": [0.0, -0.10, -0.30],
        "market_skewness": [0.2, -0.5, -1.0],
    })
    scalers = build_momentum_risk_scalers(states, target_volatility=0.10)

    assert scalers["market_inverse_volatility"].is_monotonic_decreasing
    assert scalers["drawdown_volatility"].is_monotonic_decreasing
    assert scalers["negative_skew_volatility"].is_monotonic_decreasing
    assert scalers.min().min() >= 0.25
    assert scalers.max().max() <= 1.0
    assert scalers["binary_drawdown_volatility"].tolist() == [1.0, 1.0, 0.5]


def test_risk_overlays_share_dates_and_report_dispersion_regimes():
    returns, signal = _risk_panels()
    states = build_momentum_risk_states(returns)
    summary, regimes, monthly = evaluate_momentum_risk_overlays(
        signal, returns, states, quantile=0.20, cost_bps=10.0
    )

    assert list(summary.index) == [
        "Static momentum", "Market Inverse Volatility",
        "Drawdown Volatility", "Negative Skew Volatility",
        "Binary Drawdown Volatility",
    ]
    assert summary["Months"].nunique() == 1
    assert (summary["Months"] > 0).all()
    assert {
        "Net CAGR", "Net Sharpe", "Max drawdown", "Worst month",
        "CVaR 5%", "Mean one-way turnover", "Incremental HAC q-value",
    }.issubset(summary.columns)
    assert set(regimes.index) == {"High dispersion", "Low dispersion"}
    assert (regimes["Months"] > 0).all()
    assert monthly.index.isin(returns.index).all()
    assert monthly.index[0] > returns.index[0]
    assert monthly["high_dispersion"].notna().any()
    assert summary.loc["Static momentum", "Mean gross exposure"] == pytest.approx(1.0)
    assert summary.loc["Market Inverse Volatility", "Mean gross exposure"] < 1.0
    dispersion = states["cross_sectional_dispersion"]
    past_median = dispersion.expanding(min_periods=24).median().shift(1)
    expected_regime = (
        (dispersion > past_median)
        .where(dispersion.notna() & past_median.notna())
        .shift(1)
    )
    pd.testing.assert_series_equal(
        monthly["high_dispersion"],
        expected_regime.reindex(monthly.index),
        check_names=False,
    )


def test_risk_overlay_costs_reduce_net_returns():
    returns, signal = _risk_panels()
    states = build_momentum_risk_states(returns)
    zero_cost, _, _ = evaluate_momentum_risk_overlays(
        signal, returns, states, cost_bps=0.0
    )
    high_cost, _, _ = evaluate_momentum_risk_overlays(
        signal, returns, states, cost_bps=30.0
    )

    assert (
        high_cost.loc["Static momentum", "Net CAGR"]
        <= zero_cost.loc["Static momentum", "Net CAGR"]
    )


def test_risk_state_builder_rejects_non_contiguous_months():
    returns, _ = _risk_panels()
    broken = returns.drop(index=returns.index[30])
    with pytest.raises(ValueError, match="contiguous monthly"):
        build_momentum_risk_states(broken)
