import numpy as np
import pandas as pd
import pytest

from qr_project.reversal_deep_dive import (
    build_h02_signal,
    evaluate_h02_reversal,
)


def _prices(seed=23, months=72, assets=40):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2012-01-31", periods=months, freq="ME")
    returns = rng.normal(0.004, 0.06, size=(months, assets))
    return pd.DataFrame(
        100 * np.cumprod(1 + returns, axis=0),
        index=dates,
        columns=[f"A{i:03d}" for i in range(assets)],
    )


def test_h02_signal_is_negative_latest_completed_month_return():
    dates = pd.date_range("2020-01-31", periods=5, freq="ME")
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0, 108.9, 120.0]}, index=dates)
    signal = build_h02_signal(prices)
    assert signal.loc[dates[2], "A"] == pytest.approx(0.10)
    assert signal.loc[dates[3], "A"] == pytest.approx(-0.10)


def test_h02_prior_month_signal_is_invariant_to_future_prices():
    prices = _prices()
    _, base, _, _ = evaluate_h02_reversal(prices, min_assets=10)
    changed = prices.copy()
    cutoff = 50
    changed.iloc[cutoff:] *= np.linspace(1.0, 1.7, len(changed) - cutoff)[:, None]
    _, altered, _, _ = evaluate_h02_reversal(changed, min_assets=10)
    pd.testing.assert_frame_equal(base.iloc[:cutoff - 1], altered.iloc[:cutoff - 1])


def test_h02_detects_a_known_cross_sectional_reversal_process():
    rng = np.random.default_rng(33)
    months, assets_count = 120, 80
    returns = np.zeros((months, assets_count))
    returns[0] = rng.normal(0.0, 0.05, assets_count)
    for month in range(1, months):
        returns[month] = -0.35 * returns[month - 1] + rng.normal(
            0.0, 0.04, assets_count
        )
    dates = pd.date_range("2010-01-31", periods=months, freq="ME")
    prices = pd.DataFrame(
        100 * np.cumprod(1 + returns, axis=0),
        index=dates, columns=[f"A{i:03d}" for i in range(assets_count)],
    )
    summary, diagnostics, _, _ = evaluate_h02_reversal(
        prices, min_assets=20, bootstrap_repetitions=100
    )
    assert summary.loc["Rank Ic", "Mean"] > 0.25
    assert diagnostics["rank_ic"].dropna().mean() > 0.25


def test_h02_controls_and_liquidity_buckets_are_point_in_time_panels():
    prices = _prices(assets=60)
    rng = np.random.default_rng(7)
    cap = pd.DataFrame(
        np.exp(rng.normal(10, 1, prices.shape)),
        index=prices.index, columns=prices.columns,
    )
    volume = pd.DataFrame(
        np.exp(rng.normal(12, 1.5, prices.shape)),
        index=prices.index, columns=prices.columns,
    )
    labels = np.array(["Tech", "Finance", "Health", "Industrial", "Consumer"])
    industries = pd.DataFrame(
        np.tile(labels, (len(prices), len(prices.columns) // len(labels))),
        index=prices.index, columns=prices.columns,
    )
    summary, diagnostics, _, _ = evaluate_h02_reversal(
        prices, market_cap=cap, industries=industries,
        dollar_volume=volume, min_assets=8, bootstrap_repetitions=100,
    )
    for name in (
        "size_neutral_rank_ic", "industry_neutral_rank_ic",
        "two_way_neutral_rank_ic", "low_liquidity_rank_ic",
        "high_liquidity_rank_ic",
    ):
        assert name in diagnostics
    assert summary.loc["Rank Ic", "Role"] == "Primary"


def test_h02_liquidity_buckets_do_not_use_same_month_volume():
    prices = _prices(assets=60)
    rng = np.random.default_rng(71)
    volume = pd.DataFrame(
        np.exp(rng.normal(12, 1.0, prices.shape)),
        index=prices.index, columns=prices.columns,
    )
    _, base, _, _ = evaluate_h02_reversal(
        prices, dollar_volume=volume, min_assets=8
    )
    changed = volume.copy()
    cutoff = 45
    changed.iloc[cutoff:] *= 100.0
    _, altered, _, _ = evaluate_h02_reversal(
        prices, dollar_volume=changed, min_assets=8
    )
    pd.testing.assert_frame_equal(
        base[["low_liquidity_rank_ic", "high_liquidity_rank_ic"]].iloc[:cutoff + 1],
        altered[["low_liquidity_rank_ic", "high_liquidity_rank_ic"]].iloc[:cutoff + 1],
    )


def test_h02_daily_split_separates_prior_month_from_final_five_sessions():
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2015-01-01", periods=252 * 4)
    assets = [f"A{i:03d}" for i in range(30)]
    daily_returns = rng.normal(0.0002, 0.012, size=(len(dates), len(assets)))
    daily_prices = pd.DataFrame(
        100 * np.cumprod(1 + daily_returns, axis=0),
        index=dates, columns=assets,
    )
    monthly_prices = daily_prices.resample("ME").last()
    _, diagnostics, _, _ = evaluate_h02_reversal(
        monthly_prices, daily_prices=daily_prices,
        min_assets=8, bootstrap_repetitions=100,
    )
    assert "pre_final_5d_rank_ic" in diagnostics
    assert "final_5d_rank_ic" in diagnostics
    assert diagnostics["pre_final_5d_rank_ic"].notna().sum() > 20
    assert diagnostics["final_5d_rank_ic"].notna().sum() > 20


def test_h02_midquote_series_provides_a_separate_microstructure_check():
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2016-01-01", periods=252 * 3)
    assets = [f"A{i:03d}" for i in range(30)]
    mid_returns = rng.normal(0.0002, 0.012, size=(len(dates), len(assets)))
    midquotes = pd.DataFrame(
        100 * np.cumprod(1 + mid_returns, axis=0),
        index=dates, columns=assets,
    )
    # Simulate transaction-close bounce around the underlying midpoint.
    bounce = np.where(np.arange(len(dates))[:, None] % 2 == 0, 1.001, 0.999)
    close_prices = midquotes * bounce
    monthly_prices = close_prices.groupby(close_prices.index.to_period("M")).last()
    monthly_prices.index = pd.date_range(
        "2016-01-31", periods=len(monthly_prices), freq="ME"
    )
    _, diagnostics, _, _ = evaluate_h02_reversal(
        monthly_prices, daily_midquotes=midquotes,
        min_assets=8, bootstrap_repetitions=100,
    )
    assert "midquote_rank_ic" in diagnostics
    assert diagnostics["midquote_rank_ic"].notna().sum() > 20


def test_h02_rejects_daily_observations_after_formation_date():
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2017-01-01", periods=252 * 3)
    assets = [f"A{i:03d}" for i in range(20)]
    daily_returns = rng.normal(0.0002, 0.01, size=(len(dates), len(assets)))
    daily_prices = pd.DataFrame(
        100 * np.cumprod(1 + daily_returns, axis=0),
        index=dates, columns=assets,
    )
    monthly_prices = daily_prices.resample("ME").last()
    monthly_prices.index = monthly_prices.index - pd.Timedelta(days=10)
    with pytest.raises(ValueError, match="precedes daily observations"):
        evaluate_h02_reversal(
            monthly_prices, daily_prices=daily_prices, min_assets=5
        )


def test_h02_daily_and_monthly_panels_must_share_adjustment_basis():
    rng = np.random.default_rng(18)
    dates = pd.bdate_range("2017-01-01", periods=252 * 3)
    assets = [f"A{i:03d}" for i in range(20)]
    daily_returns = rng.normal(0.0002, 0.01, size=(len(dates), len(assets)))
    daily_prices = pd.DataFrame(
        100 * np.cumprod(1 + daily_returns, axis=0),
        index=dates, columns=assets,
    )
    monthly_prices = daily_prices.resample("ME").last() * 1.02
    with pytest.raises(ValueError, match="month-end closes must match"):
        evaluate_h02_reversal(
            monthly_prices, daily_prices=daily_prices, min_assets=5
        )


def test_h02_portfolio_is_dollar_neutral_and_costs_reduce_returns():
    prices = _prices(assets=40)
    _, _, _, portfolio = evaluate_h02_reversal(
        prices, min_assets=10, cost_bps=30
    )
    active = portfolio["gross_return"].notna()
    assert (portfolio.loc[active, "net_return"] <= portfolio.loc[active, "gross_return"] + 1e-12).all()
    assert (portfolio.loc[active, "long_exposure"] - 1.0).abs().max() < 1e-12
    assert (portfolio.loc[active, "short_exposure"] - 1.0).abs().max() < 1e-12
    assert (portfolio.loc[active, "turnover"] >= 0).all()


def test_h02_rejects_misaligned_controls_and_nonconsecutive_months():
    prices = _prices()
    cap = pd.DataFrame(1.0, index=prices.index[:-1], columns=prices.columns)
    with pytest.raises(ValueError, match="market_cap"):
        evaluate_h02_reversal(prices, market_cap=cap)
    with pytest.raises(ValueError, match="consecutive monthly"):
        evaluate_h02_reversal(prices.drop(index=prices.index[20]))
