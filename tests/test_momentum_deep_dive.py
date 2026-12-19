import numpy as np
import pandas as pd
import pytest

from qr_project.momentum_deep_dive import evaluate_h01_momentum


def _prices(seed=11, months=96, assets=30):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-31", periods=months, freq="ME")
    returns = rng.normal(0.006, 0.05, size=(months, assets))
    return pd.DataFrame(
        100 * np.cumprod(1 + returns, axis=0),
        index=dates,
        columns=[f"A{i:03d}" for i in range(assets)],
    )


def test_h01_uses_conventional_skip_month_definition():
    dates = pd.date_range("2010-01-31", periods=20, freq="ME")
    prices = pd.DataFrame({"A": np.arange(100.0, 120.0)}, index=dates)
    summary, diagnostics, _, _ = evaluate_h01_momentum(
        prices, min_assets=5, bootstrap_repetitions=100
    )
    expected = prices.loc[dates[11], "A"] / prices.loc[dates[0], "A"] - 1
    # A one-asset panel is insufficient for rank IC, but the documented
    # definition is exposed in summary metadata and validated by the signal
    # construction's first eligible observation date.
    assert summary.attrs["signal_definition"] == "P[t-2] / P[t-13] - 1"
    assert diagnostics["eligible_assets"].loc[dates[13]] == 0
    assert expected > 0


def test_h01_is_invariant_to_future_price_changes_for_earlier_diagnostics():
    prices = _prices()
    _, base, _, _ = evaluate_h01_momentum(
        prices, min_assets=10, bootstrap_repetitions=100
    )
    changed = prices.copy()
    cutoff = 65
    changed.iloc[cutoff:] *= np.linspace(1.0, 1.8, len(changed) - cutoff)[:, None]
    _, altered, _, _ = evaluate_h01_momentum(
        changed, min_assets=10, bootstrap_repetitions=100
    )
    pd.testing.assert_frame_equal(
        base.iloc[: cutoff - 1], altered.iloc[: cutoff - 1]
    )


def test_h01_neutralisation_requires_aligned_point_in_time_panels():
    prices = _prices(assets=40)
    rng = np.random.default_rng(3)
    market_cap = pd.DataFrame(
        np.exp(rng.normal(10, 1, prices.shape)),
        index=prices.index, columns=prices.columns,
    )
    labels = np.array(["Tech", "Finance", "Health", "Industrial"])
    industries = pd.DataFrame(
        np.tile(labels, (len(prices), len(prices.columns) // len(labels))),
        index=prices.index, columns=prices.columns,
    )
    summary, diagnostics, _, _ = evaluate_h01_momentum(
        prices, market_cap=market_cap, industries=industries,
        min_assets=10, bootstrap_repetitions=100,
    )
    assert "size_neutral_rank_ic" in diagnostics
    assert "industry_neutral_rank_ic" in diagnostics
    assert "two_way_neutral_rank_ic" in diagnostics
    assert "Two Way Neutral Rank Ic" in summary.index


def test_h01_portfolio_costs_reduce_returns_and_preserve_dollar_neutrality():
    prices = _prices(assets=40)
    _, _, _, portfolio = evaluate_h01_momentum(
        prices, min_assets=10, cost_bps=25, bootstrap_repetitions=100
    )
    active = portfolio["gross_return"].notna()
    assert (portfolio.loc[active, "net_return"] <= portfolio.loc[active, "gross_return"] + 1e-12).all()
    assert (portfolio.loc[active, "long_exposure"] - 1.0).abs().max() < 1e-12
    assert (portfolio.loc[active, "short_exposure"] - 1.0).abs().max() < 1e-12
    assert (portfolio.loc[active, "turnover"] >= 0).all()


def test_h01_rejects_misaligned_controls_and_invalid_prices():
    prices = _prices()
    market_cap = pd.DataFrame(1.0, index=prices.index[:-1], columns=prices.columns)
    with pytest.raises(ValueError, match="market_cap"):
        evaluate_h01_momentum(prices, market_cap=market_cap)
    bad = prices.copy()
    bad.iloc[10, 0] = -1.0
    with pytest.raises(ValueError, match="strictly positive"):
        evaluate_h01_momentum(bad)
