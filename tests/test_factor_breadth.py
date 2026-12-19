import numpy as np
import pandas as pd
import pytest

from qr_project.factor_breadth import evaluate_factor_breadth


def _panels(n_dates=96, n_assets=40, seed=41):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-31", periods=n_dates, freq="ME")
    assets = [f"S{i:03d}" for i in range(n_assets)]
    common = rng.normal(size=(n_dates, n_assets))
    factors = {
        "momentum": common + rng.normal(scale=0.4, size=common.shape),
        "value": rng.normal(size=common.shape),
        "quality": 0.5 * common + rng.normal(size=common.shape),
        "low_vol": rng.normal(size=common.shape),
    }
    returns = pd.DataFrame(
        rng.normal(scale=0.03, size=common.shape), index=dates, columns=assets
    )
    return {k: pd.DataFrame(v, index=dates, columns=assets) for k, v in factors.items()}, returns


def test_breadth_summary_and_diagnostics_have_expected_schema():
    factors, returns = _panels()
    summary, diagnostics = evaluate_factor_breadth(factors, returns)
    assert list(summary.index) == ["H25", "H26", "H27"]
    assert {"effective_rank", "top_eigenvalue_share",
            "lagged_market_volatility",
            "next_month_cross_sectional_dispersion"}.issubset(diagnostics.columns)


def test_factor_permutation_does_not_change_spectral_metrics():
    factors, returns = _panels()
    _, baseline = evaluate_factor_breadth(factors, returns)
    permuted = {name: frame.iloc[:, ::-1] for name, frame in factors.items()}
    _, revised = evaluate_factor_breadth(permuted, returns)
    np.testing.assert_allclose(
        baseline["effective_rank"].to_numpy(),
        revised["effective_rank"].to_numpy(),
        equal_nan=True,
    )


def test_future_returns_do_not_change_formation_date_factor_breadth():
    factors, returns = _panels()
    _, baseline = evaluate_factor_breadth(factors, returns)
    changed = returns.copy()
    changed.iloc[70:] *= 3.0
    _, revised = evaluate_factor_breadth(factors, changed)
    pd.testing.assert_series_equal(
        baseline["effective_rank"].iloc[:70],
        revised["effective_rank"].iloc[:70],
    )
    pd.testing.assert_series_equal(
        baseline["lagged_market_volatility"].iloc[:70],
        revised["lagged_market_volatility"].iloc[:70],
    )


def test_missing_factor_coverage_is_not_imputed():
    factors, returns = _panels()
    factors["quality"].iloc[-10:, :35] = np.nan
    summary, diagnostics = evaluate_factor_breadth(factors, returns)
    assert diagnostics["effective_rank"].iloc[-1] != diagnostics["effective_rank"].iloc[-1]
    assert summary.loc["H25", "Months"] < len(returns)


def test_invalid_axes_and_configuration_raise():
    factors, returns = _panels()
    with pytest.raises(ValueError, match="identical axes"):
        evaluate_factor_breadth(
            {**factors, "bad": factors["momentum"].iloc[:, :-1]}, returns
        )
    with pytest.raises(ValueError, match="fdr_q"):
        evaluate_factor_breadth(factors, returns, fdr_q=0)
