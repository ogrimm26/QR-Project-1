import numpy as np
import pandas as pd
import pytest

from qr_project.robustness_temporal import evaluate_temporal_stability


def _panels(n_dates=96, n_assets=40, seed=23):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-31", periods=n_dates, freq="ME")
    assets = [f"S{i:03d}" for i in range(n_assets)]
    signal = pd.DataFrame(
        rng.normal(size=(n_dates, n_assets)), index=dates, columns=assets
    )
    # Positive expected returns conditional on signal, with independent noise.
    noise = rng.normal(scale=0.03, size=(n_dates, n_assets))
    returns = 0.004 * signal.to_numpy() + noise
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0),
        index=dates, columns=assets,
    )
    return dates, signal, prices


def test_summary_contains_predeclared_five_tests_and_diagnostics():
    _, signal, prices = _panels()
    summary, diagnostics = evaluate_temporal_stability(signal, prices)
    assert list(summary.index) == ["H22", "H23", "H24-1M", "H24-3M", "H24-6M"]
    assert {"rolling_36m_rank_ic", "momentum_rank_ic_1m",
            "momentum_rank_ic_3m", "momentum_rank_ic_6m"}.issubset(diagnostics.columns)


def test_future_prices_do_not_change_past_formation_date_targets():
    dates, signal, prices = _panels()
    _, baseline = evaluate_temporal_stability(signal, prices)
    changed = prices.copy()
    changed.loc[dates[70]:] *= 1.7
    _, revised = evaluate_temporal_stability(signal, changed)
    pd.testing.assert_series_equal(
        baseline["momentum_rank_ic_1m"].loc[:dates[68]],
        revised["momentum_rank_ic_1m"].loc[:dates[68]],
    )
    pd.testing.assert_series_equal(
        baseline["momentum_rank_ic_3m"].loc[:dates[66]],
        revised["momentum_rank_ic_3m"].loc[:dates[66]],
    )


def test_overlapping_horizon_tests_use_expected_hac_lags():
    _, signal, prices = _panels()
    summary, _ = evaluate_temporal_stability(signal, prices)
    assert summary.loc["H24-1M", "HAC lags"] == 0
    assert summary.loc["H24-3M", "HAC lags"] == 2
    assert summary.loc["H24-6M", "HAC lags"] == 5


def test_missing_returns_remain_missing_and_do_not_get_imputed():
    _, signal, prices = _panels()
    prices.iloc[-20:, :5] = np.nan
    summary, diagnostics = evaluate_temporal_stability(signal, prices)
    assert pd.isna(diagnostics["momentum_rank_ic_6m"].iloc[-1])
    assert summary.loc["H24-6M", "Months"] < summary.loc["H24-1M", "Months"]


def test_invalid_axes_and_horizon_configuration_raise():
    _, signal, prices = _panels()
    with pytest.raises(ValueError, match="identical axes"):
        evaluate_temporal_stability(signal, prices.iloc[:, :-1])
    with pytest.raises(ValueError, match="predeclared"):
        evaluate_temporal_stability(signal, prices, horizons=(1, 2, 6))
    with pytest.raises(ValueError, match="fdr_q"):
        evaluate_temporal_stability(signal, prices, fdr_q=0)


def test_declining_signal_quality_produces_negative_h22_trend():
    rng = np.random.default_rng(8)
    dates = pd.date_range("2000-01-31", periods=120, freq="ME")
    assets = [f"D{i:03d}" for i in range(80)]
    signal_values = rng.normal(size=(len(dates), len(assets)))
    signal = pd.DataFrame(signal_values, index=dates, columns=assets)
    strength = np.linspace(0.08, 0.001, len(dates))[:, None]
    returns = rng.normal(scale=0.008, size=signal_values.shape)
    returns[1:] += strength[:-1] * signal_values[:-1]
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0),
        index=dates, columns=assets,
    )
    summary, _ = evaluate_temporal_stability(signal, prices)
    assert summary.loc["H22", "Effect"] < 0


def test_predeclared_midpoint_shift_detects_direction_of_level_change():
    rng = np.random.default_rng(9)
    dates = pd.date_range("2000-01-31", periods=120, freq="ME")
    assets = [f"B{i:03d}" for i in range(80)]
    signal_values = rng.normal(size=(len(dates), len(assets)))
    signal = pd.DataFrame(signal_values, index=dates, columns=assets)
    strength = np.r_[np.full(60, 0.06), np.full(60, -0.03)][:, None]
    returns = rng.normal(scale=0.008, size=signal_values.shape)
    returns[1:] += strength[:-1] * signal_values[:-1]
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0),
        index=dates, columns=assets,
    )
    summary, _ = evaluate_temporal_stability(signal, prices)
    assert summary.loc["H23", "Effect"] < 0
