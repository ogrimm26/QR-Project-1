import numpy as np
import pandas as pd
import pytest

from qr_project.signal_persistence import evaluate_signal_persistence


def _panels(n_months=120, n_assets=35, seed=73):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-31", periods=n_months, freq="ME")
    assets = [f"A{i:03d}" for i in range(n_assets)]
    returns = rng.normal(0.004, 0.05, size=(n_months, n_assets))
    prices = pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=dates, columns=assets)
    signal = pd.DataFrame(rng.normal(size=(n_months, n_assets)), index=dates, columns=assets)
    return signal, prices


def test_persistence_summary_and_forecast_diagnostics_schema():
    signal, prices = _panels()
    summary, diagnostics = evaluate_signal_persistence(signal, prices)
    assert list(summary.index) == ["H28", "H29", "H30"]
    assert {"ar1_forecast", "expanding_mean_forecast",
            "benchmark_minus_ar1_squared_error"}.issubset(diagnostics.columns)
    assert summary.loc["H30", "Months"] >= 12


def test_walk_forward_forecasts_are_unavailable_before_training_window():
    signal, prices = _panels()
    _, diagnostics = evaluate_signal_persistence(signal, prices, min_train_months=36)
    assert diagnostics["ar1_forecast"].iloc[:36].isna().all()
    assert diagnostics["expanding_mean_forecast"].iloc[:36].isna().all()
    assert diagnostics["ar1_forecast"].iloc[36:].notna().any()


def test_future_price_changes_do_not_change_earlier_forecasts():
    signal, prices = _panels()
    _, baseline = evaluate_signal_persistence(signal, prices)
    changed = prices.copy()
    changed.iloc[80:] *= 1.25
    _, revised = evaluate_signal_persistence(signal, changed)
    pd.testing.assert_series_equal(
        baseline["ar1_forecast"].iloc[:79],
        revised["ar1_forecast"].iloc[:79],
    )
    pd.testing.assert_series_equal(
        baseline["expanding_mean_forecast"].iloc[:79],
        revised["expanding_mean_forecast"].iloc[:79],
    )


def test_missing_cross_section_is_not_imputed_or_compressed_in_ar1():
    signal, prices = _panels()
    signal.iloc[60, :] = np.nan
    _, diagnostics = evaluate_signal_persistence(signal, prices)
    assert pd.isna(diagnostics["momentum_rank_ic_1m"].iloc[60])
    assert pd.isna(diagnostics["ar1_forecast"].iloc[61])


def test_nonconsecutive_months_and_invalid_configuration_raise():
    signal, prices = _panels()
    keep = np.r_[0:50, 51:len(prices)]
    gap_signal = signal.iloc[keep].copy()
    gap_prices = prices.iloc[keep].copy()
    with pytest.raises(ValueError, match="consecutive"):
        evaluate_signal_persistence(gap_signal, gap_prices)
    with pytest.raises(ValueError, match="fdr_q"):
        evaluate_signal_persistence(signal, prices, fdr_q=0)
