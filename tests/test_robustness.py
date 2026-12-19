import numpy as np
import pandas as pd
import pytest

from qr_project.robustness import evaluate_robustness_hypotheses


def _panels(n_dates=72, n_assets=30, seed=41):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-31", periods=n_dates, freq="ME")
    assets = [f"A{i:02d}" for i in range(n_assets)]
    target = pd.DataFrame(
        rng.normal(0, 0.04, (n_dates, n_assets)), index=dates, columns=assets
    )
    signals = {
        key: pd.DataFrame(
            rng.normal(size=(n_dates, n_assets)), index=dates, columns=assets
        )
        for key in (
            "momentum_12_1", "reversal_1m", "low_volatility",
            "book_to_market", "gross_profitability", "asset_growth",
            "peer_momentum", "network_in_strength",
        )
    }
    market_cap = pd.DataFrame(
        np.tile(np.geomspace(1e8, 1e12, n_assets), (n_dates, 1)),
        index=dates, columns=assets,
    )
    industry = pd.DataFrame(
        np.tile([f"Industry-{i % 5}" for i in range(n_assets)], (n_dates, 1)),
        index=dates, columns=assets,
    )
    return dates, assets, signals, target, market_cap, industry


def test_h19_uses_lagged_crowding_not_contemporaneous_crowding():
    dates, _, signals, target, cap, industry = _panels()
    _, base_diag = evaluate_robustness_hypotheses(signals, target, cap, industry)
    changed = {key: frame.copy() for key, frame in signals.items()}
    changed["momentum_12_1"].iloc[41:] = np.random.default_rng(2).normal(
        size=changed["momentum_12_1"].iloc[41:].shape
    )
    _, changed_diag = evaluate_robustness_hypotheses(changed, target, cap, industry)
    pd.testing.assert_series_equal(
        changed_diag["lagged_factor_crowding"].loc[:dates[40]],
        base_diag["lagged_factor_crowding"].loc[:dates[40]],
    )


def test_h20_industry_relative_signal_is_evaluated_on_common_sample():
    _, _, signals, target, cap, industry = _panels()
    summary, diagnostics = evaluate_robustness_hypotheses(
        signals, target, cap, industry
    )
    assert summary.loc["H20", "Months"] > 0
    assert diagnostics["industry_relative_minus_absolute_ic"].notna().any()


def test_h21_reports_three_disjoint_size_terciles():
    _, _, signals, target, cap, industry = _panels()
    summary, diagnostics = evaluate_robustness_hypotheses(
        signals, target, cap, industry
    )
    assert {"H21-S", "H21-M", "H21-L"}.issubset(summary.index)
    assert all(
        diagnostics[f"{name}_size_momentum_rank_ic"].notna().any()
        for name in ("small", "mid", "large")
    )


def test_missing_industry_or_size_metadata_is_insufficient_not_imputed():
    _, _, signals, target, _, _ = _panels()
    summary, diagnostics = evaluate_robustness_hypotheses(
        signals, target, None, None
    )
    assert summary.loc["H20", "Status"] == "Insufficient evidence"
    assert summary.loc["H21-S", "Status"] == "Insufficient evidence"
    assert diagnostics["industry_relative_momentum_rank_ic"].isna().all()


def test_future_month_changes_do_not_change_prior_lagged_crowding():
    dates, _, signals, target, cap, industry = _panels()
    _, base_diag = evaluate_robustness_hypotheses(signals, target, cap, industry)
    changed = {key: frame.copy() for key, frame in signals.items()}
    rng = np.random.default_rng(7)
    for frame in changed.values():
        frame.loc[dates[45]:] = rng.normal(
            size=frame.loc[dates[45]:].shape
        )
    _, changed_diag = evaluate_robustness_hypotheses(changed, target, cap, industry)
    pd.testing.assert_series_equal(
        base_diag["lagged_factor_crowding"].loc[:dates[45]],
        changed_diag["lagged_factor_crowding"].loc[:dates[45]],
    )


def test_axis_mismatch_and_invalid_configuration_raise():
    _, _, signals, target, cap, industry = _panels()
    with pytest.raises(ValueError, match="identical axes"):
        evaluate_robustness_hypotheses(
            signals, target, cap.iloc[:, :-1], industry
        )
    with pytest.raises(ValueError, match="fdr_q"):
        evaluate_robustness_hypotheses(
            signals, target, cap, industry, fdr_q=0
        )
