import numpy as np
import pandas as pd
import pytest

from qr_project.network_ablation import _bh_qvalues, walk_forward_network_ablation


def test_network_ablation_uses_one_common_sample_for_all_variants():
    rng = np.random.default_rng(41)
    dates = pd.date_range("2015-01-31", periods=30, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    frames = {
        name: pd.DataFrame(rng.normal(size=(30, 12)), index=dates, columns=assets)
        for name in (
            "momentum_12_1", "reversal_1m", "peer_momentum",
            "network_in_strength", "peer_momentum_symmetric",
            "peer_momentum_neutralized",
            "peer_momentum_placebo",
        )
    }
    target = 0.01 * frames["momentum_12_1"] + pd.DataFrame(
        rng.normal(scale=0.01, size=(30, 12)), index=dates, columns=assets
    )
    frames["peer_momentum_placebo"].iloc[4, 0] = np.nan
    frames["peer_momentum_neutralized"].iloc[8, 1] = np.nan

    predictions, summary = walk_forward_network_ablation(
        frames, target, train_window=12, min_train_months=6,
        ridge_alpha=1.0, quantile=0.25, cost_bps=10,
    )

    assert set(predictions) == {
        "Baseline", "Directed lead-lag peer momentum", "Network in-strength",
        "Symmetric correlation peer momentum", "Neutralised peer momentum",
        "Degree-matched placebo", "Directed peer momentum + in-strength",
    }
    common_counts = [int(frame.notna().sum().sum()) for frame in predictions.values()]
    assert len(set(common_counts)) == 1
    assert summary["Common target observations"].nunique() == 1
    assert summary["Common target observations"].iloc[0] == (
        target.notna() & frames["peer_momentum_placebo"].notna()
        & frames["peer_momentum_neutralized"].notna()
        & frames["peer_momentum"].notna()
        & frames["peer_momentum_symmetric"].notna()
        & frames["network_in_strength"].notna()
        & frames["momentum_12_1"].notna()
        & frames["reversal_1m"].notna()
    ).sum().sum()
    assert predictions["Baseline"].iloc[:6].isna().all().all()
    assert summary.loc["Baseline", "Incremental mean rank IC"] == 0.0
    assert summary.loc["Baseline", "Incremental OOS R²"] == 0.0
    assert {
        "Incremental mean rank IC", "Incremental IC HAC t-stat",
        "Incremental IC HAC p-value", "Incremental IC q-value",
        "Incremental OOS R²",
    }.issubset(summary.columns)
    # Every forecast month has a same-date forward label and must enter the
    # portfolio on that same formation date (not one month later).
    assert (summary["Portfolio months"] == summary["Forecast months"]).all()


def test_network_ablation_rejects_missing_variant_feature():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    assets = list("ABCD")
    frame = pd.DataFrame(np.ones((4, 4)), index=dates, columns=assets)
    with pytest.raises(ValueError, match="missing network features"):
        walk_forward_network_ablation({"baseline": frame}, frame)


def test_bh_adjustment_keeps_non_estimable_predeclared_tests_in_family():
    q_values = _bh_qvalues([0.01, 0.04, np.nan])

    assert q_values[0] == pytest.approx(0.03)
    assert q_values[1] == pytest.approx(0.06)
    assert np.isnan(q_values[2])
