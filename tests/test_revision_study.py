import numpy as np
import pandas as pd
import pytest

from qr_project.revision_study import evaluate_revision_incremental_value


def _panels(seed=17, n_dates=72, n_assets=24):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-01-31", periods=n_dates, freq="ME")
    assets = [f"A{i:02d}" for i in range(n_assets)]
    revision = pd.DataFrame(
        rng.normal(size=(n_dates, n_assets)), index=dates, columns=assets
    )
    baseline = pd.DataFrame(
        rng.normal(size=(n_dates, n_assets)), index=dates, columns=assets
    )
    noise = rng.normal(scale=0.035, size=(n_dates, n_assets))
    forward = 0.025 * revision.to_numpy() + noise
    returns = pd.DataFrame(forward, index=dates, columns=assets)
    return {"momentum": baseline}, {"roa_revision_momentum": revision}, returns


def test_revision_study_compares_models_on_identical_asset_date_sample():
    baseline, revisions, forward = _panels()
    revisions["roa_revision_acceleration"] = revisions[
        "roa_revision_momentum"
    ] * 0.5
    revisions["roa_revision_acceleration"].iloc[10:15, 0] = np.nan

    summary, feature_summary, diagnostics, predictions = (
        evaluate_revision_incremental_value(
            baseline, revisions, forward,
            train_window=24, min_train_months=12, ridge_alpha=0.1,
        )
    )

    assert summary.loc["Baseline", "Asset-date observations"] == (
        summary.loc["Baseline + revisions", "Asset-date observations"]
    )
    assert summary.loc["Baseline + revisions", "Asset-date observations"] > 0
    assert predictions["Baseline"].notna().equals(
        predictions["Baseline + revisions"].notna()
    )
    assert "incremental_rank_ic" in diagnostics
    assert set(feature_summary.index) == set(revisions)
    assert "incremental_rank_ic_hac" in diagnostics.attrs


def test_exploratory_diagnostics_do_not_expand_confirmatory_model():
    baseline, revisions, forward = _panels()
    diagnostics = {
        **revisions,
        "days_since_last_revision": revisions["roa_revision_momentum"] * -1.0,
    }
    diagnostics["days_since_last_revision"].iloc[:20, :] = np.nan

    summary, feature_summary, _, _ = evaluate_revision_incremental_value(
        baseline, revisions, forward,
        diagnostic_features=diagnostics,
        train_window=24, min_train_months=12, ridge_alpha=0.1,
    )

    assert summary.loc["Increment", "Features"] == len(revisions)
    assert set(feature_summary.index) == set(diagnostics)


def test_revision_study_detects_planted_incremental_predictive_information():
    baseline, revisions, forward = _panels(seed=21)

    summary, _, _, _ = evaluate_revision_incremental_value(
        baseline, revisions, forward,
        train_window=24, min_train_months=12, ridge_alpha=0.1,
    )

    assert summary.loc["Baseline + revisions", "OOS cross-sectional R2"] > (
        summary.loc["Baseline", "OOS cross-sectional R2"]
    )
    assert summary.loc["Increment", "Mean OOS rank IC"] > 0


def test_revision_study_prediction_at_t_does_not_use_forward_return_at_t():
    baseline, revisions, forward = _panels(seed=31)
    altered = forward.copy()
    target_date = forward.index[48]
    altered.loc[target_date] = np.linspace(-0.8, 0.8, forward.shape[1])

    original = evaluate_revision_incremental_value(
        baseline, revisions, forward,
        train_window=24, min_train_months=12, ridge_alpha=0.1,
    )[3]["Baseline + revisions"]
    changed = evaluate_revision_incremental_value(
        baseline, revisions, altered,
        train_window=24, min_train_months=12, ridge_alpha=0.1,
    )[3]["Baseline + revisions"]

    pd.testing.assert_series_equal(
        original.loc[target_date], changed.loc[target_date]
    )


def test_revision_study_rejects_overlapping_feature_names_and_bad_windows():
    baseline, revisions, forward = _panels()
    duplicate = {"momentum": revisions["roa_revision_momentum"]}

    with pytest.raises(ValueError, match="unique"):
        evaluate_revision_incremental_value(
            baseline, duplicate, forward,
            train_window=24, min_train_months=12,
        )
    with pytest.raises(ValueError, match="training-window"):
        evaluate_revision_incremental_value(
            baseline, revisions, forward,
            train_window=12, min_train_months=24,
        )


def test_revision_study_rejects_nonidentical_axes():
    baseline, revisions, forward = _panels()
    revisions["roa_revision_momentum"] = revisions[
        "roa_revision_momentum"
    ].iloc[:, :-1]

    with pytest.raises(ValueError, match="identical axes"):
        evaluate_revision_incremental_value(
            baseline, revisions, forward,
            train_window=24, min_train_months=12,
        )
