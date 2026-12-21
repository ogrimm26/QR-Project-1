"""Matched-sample, strictly walk-forward tests of filing-revision information.

The confirmatory comparison uses identical asset-date observations and model
specification for a baseline characteristic set and that set augmented with
revision features. Forecasts at t are trained only on labels from dates s < t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qr_project.multifactor import (
    cross_sectional_oos_r2,
    ridge_walk_forward_predictions,
)
from qr_project.research import hac_mean_test, information_coefficients


def _validate_panels(
    baseline: dict[str, pd.DataFrame],
    revisions: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
) -> None:
    if not baseline or not revisions:
        raise ValueError("baseline and revision feature sets must both be non-empty")
    first = next(iter(baseline.values()))
    if (
        not isinstance(first.index, pd.DatetimeIndex)
        or not first.index.is_monotonic_increasing
        or first.index.has_duplicates
        or first.index.to_period("M").has_duplicates
    ):
        raise ValueError("feature dates must be unique increasing monthly dates")
    if not first.index.equals(forward_returns.index) or not first.columns.equals(
        forward_returns.columns
    ):
        raise ValueError("features and forward_returns must have identical axes")
    names = list(baseline) + list(revisions)
    if len(names) != len(set(names)):
        raise ValueError("baseline and revision feature names must be unique")
    for name, frame in {**baseline, **revisions}.items():
        if not frame.index.equals(first.index) or not frame.columns.equals(
            first.columns
        ):
            raise ValueError(f"feature {name} must have identical axes")


def _bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg adjustment with a fixed, predeclared family size."""
    values = np.asarray(p_values, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return [float("nan")] * len(values)
    safe = np.where(valid, values, 1.0)
    order = np.argsort(safe)
    ranked = safe[order] * len(safe) / np.arange(1, len(safe) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.full(len(values), np.nan)
    result[order] = np.minimum(adjusted, 1.0)
    result[~valid] = np.nan
    return result.tolist()


def evaluate_revision_incremental_value(
    baseline_features: dict[str, pd.DataFrame],
    revision_features: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    *,
    diagnostic_features: dict[str, pd.DataFrame] | None = None,
    train_window: int = 60,
    min_train_months: int = 24,
    ridge_alpha: float = 10.0,
    min_ic_months: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compare baseline and revision-augmented Ridge forecasts out of sample.

    Feature completeness is defined across the union of baseline and revision
    characteristics, then imposed on both model variants. Realised forward
    returns are deliberately excluded from this prediction mask: they are
    only used as historical training labels once their dates precede t, and as
    evaluation outcomes after forecasts have been generated.

    diagnostic_features may include sparse features excluded from the nested
    model (for example acceleration and days since last revision). Each
    diagnostic uses its own available sample. Returns (model_summary,
    feature_summary, monthly_diagnostics, predictions). The confirmatory model
    comparison is one predeclared nested test; diagnostic ICs receive one BH
    correction across the supplied diagnostic family.
    """
    _validate_panels(baseline_features, revision_features, forward_returns)
    diagnostic_features = (
        revision_features if diagnostic_features is None else diagnostic_features
    )
    if not diagnostic_features:
        raise ValueError("diagnostic_features must be non-empty")
    first = next(iter(baseline_features.values()))
    for name, frame in diagnostic_features.items():
        if not frame.index.equals(first.index) or not frame.columns.equals(
            first.columns
        ):
            raise ValueError(f"diagnostic feature {name} must have identical axes")
    if train_window < 1 or min_train_months < 2 or min_train_months > train_window:
        raise ValueError("invalid training-window configuration")
    if ridge_alpha < 0:
        raise ValueError("ridge_alpha cannot be negative")
    if min_ic_months < 5:
        raise ValueError("min_ic_months must be at least five")

    all_features = {**baseline_features, **revision_features}
    common = pd.DataFrame(
        True, index=forward_returns.index, columns=forward_returns.columns
    )
    for frame in all_features.values():
        common &= np.isfinite(frame)
    matched_baseline = {
        name: frame.where(common) for name, frame in baseline_features.items()
    }
    matched_augmented = {
        **matched_baseline,
        **{name: frame.where(common) for name, frame in revision_features.items()},
    }

    baseline_prediction, _ = ridge_walk_forward_predictions(
        matched_baseline,
        forward_returns,
        train_window=train_window,
        min_train_months=min_train_months,
        alpha=ridge_alpha,
    )
    augmented_prediction, _ = ridge_walk_forward_predictions(
        matched_augmented,
        forward_returns,
        train_window=train_window,
        min_train_months=min_train_months,
        alpha=ridge_alpha,
    )

    # Apply the common outcome mask after forecasting, not to feature eligibility.
    evaluation_mask = (
        baseline_prediction.notna()
        & augmented_prediction.notna()
        & np.isfinite(forward_returns)
    )
    baseline_oos = baseline_prediction.where(evaluation_mask)
    augmented_oos = augmented_prediction.where(evaluation_mask)
    realised_oos = forward_returns.where(evaluation_mask)

    baseline_ic = information_coefficients(
        baseline_oos, realised_oos
    )["Rank IC"]
    augmented_ic = information_coefficients(
        augmented_oos, realised_oos
    )["Rank IC"]
    delta_ic = augmented_ic - baseline_ic
    valid_delta = delta_ic.dropna()
    if len(valid_delta) >= min_ic_months:
        delta_test = hac_mean_test(valid_delta)
    else:
        delta_test = pd.Series({
            "mean": np.nan, "hac_std_error": np.nan, "t_stat": np.nan,
            "p_value": np.nan, "observations": len(valid_delta), "hac_lags": np.nan,
        })

    baseline_r2 = cross_sectional_oos_r2(baseline_oos, realised_oos)
    augmented_r2 = cross_sectional_oos_r2(augmented_oos, realised_oos)
    paired_observations = int(evaluation_mask.to_numpy().sum())
    model_summary = pd.DataFrame([
        {
            "Model": "Baseline",
            "Features": len(baseline_features),
            "OOS cross-sectional R2": baseline_r2,
            "Mean OOS rank IC": float(baseline_ic.mean()),
            "OOS months": int(baseline_ic.notna().sum()),
            "Asset-date observations": paired_observations,
        },
        {
            "Model": "Baseline + revisions",
            "Features": len(matched_augmented),
            "OOS cross-sectional R2": augmented_r2,
            "Mean OOS rank IC": float(augmented_ic.mean()),
            "OOS months": int(augmented_ic.notna().sum()),
            "Asset-date observations": paired_observations,
        },
        {
            "Model": "Increment",
            "Features": len(revision_features),
            "OOS cross-sectional R2": augmented_r2 - baseline_r2,
            "Mean OOS rank IC": float(delta_ic.mean()),
            "OOS months": int(valid_delta.size),
            "Asset-date observations": paired_observations,
        },
    ]).set_index("Model")

    feature_rows = []
    feature_p_values = []
    for name, panel in diagnostic_features.items():
        # Exploratory univariate diagnostics use each feature's own available
        # sample; the nested model comparison above remains strictly matched.
        ic = information_coefficients(panel, forward_returns)["Rank IC"]
        sample = ic.dropna()
        test = (
            hac_mean_test(sample)
            if len(sample) >= min_ic_months else pd.Series(dtype=float)
        )
        p_value = float(test.get("p_value", np.nan))
        feature_p_values.append(p_value)
        feature_rows.append({
            "Feature": name,
            "Mean rank IC": float(sample.mean()) if len(sample) else np.nan,
            "HAC t-stat": float(test.get("t_stat", np.nan)),
            "p-value": p_value,
            "Months": len(sample),
            "Mean cross-section": float(panel.notna().sum(axis=1).mean()),
        })
    feature_summary = pd.DataFrame(feature_rows).set_index("Feature")
    feature_summary["q-value"] = _bh_adjust(feature_p_values)

    diagnostics = pd.DataFrame({
        "baseline_rank_ic": baseline_ic,
        "augmented_rank_ic": augmented_ic,
        "incremental_rank_ic": delta_ic,
        "common_feature_assets": common.sum(axis=1),
        "oos_assets": evaluation_mask.sum(axis=1),
    })
    diagnostics.attrs["incremental_rank_ic_hac"] = delta_test.to_dict()
    diagnostics.attrs["matched_asset_date_observations"] = paired_observations
    predictions = {
        "Baseline": baseline_oos,
        "Baseline + revisions": augmented_oos,
        "Realised forward returns": realised_oos,
    }
    return model_summary, feature_summary, diagnostics, predictions
