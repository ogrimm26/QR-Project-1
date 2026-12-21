"""Fair walk-forward ablation of network features against a common baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest_forward_aligned_long_short, long_short_weights
from .metrics import performance_summary
from .multifactor import cross_sectional_oos_r2, walk_forward_model_comparison
from .research import hac_mean_test, information_coefficients


ALL_NETWORK_FEATURES = {
    "peer_momentum", "peer_momentum_symmetric", "network_in_strength",
    "peer_momentum_placebo", "peer_momentum_excess",
    "peer_momentum_neutralized",
}

NETWORK_FEATURES = {
    "Directed lead-lag peer momentum": "peer_momentum",
    "Symmetric correlation peer momentum": "peer_momentum_symmetric",
    "Neutralised peer momentum": "peer_momentum_neutralized",
    "Degree-matched placebo": "peer_momentum_placebo",
}


def walk_forward_network_ablation(
    standardized: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    *,
    train_window: int = 60,
    min_train_months: int = 24,
    ridge_alpha: float = 10.0,
    quantile: float = 0.20,
    cost_bps: float = 10.0,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Compare baseline and four network variants on exactly the same sample.

    The common universe is the intersection of complete observations across
    every baseline feature, all three network features, and the target. This
    prevents a feature variant from gaining/losing observations because of
    missingness. Each model is still fitted strictly on prior formation dates.
    The target is already forward-labelled at its formation date, so portfolio
    weights must be applied to the same row rather than shifted a second time.
    """
    if not standardized:
        raise ValueError("standardized characteristics are required")
    if not 0 < quantile <= 0.5 or cost_bps < 0:
        raise ValueError("invalid portfolio configuration")
    missing = set(NETWORK_FEATURES.values()).difference(standardized)
    if missing:
        raise ValueError(f"missing network features: {sorted(missing)}")

    first = next(iter(standardized.values()))
    if not first.index.equals(forward_returns.index) or not first.columns.equals(forward_returns.columns):
        raise ValueError("features and forward_returns must have identical axes")
    for name, frame in standardized.items():
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError(f"feature {name!r} has inconsistent axes")

    baseline_names = [name for name in standardized if name not in ALL_NETWORK_FEATURES]
    if not baseline_names:
        raise ValueError("at least one non-network baseline feature is required")
    all_names = baseline_names + list(NETWORK_FEATURES.values())
    common = forward_returns.replace([np.inf, -np.inf], np.nan).notna()
    for name in all_names:
        common &= standardized[name].replace([np.inf, -np.inf], np.nan).notna()

    target = forward_returns.where(common)
    variants = {"Baseline": baseline_names}
    variants.update({label: baseline_names + [feature] for label, feature in NETWORK_FEATURES.items()})
    predictions: dict[str, pd.DataFrame] = {}
    rows = []

    for label, feature_names in variants.items():
        features = {name: standardized[name].where(common) for name in feature_names}
        model_predictions, _ = walk_forward_model_comparison(
            features, target, train_window=train_window,
            min_train_months=min_train_months, ridge_alpha=ridge_alpha,
        )
        score = model_predictions["Ridge"].where(common)
        predictions[label] = score
        ic = information_coefficients(score, target)["Rank IC"].dropna()
        try:
            inference = hac_mean_test(ic) if len(ic) >= 5 else pd.Series(dtype=float)
        except ValueError:
            inference = pd.Series(dtype=float)
        weights = long_short_weights(score, quantile=quantile, gross_exposure=2.0)
        portfolio = backtest_forward_aligned_long_short(
            target, weights, cost_bps=cost_bps
        )
        active = weights.abs().sum(axis=1) > 0
        net = portfolio["net_return"].where(active).dropna()
        stats = performance_summary(net) if len(net) >= 2 else pd.Series(dtype=float)
        rows.append({
            "Variant": label,
            "Mean rank IC": float(ic.mean()) if len(ic) else np.nan,
            "IC HAC t-stat": float(inference.get("t_stat", np.nan)),
            "IC HAC p-value": float(inference.get("p_value", np.nan)),
            "OOS R²": cross_sectional_oos_r2(score, target),
            "Net CAGR": float(stats.get("CAGR", np.nan)),
            "Net Sharpe": float(stats.get("Sharpe Ratio", np.nan)),
            "Max drawdown": float(stats.get("Maximum Drawdown", np.nan)),
            "Mean one-way turnover": float(portfolio.loc[active, "turnover"].mean()) if active.any() else np.nan,
            "Forecast months": int(ic.size),
            "Portfolio months": int(net.size),
            "Common target observations": int(common.sum().sum()),
        })

    return predictions, pd.DataFrame(rows).set_index("Variant")
