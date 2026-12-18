"""Directed return networks and peer-information-diffusion characteristics.

Edges are estimated from lagged cross-sectional return pairs only. The
resulting network is predictive, not causal: it describes historical
lead-lag dependence and must be validated against simpler benchmarks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_panel(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a non-empty DataFrame")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} must have unique asset columns")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError(f"{name} must have a sorted, unique time index")


def _pairwise_correlations(
    source: np.ndarray,
    target: np.ndarray,
    min_observations: int,
) -> np.ndarray:
    """Pairwise-complete correlations; rows are sources, columns are targets."""
    x_valid = np.isfinite(source).astype(float)
    y_valid = np.isfinite(target).astype(float)
    x = np.nan_to_num(source, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)

    count = x_valid.T @ y_valid
    sum_x = x.T @ y_valid
    sum_y = x_valid.T @ y
    sum_x2 = np.square(x).T @ y_valid
    sum_y2 = x_valid.T @ np.square(y)
    sum_xy = x.T @ y

    safe_count = np.maximum(count, 1.0)
    covariance = sum_xy - sum_x * sum_y / safe_count
    variance_x = sum_x2 - np.square(sum_x) / safe_count
    variance_y = sum_y2 - np.square(sum_y) / safe_count
    denominator = np.sqrt(np.maximum(variance_x, 0.0) * np.maximum(variance_y, 0.0))

    correlation = np.full_like(covariance, np.nan, dtype=float)
    valid = (count >= min_observations) & (denominator > 1e-14)
    correlation[valid] = covariance[valid] / denominator[valid]
    return np.clip(correlation, -1.0, 1.0)


def estimate_lead_lag_network(
    source_returns: pd.DataFrame,
    target_returns: pd.DataFrame,
    *,
    n_neighbors: int = 5,
    min_observations: int = 24,
    min_correlation: float = 0.05,
) -> tuple[pd.DataFrame, pd.Series]:
    """Estimate a directed, sparse source-to-target return-predictability graph.

    Each row in source_returns is paired with the corresponding row in
    target_returns (normally the following month). Returns are demeaned across
    assets within each month before pairwise correlations are estimated.

    The returned weight matrix is oriented source x target. For each target,
    only its strongest positive incoming correlations above min_correlation
    are retained and normalised to sum to one. The companion Series is the
    unnormalised sum of retained incoming correlations (in-strength).

    This is a predictive association network, not a structural causal model.
    """
    _validate_panel(source_returns, "source_returns")
    _validate_panel(target_returns, "target_returns")
    if list(source_returns.columns) != list(target_returns.columns):
        raise ValueError("source_returns and target_returns must share asset columns")
    if len(source_returns) != len(target_returns):
        raise ValueError("source_returns and target_returns must have equal row counts")
    if n_neighbors < 1 or min_observations < 3:
        raise ValueError("n_neighbors must be positive and min_observations at least three")
    if not 0.0 <= min_correlation < 1.0:
        raise ValueError("min_correlation must lie in [0, 1)")

    assets = source_returns.columns
    source = source_returns.sub(source_returns.mean(axis=1), axis=0).to_numpy(dtype=float)
    target = target_returns.sub(target_returns.mean(axis=1), axis=0).to_numpy(dtype=float)
    correlations = _pairwise_correlations(source, target, min_observations)
    np.fill_diagonal(correlations, np.nan)

    weights = np.zeros_like(correlations, dtype=float)
    strength = np.zeros(len(assets), dtype=float)
    for target_index in range(len(assets)):
        candidates = pd.Series(correlations[:, target_index], index=assets).dropna()
        candidates = candidates.loc[candidates > min_correlation]
        if candidates.empty:
            continue
        selected = candidates.nlargest(n_neighbors)
        strength[target_index] = float(selected.sum())
        weights[assets.get_indexer(selected.index), target_index] = (
            selected.to_numpy(dtype=float) / strength[target_index]
        )

    weight_frame = pd.DataFrame(weights, index=assets, columns=assets)
    strength_series = pd.Series(strength, index=assets, name="network_in_strength")
    return weight_frame, strength_series


def build_network_characteristics(
    returns: pd.DataFrame,
    own_momentum: pd.DataFrame,
    *,
    window: int = 36,
    n_neighbors: int = 5,
    min_observations: int = 24,
    min_correlation: float = 0.05,
) -> dict[str, pd.DataFrame]:
    """Build point-in-time peer momentum and network in-strength panels.

    At formation row t, the graph uses source returns through t-2 and target
    returns through t-1. This matches the project's one-month skip convention:
    the latest own-momentum input is also based on prices through t-1.

    The peer-momentum score for target j is the weighted average of the
    neighbours' own-momentum scores at t. Missing neighbour signals are
    excluded and weights renormalised. No future return or future graph edge
    is used at t.
    """
    _validate_panel(returns, "returns")
    _validate_panel(own_momentum, "own_momentum")
    if not returns.index.equals(own_momentum.index):
        raise ValueError("returns and own_momentum must have identical time indexes")
    if list(returns.columns) != list(own_momentum.columns):
        raise ValueError("returns and own_momentum must have identical asset columns")
    if window < min_observations or min_observations < 3:
        raise ValueError("window must be at least min_observations, which must be >= 3")

    assets = returns.columns
    peer_momentum = pd.DataFrame(np.nan, index=returns.index, columns=assets)
    in_strength = pd.DataFrame(np.nan, index=returns.index, columns=assets)
    demeaned = returns.sub(returns.mean(axis=1), axis=0)

    for current in range(min_observations + 1, len(returns)):
        start = max(0, current - window - 1)
        source_history = demeaned.iloc[start : current - 1]
        target_history = demeaned.iloc[start + 1 : current]
        if len(source_history) < min_observations:
            continue

        weights, strength = estimate_lead_lag_network(
            source_history,
            target_history,
            n_neighbors=n_neighbors,
            min_observations=min_observations,
            min_correlation=min_correlation,
        )
        current_momentum = own_momentum.iloc[current]
        valid_momentum = current_momentum.notna()
        for target_asset in assets:
            incoming = weights[target_asset].where(valid_momentum, 0.0)
            total_weight = float(incoming.sum())
            if total_weight > 0.0:
                peer_momentum.loc[returns.index[current], target_asset] = float(
                    (incoming * current_momentum.fillna(0.0)).sum() / total_weight
                )
        in_strength.loc[returns.index[current]] = strength

    return {
        "peer_momentum": peer_momentum,
        "network_in_strength": in_strength,
    }
