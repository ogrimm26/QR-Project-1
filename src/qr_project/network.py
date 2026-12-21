"""Directed return networks and peer-information-diffusion characteristics.

Edges are estimated from lagged cross-sectional return pairs only. The
resulting network is predictive, not causal: it describes historical
lead-lag dependence and must be validated against simpler benchmarks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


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
) -> tuple[np.ndarray, np.ndarray]:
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
    return np.clip(correlation, -1.0, 1.0), count


def _benjamini_hochberg_mask(p_values: np.ndarray, q: float) -> np.ndarray:
    """Return the Benjamini-Hochberg rejection mask for one target's edges."""
    valid_indices = np.flatnonzero(np.isfinite(p_values))
    rejected = np.zeros(len(p_values), dtype=bool)
    if not len(valid_indices):
        return rejected
    ordered_indices = valid_indices[np.argsort(p_values[valid_indices])]
    ordered_p = p_values[ordered_indices]
    thresholds = q * np.arange(1, len(ordered_p) + 1) / len(ordered_p)
    accepted = np.flatnonzero(ordered_p <= thresholds)
    if len(accepted):
        rejected[valid_indices] = p_values[valid_indices] <= ordered_p[accepted[-1]]
    return rejected


def estimate_lead_lag_network(
    source_returns: pd.DataFrame,
    target_returns: pd.DataFrame,
    *,
    n_neighbors: int = 5,
    min_observations: int = 24,
    min_correlation: float = 0.05,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.Series]:
    """Estimate a directed, sparse source-to-target return-predictability graph.

    Each row in source_returns is paired with the corresponding row in
    target_returns (normally the following month). Returns are demeaned across
    assets within each month before pairwise correlations are estimated.

    The returned weight matrix is oriented source x target. For each target,
    only positive incoming correlations above min_correlation that survive a
    per-target Benjamini-Hochberg false-discovery-rate screen are considered.
    The strongest n_neighbors are retained and normalised to sum to one. The
    companion Series is the unnormalised sum of retained correlations.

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
    if not 0.0 < fdr_q <= 1.0:
        raise ValueError("fdr_q must lie in (0, 1]")

    assets = source_returns.columns
    source = source_returns.sub(source_returns.mean(axis=1), axis=0).to_numpy(dtype=float)
    target = target_returns.sub(target_returns.mean(axis=1), axis=0).to_numpy(dtype=float)
    correlations, counts = _pairwise_correlations(source, target, min_observations)
    np.fill_diagonal(correlations, np.nan)

    degrees_of_freedom = np.maximum(counts - 2.0, 1.0)
    safe_corr = np.clip(np.abs(correlations), 0.0, 1.0 - 1e-12)
    t_statistics = safe_corr * np.sqrt(
        degrees_of_freedom / np.maximum(1.0 - np.square(safe_corr), 1e-12)
    )
    p_values = 2.0 * student_t.sf(t_statistics, degrees_of_freedom)
    p_values[~np.isfinite(correlations) | (counts < min_observations)] = np.nan

    weights = np.zeros_like(correlations, dtype=float)
    strength = np.zeros(len(assets), dtype=float)
    for target_index in range(len(assets)):
        significant = _benjamini_hochberg_mask(p_values[:, target_index], fdr_q)
        candidate_indices = np.flatnonzero(
            significant & (correlations[:, target_index] > min_correlation)
        )
        if not len(candidate_indices):
            continue
        candidate_values = correlations[candidate_indices, target_index]
        keep_count = min(n_neighbors, len(candidate_indices))
        selected_positions = np.argpartition(
            candidate_values, len(candidate_values) - keep_count
        )[-keep_count:]
        selected_indices = candidate_indices[selected_positions]
        selected_values = correlations[selected_indices, target_index]
        strength[target_index] = float(selected_values.sum())
        weights[selected_indices, target_index] = (
            selected_values / strength[target_index]
        )

    weight_frame = pd.DataFrame(weights, index=assets, columns=assets)
    strength_series = pd.Series(strength, index=assets, name="network_in_strength")
    return weight_frame, strength_series


def estimate_symmetric_correlation_network(
    returns: pd.DataFrame,
    *,
    n_neighbors: int = 5,
    min_observations: int = 24,
    min_correlation: float = 0.05,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.Series]:
    """Estimate a symmetric contemporaneous-correlation neighbour graph.

    This is the deliberately simpler benchmark for the directed lead-lag
    network. Pairwise correlations are tested once per undirected pair, with
    Benjamini-Hochberg correction across the full upper-triangle family.
    Significant positive edges above the correlation floor are retained when
    either endpoint selects the other among its top-k neighbours. The support
    is therefore symmetric; columns are then normalised to produce incoming
    peer weights for the same scoring convention as the directed graph.

    The graph uses only the supplied trailing history and is not a causal
    network. A comparison against this baseline asks whether directional
    timing adds information beyond ordinary contemporaneous co-movement.
    """
    _validate_panel(returns, "returns")
    if n_neighbors < 1 or min_observations < 3:
        raise ValueError("n_neighbors must be positive and min_observations at least three")
    if not 0.0 <= min_correlation < 1.0:
        raise ValueError("min_correlation must lie in [0, 1)")
    if not 0.0 < fdr_q <= 1.0:
        raise ValueError("fdr_q must lie in (0, 1]")

    assets = returns.columns
    demeaned = returns.sub(returns.mean(axis=1), axis=0).to_numpy(dtype=float)
    correlations, counts = _pairwise_correlations(
        demeaned, demeaned, min_observations
    )
    upper = np.triu_indices(len(assets), k=1)
    pair_corr = correlations[upper]
    pair_count = counts[upper]
    degrees_of_freedom = np.maximum(pair_count - 2.0, 1.0)
    safe_corr = np.clip(np.abs(pair_corr), 0.0, 1.0 - 1e-12)
    t_statistics = safe_corr * np.sqrt(
        degrees_of_freedom / np.maximum(1.0 - np.square(safe_corr), 1e-12)
    )
    p_values = 2.0 * student_t.sf(t_statistics, degrees_of_freedom)
    p_values[(pair_count < min_observations) | ~np.isfinite(pair_corr)] = np.nan
    significant = _benjamini_hochberg_mask(p_values, fdr_q)
    candidates = significant & (pair_corr > min_correlation)

    candidate_adjacency = np.zeros((len(assets), len(assets)), dtype=bool)
    candidate_adjacency[upper] = candidates
    candidate_adjacency |= candidate_adjacency.T

    selected_edges: set[tuple[int, int]] = set()
    for node in range(len(assets)):
        neighbours = np.flatnonzero(candidate_adjacency[node])
        if not len(neighbours):
            continue
        order = neighbours[np.argsort(-correlations[node, neighbours])]
        for neighbour in order[:n_neighbors]:
            selected_edges.add((min(node, int(neighbour)), max(node, int(neighbour))))

    raw_weights = np.zeros((len(assets), len(assets)), dtype=float)
    for source, target in selected_edges:
        raw_weights[source, target] = correlations[source, target]
        raw_weights[target, source] = correlations[source, target]

    strength = raw_weights.sum(axis=0)
    weights = raw_weights.copy()
    column_sums = weights.sum(axis=0)
    valid_columns = column_sums > 0.0
    weights[:, valid_columns] /= column_sums[valid_columns]
    weight_frame = pd.DataFrame(weights, index=assets, columns=assets)
    strength_series = pd.Series(
        strength, index=assets, name="symmetric_network_in_strength"
    )
    return weight_frame, strength_series


def degree_matched_random_weights(
    weights: pd.DataFrame, *, random_state: int = 7, swap_factor: int = 10
) -> pd.DataFrame:
    """Randomise a directed graph while exactly preserving in/out degrees.

    Directed double-edge swaps replace (u, v), (x, y) with (u, y), (x, v).
    Self-edges and duplicate edges are rejected. The original edge-weight
    multiset is shuffled over the rewired edges and incoming weights are
    renormalised. If the graph has too few swappable edges, the returned graph
    may equal the input; callers should inspect graph size and placebo spread.
    """
    if not isinstance(weights, pd.DataFrame) or weights.empty:
        raise ValueError("weights must be a non-empty DataFrame")
    if not weights.index.is_unique or not weights.columns.is_unique:
        raise ValueError("weights must have unique node labels")
    if list(weights.index) != list(weights.columns):
        raise ValueError("weights must be a square matrix with identical axes")
    if swap_factor < 1:
        raise ValueError("swap_factor must be positive")
    matrix = weights.to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("weights must be finite and non-negative")
    if np.diag(matrix).any():
        raise ValueError("weights cannot contain self-edges")

    sources, targets = np.where(matrix > 0)
    edges = list(zip(sources.tolist(), targets.tolist()))
    if len(edges) < 2:
        return weights.copy()
    edge_set = set(edges)
    rng = np.random.default_rng(random_state)
    attempts = swap_factor * len(edges)
    accepted = 0
    for _ in range(attempts):
        first, second = rng.choice(len(edges), size=2, replace=False)
        u, v = edges[first]
        x, y = edges[second]
        if u == x or v == y or u == y or x == v:
            continue
        new_first, new_second = (u, y), (x, v)
        if new_first in edge_set or new_second in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add(new_first)
        edge_set.add(new_second)
        edges[first], edges[second] = new_first, new_second
        accepted += 1

    if accepted == 0:
        return weights.copy()
    edge_weights = matrix[sources, targets].copy()
    rng.shuffle(edge_weights)
    random_matrix = np.zeros_like(matrix)
    for (source, target), value in zip(edges, edge_weights):
        random_matrix[source, target] = value
    column_sums = random_matrix.sum(axis=0)
    valid_columns = column_sums > 0
    random_matrix[:, valid_columns] /= column_sums[valid_columns]
    return pd.DataFrame(random_matrix, index=weights.index, columns=weights.columns)


def neutralize_cross_sectional_signal(
    signal: pd.DataFrame,
    own_momentum: pd.DataFrame,
    market_cap: pd.DataFrame | None = None,
    industry_labels: pd.DataFrame | None = None,
    *,
    min_observations: int = 8,
) -> pd.DataFrame:
    """Residualise a signal against own momentum, log size, and industry FE.

    Each date is fit independently. Industry fixed effects are included only
    when labels are supplied and observed; no industry labels are inferred.
    Dates with insufficient cross-sectional degrees of freedom remain NaN.
    """
    _validate_panel(signal, "signal")
    _validate_panel(own_momentum, "own_momentum")
    if not signal.index.equals(own_momentum.index) or not signal.columns.equals(own_momentum.columns):
        raise ValueError("signal and own_momentum must have identical axes")
    for panel, name in ((market_cap, "market_cap"), (industry_labels, "industry_labels")):
        if panel is not None and (
            not panel.index.equals(signal.index) or not panel.columns.equals(signal.columns)
        ):
            raise ValueError(f"{name} must have the same axes as signal")

    residuals = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for date in signal.index:
        frame = pd.DataFrame({
            "signal": signal.loc[date],
            "own_momentum": own_momentum.loc[date],
        })
        if market_cap is not None:
            cap = pd.to_numeric(market_cap.loc[date], errors="coerce")
            frame["log_market_cap"] = np.log(cap.where(cap > 0))
        if industry_labels is not None:
            frame["industry"] = industry_labels.loc[date].astype("string")
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["signal", "own_momentum"]
        )
        if "log_market_cap" in frame:
            frame = frame.dropna(subset=["log_market_cap"])
        if len(frame) < min_observations:
            continue

        design_parts = [pd.Series(1.0, index=frame.index, name="intercept")]
        design_parts.append(frame["own_momentum"].astype(float))
        if "log_market_cap" in frame:
            design_parts.append(frame["log_market_cap"].astype(float))
        if "industry" in frame:
            dummies = pd.get_dummies(frame["industry"], prefix="industry", drop_first=True, dtype=float)
            if not dummies.empty:
                design_parts.extend([dummies[col] for col in dummies.columns])
        design = pd.concat(design_parts, axis=1).to_numpy(dtype=float)
        if len(frame) <= np.linalg.matrix_rank(design) + 1:
            continue
        y = frame["signal"].to_numpy(dtype=float)
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        residuals.loc[date, frame.index] = y - design @ beta
    return residuals


def _peer_momentum_score(
    weights: pd.DataFrame, momentum: pd.Series
) -> pd.Series:
    valid = momentum.notna()
    output = pd.Series(np.nan, index=weights.columns, dtype=float)
    for target_asset in weights.columns:
        incoming = weights[target_asset].where(valid, 0.0)
        total_weight = float(incoming.sum())
        if total_weight > 0.0:
            output[target_asset] = float(
                (incoming * momentum.fillna(0.0)).sum() / total_weight
            )
    return output


def build_network_structure_diagnostics(
    returns: pd.DataFrame,
    *,
    window: int = 36,
    n_neighbors: int = 5,
    min_observations: int = 24,
    min_correlation: float = 0.05,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report point-in-time graph topology and rolling edge stability.

    Returns a date-indexed graph summary and a (date, asset)-indexed panel.
    Effective-neighbour count is the inverse Herfindahl concentration of
    normalised incoming weights, 1 / sum(w_ij**2). Edge Jaccard compares each
    graph with the immediately preceding estimated graph; it is descriptive
    persistence, not evidence of structural or causal links.
    """
    _validate_panel(returns, "returns")
    if window < min_observations or min_observations < 3:
        raise ValueError("window must be at least min_observations, which must be >= 3")
    if n_neighbors < 1 or not 0.0 <= min_correlation < 1.0:
        raise ValueError("invalid neighbour count or correlation threshold")
    if not 0.0 < fdr_q <= 1.0:
        raise ValueError("fdr_q must lie in (0, 1]")
    assets = returns.columns
    demeaned = returns.sub(returns.mean(axis=1), axis=0)
    summary_rows = []
    asset_rows: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    previous_edges: set[tuple[int, int]] | None = None
    previous_incoming: dict[int, set[int]] | None = None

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
            fdr_q=fdr_q,
        )
        matrix = weights.to_numpy(dtype=float)
        edge_mask = matrix > 0.0
        edge_indices = np.argwhere(edge_mask)
        current_edges = {
            (int(source), int(target)) for source, target in edge_indices
        }
        incoming = {
            target: set(np.flatnonzero(edge_mask[:, target]).tolist())
            for target in range(len(assets))
        }
        in_degree = edge_mask.sum(axis=0).astype(int)
        out_degree = edge_mask.sum(axis=1).astype(int)
        concentration = np.square(matrix).sum(axis=0)
        effective = np.divide(
            1.0, concentration,
            out=np.full(len(assets), np.nan, dtype=float),
            where=concentration > 0.0,
        )
        incoming_jaccard = np.full(len(assets), np.nan, dtype=float)
        if previous_incoming is not None:
            for target in range(len(assets)):
                prior = previous_incoming[target]
                current_set = incoming[target]
                union = prior | current_set
                if union:
                    incoming_jaccard[target] = len(prior & current_set) / len(union)

        edge_jaccard = np.nan
        if previous_edges is not None:
            union = previous_edges | current_edges
            if union:
                edge_jaccard = len(previous_edges & current_edges) / len(union)
        edge_count = len(current_edges)
        asset_rows.append((
            returns.index[current],
            pd.DataFrame({
                "in_degree": in_degree,
                "out_degree": out_degree,
                "in_strength": strength.reindex(assets).to_numpy(dtype=float),
                "effective_neighbours": effective,
                "incoming_edge_jaccard": incoming_jaccard,
            }, index=assets),
        ))
        summary_rows.append({
            "date": returns.index[current],
            "edge_count": edge_count,
            "edge_density": edge_count / max(len(assets) * (len(assets) - 1), 1),
            "mean_in_degree": float(in_degree.mean()),
            "mean_out_degree": float(out_degree.mean()),
            "mean_in_strength": float(strength.mean()),
            "mean_effective_neighbours": float(np.nanmean(effective)) if np.isfinite(effective).any() else np.nan,
            "edge_jaccard": edge_jaccard,
            "edge_turnover": 1.0 - edge_jaccard if np.isfinite(edge_jaccard) else np.nan,
            "mean_incoming_edge_jaccard": float(np.nanmean(incoming_jaccard)) if np.isfinite(incoming_jaccard).any() else np.nan,
        })
        previous_edges = current_edges
        previous_incoming = incoming

    summary_columns = [
        "edge_count", "edge_density", "mean_in_degree", "mean_out_degree",
        "mean_in_strength", "mean_effective_neighbours", "edge_jaccard",
        "edge_turnover", "mean_incoming_edge_jaccard",
    ]
    asset_columns = [
        "in_degree", "out_degree", "in_strength", "effective_neighbours",
        "incoming_edge_jaccard",
    ]
    summary = (
        pd.DataFrame(summary_rows).set_index("date")
        if summary_rows else pd.DataFrame(columns=summary_columns, index=pd.DatetimeIndex([], name="date"))
    )
    if asset_rows:
        asset_panel = pd.concat(
            [frame for _, frame in asset_rows],
            keys=[date for date, _ in asset_rows],
            names=["date", "asset"],
        )
    else:
        asset_panel = pd.DataFrame(
            columns=asset_columns,
            index=pd.MultiIndex.from_arrays([[], []], names=["date", "asset"]),
        )
    return summary, asset_panel


def build_network_characteristics(
    returns: pd.DataFrame,
    own_momentum: pd.DataFrame,
    *,
    window: int = 36,
    n_neighbors: int = 5,
    min_observations: int = 24,
    min_correlation: float = 0.05,
    fdr_q: float = 0.10,
    market_cap: pd.DataFrame | None = None,
    industry_labels: pd.DataFrame | None = None,
    placebo_repeats: int = 10,
    random_state: int = 7,
    return_diagnostics: bool = False,
) -> (
    dict[str, pd.DataFrame]
    | tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]
):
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
    if placebo_repeats < 1:
        raise ValueError("placebo_repeats must be positive")
    for panel, name in ((market_cap, "market_cap"), (industry_labels, "industry_labels")):
        if panel is not None and (
            not panel.index.equals(returns.index) or not panel.columns.equals(returns.columns)
        ):
            raise ValueError(f"{name} must have the same axes as returns")

    assets = returns.columns
    peer_momentum = pd.DataFrame(np.nan, index=returns.index, columns=assets)
    symmetric_peer_momentum = pd.DataFrame(np.nan, index=returns.index, columns=assets)
    placebo_peer_momentum = pd.DataFrame(np.nan, index=returns.index, columns=assets)
    in_strength = pd.DataFrame(np.nan, index=returns.index, columns=assets)
    structure_rows = []
    structure_asset_rows = []
    previous_edges = None
    previous_incoming = None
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
            fdr_q=fdr_q,
        )
        current_momentum = own_momentum.iloc[current]
        date = returns.index[current]
        peer_momentum.loc[date] = _peer_momentum_score(weights, current_momentum)

        symmetric_weights, _ = estimate_symmetric_correlation_network(
            target_history,
            n_neighbors=n_neighbors,
            min_observations=min_observations,
            min_correlation=min_correlation,
            fdr_q=fdr_q,
        )
        symmetric_peer_momentum.loc[date] = _peer_momentum_score(
            symmetric_weights, current_momentum
        )

        placebo_scores = []
        for repeat in range(placebo_repeats):
            placebo_weights = degree_matched_random_weights(
                weights,
                random_state=int(random_state + current * placebo_repeats + repeat),
                swap_factor=10,
            )
            placebo_scores.append(
                _peer_momentum_score(placebo_weights, current_momentum)
            )
        if placebo_scores:
            placebo_peer_momentum.loc[date] = pd.concat(
                placebo_scores, axis=1
            ).median(axis=1)
        in_strength.loc[date] = strength

        matrix = weights.to_numpy(dtype=float)
        edge_mask = matrix > 0.0
        edge_indices = np.argwhere(edge_mask)
        current_edges = {
            (int(source), int(target)) for source, target in edge_indices
        }
        incoming = {
            target: set(np.flatnonzero(edge_mask[:, target]).tolist())
            for target in range(len(assets))
        }
        in_degree = edge_mask.sum(axis=0).astype(int)
        out_degree = edge_mask.sum(axis=1).astype(int)
        concentration = np.square(matrix).sum(axis=0)
        effective = np.divide(
            1.0, concentration,
            out=np.full(len(assets), np.nan, dtype=float),
            where=concentration > 0.0,
        )
        incoming_jaccard = np.full(len(assets), np.nan, dtype=float)
        if previous_incoming is not None:
            for target in range(len(assets)):
                prior = previous_incoming[target]
                current_set = incoming[target]
                union = prior | current_set
                if union:
                    incoming_jaccard[target] = len(prior & current_set) / len(union)
        edge_jaccard = np.nan
        if previous_edges is not None:
            union = previous_edges | current_edges
            if union:
                edge_jaccard = len(previous_edges & current_edges) / len(union)
        edge_count = len(current_edges)
        structure_asset_rows.append((
            date,
            pd.DataFrame({
                "in_degree": in_degree,
                "out_degree": out_degree,
                "in_strength": strength.reindex(assets).to_numpy(dtype=float),
                "effective_neighbours": effective,
                "incoming_edge_jaccard": incoming_jaccard,
            }, index=assets),
        ))
        structure_rows.append({
            "date": date,
            "edge_count": edge_count,
            "edge_density": edge_count / max(len(assets) * (len(assets) - 1), 1),
            "mean_in_degree": float(in_degree.mean()),
            "mean_out_degree": float(out_degree.mean()),
            "mean_in_strength": float(strength.mean()),
            "mean_effective_neighbours": float(np.nanmean(effective)) if np.isfinite(effective).any() else np.nan,
            "edge_jaccard": edge_jaccard,
            "edge_turnover": 1.0 - edge_jaccard if np.isfinite(edge_jaccard) else np.nan,
            "mean_incoming_edge_jaccard": float(np.nanmean(incoming_jaccard)) if np.isfinite(incoming_jaccard).any() else np.nan,
        })
        previous_edges = current_edges
        previous_incoming = incoming

    excess_peer_momentum = peer_momentum - placebo_peer_momentum
    neutral_peer_momentum = neutralize_cross_sectional_signal(
        excess_peer_momentum,
        own_momentum,
        market_cap,
        industry_labels,
    )
    features = {
        "peer_momentum": peer_momentum,
        "peer_momentum_symmetric": symmetric_peer_momentum,
        "network_in_strength": in_strength,
        "peer_momentum_placebo": placebo_peer_momentum,
        "peer_momentum_excess": excess_peer_momentum,
        "peer_momentum_neutralized": neutral_peer_momentum,
    }
    if not return_diagnostics:
        return features

    summary_columns = [
        "edge_count", "edge_density", "mean_in_degree", "mean_out_degree",
        "mean_in_strength", "mean_effective_neighbours", "edge_jaccard",
        "edge_turnover", "mean_incoming_edge_jaccard",
    ]
    asset_columns = [
        "in_degree", "out_degree", "in_strength", "effective_neighbours",
        "incoming_edge_jaccard",
    ]
    summary = (
        pd.DataFrame(structure_rows).set_index("date")
        if structure_rows else pd.DataFrame(
            columns=summary_columns,
            index=pd.DatetimeIndex([], name="date"),
        )
    )
    asset_diagnostics = (
        pd.concat(
            [frame for _, frame in structure_asset_rows],
            keys=[date for date, _ in structure_asset_rows],
            names=["date", "asset"],
        )
        if structure_asset_rows else pd.DataFrame(
            columns=asset_columns,
            index=pd.MultiIndex.from_arrays([[], []], names=["date", "asset"]),
        )
    )
    return features, summary, asset_diagnostics
