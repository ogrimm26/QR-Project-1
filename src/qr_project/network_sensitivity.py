"""One-at-a-time sensitivity checks for the directed peer-momentum graph."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest_forward_aligned_long_short, long_short_weights
from .metrics import performance_summary
from .network import _peer_momentum_score, estimate_lead_lag_network
from .research import information_coefficients


NETWORK_SENSITIVITY_CONFIGS = (
    ("Baseline", 36, 5, 0.05),
    ("Window 24", 24, 5, 0.05),
    ("Window 60", 60, 5, 0.05),
    ("Neighbours 3", 36, 3, 0.05),
    ("Neighbours 8", 36, 8, 0.05),
    ("Correlation floor 0.02", 36, 5, 0.02),
    ("Correlation floor 0.10", 36, 5, 0.10),
)


def _directed_peer_momentum(
    returns: pd.DataFrame,
    own_momentum: pd.DataFrame,
    *,
    window: int,
    n_neighbors: int,
    min_observations: int,
    min_correlation: float,
    fdr_q: float,
) -> pd.DataFrame:
    """Build one directed peer-momentum panel with the production timing."""
    output = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    demeaned = returns.sub(returns.mean(axis=1), axis=0)
    for current in range(min_observations + 1, len(returns)):
        start = max(0, current - window - 1)
        source_history = demeaned.iloc[start : current - 1]
        target_history = demeaned.iloc[start + 1 : current]
        if len(source_history) < min_observations:
            continue
        weights, _ = estimate_lead_lag_network(
            source_history,
            target_history,
            n_neighbors=n_neighbors,
            min_observations=min_observations,
            min_correlation=min_correlation,
            fdr_q=fdr_q,
        )
        output.iloc[current] = _peer_momentum_score(
            weights, own_momentum.iloc[current]
        )
    return output


def evaluate_network_parameter_sensitivity(
    returns: pd.DataFrame,
    own_momentum: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    min_observations: int = 24,
    fdr_q: float = 0.10,
    quantile: float = 0.20,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Compare predeclared graph settings on one common asset-date sample.

    The seven configurations vary one parameter at a time around the
    production setting (36-month window, five neighbours, 0.05 correlation
    floor). This is a descriptive sensitivity analysis, not a search for the
    best configuration; no setting is selected from the reported outcomes.
    """
    if not returns.index.equals(own_momentum.index) or not returns.index.equals(
        forward_returns.index
    ):
        raise ValueError("returns, own_momentum, and forward_returns must share dates")
    if not returns.columns.equals(own_momentum.columns) or not returns.columns.equals(
        forward_returns.columns
    ):
        raise ValueError("returns, own_momentum, and forward_returns must share assets")
    if min_observations < 3 or not 0.0 < fdr_q <= 1.0:
        raise ValueError("invalid minimum observations or FDR level")
    if not 0.0 < quantile <= 0.5 or cost_bps < 0:
        raise ValueError("invalid portfolio configuration")

    features = {}
    for label, window, n_neighbors, min_correlation in NETWORK_SENSITIVITY_CONFIGS:
        if window < min_observations:
            raise ValueError("each graph window must cover min_observations")
        features[label] = _directed_peer_momentum(
            returns,
            own_momentum,
            window=window,
            n_neighbors=n_neighbors,
            min_observations=min_observations,
            min_correlation=min_correlation,
            fdr_q=fdr_q,
        )

    common = forward_returns.replace([np.inf, -np.inf], np.nan).notna()
    for feature in features.values():
        common &= feature.replace([np.inf, -np.inf], np.nan).notna()
    target = forward_returns.where(common)

    rows = []
    for label, window, n_neighbors, min_correlation in NETWORK_SENSITIVITY_CONFIGS:
        score = features[label].where(common)
        ic = information_coefficients(score, target)["Rank IC"]
        weights = long_short_weights(
            score, quantile=quantile, gross_exposure=2.0
        )
        portfolio = backtest_forward_aligned_long_short(
            target, weights, cost_bps=cost_bps
        )
        active = weights.abs().sum(axis=1) > 0.0
        net = portfolio["net_return"].where(active).dropna()
        stats = performance_summary(net) if len(net) >= 2 else pd.Series(dtype=float)
        rows.append({
            "Configuration": label,
            "Window": window,
            "Neighbours": n_neighbors,
            "Correlation floor": min_correlation,
            "Mean rank IC": float(ic.mean()),
            "Net CAGR": float(stats.get("CAGR", np.nan)),
            "Net Sharpe": float(stats.get("Sharpe Ratio", np.nan)),
            "Max drawdown": float(stats.get("Maximum Drawdown", np.nan)),
            "Mean one-way turnover": (
                float(portfolio.loc[active, "turnover"].mean())
                if active.any() else np.nan
            ),
            "Forecast months": int(ic.notna().sum()),
            "Portfolio months": int(net.size),
            "Sample assets": int(returns.shape[1]),
            "Common target observations": int(common.sum().sum()),
        })
    return pd.DataFrame(rows).set_index("Configuration")
