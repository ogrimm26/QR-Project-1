"""Portfolio construction and cost-aware monthly backtest."""

import pandas as pd


def top_quantile_weights(
    signal: pd.DataFrame,
    quantile: float = 0.20,
    eligible: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Equal-weight the highest-ranked valid assets at each formation date."""
    if not 0 < quantile <= 1:
        raise ValueError("quantile must lie in (0, 1]")
    if eligible is not None and (
        not eligible.index.equals(signal.index)
        or not eligible.columns.equals(signal.columns)
    ):
        raise ValueError("eligible must have the same axes as signal")
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for date, row in signal.iterrows():
        valid = row.dropna()
        if eligible is not None:
            valid = valid.loc[eligible.loc[date].fillna(False).astype(bool)]
        if valid.empty:
            continue
        count = max(1, int(len(valid) * quantile))
        chosen = valid.sort_values(ascending=False, kind="mergesort").index[:count]
        weights.loc[date, chosen] = 1.0 / count
    return weights


def equal_weight_benchmark(
    returns: pd.DataFrame, eligible: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Create monthly equal weights over available, eligible assets."""
    if eligible is not None and (
        not eligible.index.equals(returns.index)
        or not eligible.columns.equals(returns.columns)
    ):
        raise ValueError("eligible must have the same axes as returns")
    available = returns.notna()
    if eligible is not None:
        available &= eligible.fillna(False).astype(bool)
    available = available.astype(float)
    totals = available.sum(axis=1).replace(0, float("nan"))
    return available.div(totals, axis=0).fillna(0.0)


def backtest(
    returns: pd.DataFrame, weights: pd.DataFrame, cost_bps: float = 10.0
) -> pd.DataFrame:
    """Apply prior-period weights and deduct costs from one-way traded notional.

    Turnover = 0.5 * sum(abs(target_weight - previous_target_weight)).
    Initial portfolio deployment is charged from zero holdings.
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if not returns.index.equals(weights.index) or list(returns.columns) != list(weights.columns):
        raise ValueError("returns and weights must have identical axes")

    target = weights.clip(lower=0.0).fillna(0.0)
    total = target.sum(axis=1).replace(0.0, float("nan"))
    target = target.div(total, axis=0).fillna(0.0)
    held = target.shift(1).fillna(0.0)
    missing_held_returns = held.gt(0.0) & returns.isna()
    if missing_held_returns.any().any():
        date, asset = missing_held_returns.stack()[lambda x: x].index[0]
        raise ValueError(
            f"missing return for held asset {asset} at {date}; "
            "supply an explicit terminal-event treatment or repair the price history"
        )

    gross = (held * returns).sum(axis=1)
    turnover = 0.5 * target.sub(target.shift(1).fillna(0.0)).abs().sum(axis=1)
    costs = turnover * cost_bps / 10_000.0
    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": costs,
        "net_return": gross - costs,
    }, index=returns.index)
