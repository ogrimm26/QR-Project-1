"""Portfolio construction and cost-aware monthly backtest."""

import numpy as np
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



def _drifted_weights(
    held: pd.DataFrame, returns: pd.DataFrame, gross_return: pd.Series
) -> pd.DataFrame:
    """Mark held risky positions to market and express them as post-return NAV weights.

    Unheld assets may have missing returns; their contribution is zero. A
    portfolio with non-positive post-return NAV cannot be rebalanced in this
    simple fully-funded accounting convention and is rejected.
    """
    nav = 1.0 + gross_return
    if (nav <= 0.0).any():
        date = nav.index[nav.le(0.0)][0]
        raise ValueError(f"portfolio NAV is non-positive at {date}")
    asset_growth = 1.0 + returns.where(held.ne(0.0), 0.0).fillna(0.0)
    return held.mul(asset_growth).div(nav, axis=0)


def backtest(
    returns: pd.DataFrame, weights: pd.DataFrame, cost_bps: float = 10.0
) -> pd.DataFrame:
    """Apply prior-period weights and deduct costs from one-way traded notional.

    Gross returns use prior-period target weights. Formation turnover is
    shifted one period so rebalance costs are charged alongside the returns
    earned by the newly formed holdings. Initial deployment is charged in
    the first holding period, not before those holdings earn returns.

    Turnover is measured against post-return, drifted holdings, rather than
    the previous target weights. The rebalance cost is shifted to the next
    row so it is charged alongside the newly formed portfolio's return.
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if not returns.index.equals(weights.index) or list(returns.columns) != list(weights.columns):
        raise ValueError("returns and weights must have identical axes")

    target = weights.clip(lower=0.0).fillna(0.0)
    total = target.sum(axis=1).replace(0.0, float("nan"))
    target = target.div(total, axis=0).fillna(0.0)
    held = target.shift(1).fillna(0.0)
    missing_held_returns = held.gt(0.0) & ~np.isfinite(returns)
    if missing_held_returns.any().any():
        date, asset = missing_held_returns.stack()[lambda x: x].index[0]
        raise ValueError(
            f"missing return for held asset {asset} at {date}; "
            "supply an explicit terminal-event treatment or repair the price history"
        )

    gross = (held * returns).sum(axis=1)
    drifted = _drifted_weights(held, returns, gross)
    target_cash = 1.0 - target.sum(axis=1)
    drifted_cash = 1.0 - drifted.sum(axis=1)
    formation_turnover = 0.5 * (
        target.sub(drifted).abs().sum(axis=1)
        + target_cash.sub(drifted_cash).abs()
    )
    turnover = formation_turnover.shift(1).fillna(0.0)
    costs = turnover * cost_bps / 10_000.0
    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": costs,
        "net_return": gross - costs,
    }, index=returns.index)



def long_short_weights(
    signal: pd.DataFrame,
    quantile: float = 0.20,
    eligible: pd.DataFrame | None = None,
    gross_exposure: float = 2.0,
) -> pd.DataFrame:
    """Form a dollar-neutral, equal-weighted top-minus-bottom portfolio.

    Gross exposure is split equally between the long and short sleeves. The
    default 2.0 therefore means +100% long and -100% short. Turnover is
    measured against post-return, drifted holdings. Assets with missing
    signals or false eligibility are excluded; ties are resolved by column
    order for reproducibility. Dates with too few assets remain uninvested.
    """
    if not 0 < quantile <= 0.5:
        raise ValueError("quantile must lie in (0, 0.5]")
    if gross_exposure <= 0:
        raise ValueError("gross_exposure must be positive")
    if eligible is not None and (
        not eligible.index.equals(signal.index)
        or not eligible.columns.equals(signal.columns)
    ):
        raise ValueError("eligible must have the same axes as signal")

    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    sleeve_exposure = gross_exposure / 2.0
    for date, row in signal.iterrows():
        valid = row.replace([float("inf"), float("-inf")], float("nan")).dropna()
        if eligible is not None:
            valid = valid.loc[eligible.loc[date].fillna(False).astype(bool)]
        count = max(1, int(len(valid) * quantile))
        if len(valid) < 2 * count:
            continue
        ordered = valid.sort_values(kind="mergesort")
        short_names = ordered.index[:count]
        long_names = ordered.index[-count:]
        weights.loc[date, long_names] = sleeve_exposure / count
        weights.loc[date, short_names] = -sleeve_exposure / count
    return weights


def backtest_long_short(
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Backtest signed weights using prior-formation holdings and trading costs.

    Weights are not clipped or renormalised: callers control gross exposure.
    Turnover is half the L1 change from post-return, drifted holdings to the
    next target, including initial deployment from cash. Costs are charged on
    this one-way turnover measure. Missing or non-finite returns on held
    positions raise an error.
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if not returns.index.equals(weights.index) or list(returns.columns) != list(weights.columns):
        raise ValueError("returns and weights must have identical axes")

    target = weights.fillna(0.0).astype(float)
    held = target.shift(1).fillna(0.0)
    missing_held_returns = held.ne(0.0) & ~np.isfinite(returns)
    if missing_held_returns.any().any():
        date, asset = missing_held_returns.stack()[lambda x: x].index[0]
        raise ValueError(
            f"missing return for held asset {asset} at {date}; "
            "supply an explicit terminal-event treatment or repair the price history"
        )

    gross = (held * returns).sum(axis=1)
    drifted = _drifted_weights(held, returns, gross)
    formation_turnover = 0.5 * target.sub(drifted).abs().sum(axis=1)
    # Formation at t determines holdings over t -> t+1, so charge the
    # rebalance cost in the same period as the newly formed holdings' return.
    turnover = formation_turnover.shift(1).fillna(0.0)
    costs = turnover * cost_bps / 10_000.0
    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": costs,
        "net_return": gross - costs,
        "long_exposure": held.clip(lower=0.0).sum(axis=1),
        "short_exposure": -held.clip(upper=0.0).sum(axis=1),
        "net_exposure": held.sum(axis=1),
        "gross_exposure": held.abs().sum(axis=1),
    }, index=returns.index)
