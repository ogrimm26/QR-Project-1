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
        valid = row.replace([float("inf"), float("-inf")], float("nan")).dropna()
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
    available = pd.DataFrame(
        np.isfinite(returns.to_numpy(dtype=float)),
        index=returns.index, columns=returns.columns,
    )
    if eligible is not None:
        available &= eligible.fillna(False).astype(bool)
    available = available.astype(float)
    totals = available.sum(axis=1).replace(0, float("nan"))
    return available.div(totals, axis=0).fillna(0.0)


def _drift_aware_turnover(
    target: pd.DataFrame,
    held: pd.DataFrame,
    returns: pd.DataFrame,
    gross_return: pd.Series,
    cost_bps: float,
    *,
    include_cash: bool,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute turnover recursively using post-cost, marked-to-market NAV."""
    formation_turnover = pd.Series(0.0, index=target.index)
    turnover = pd.Series(0.0, index=target.index)
    costs = pd.Series(0.0, index=target.index)
    net_return = pd.Series(0.0, index=target.index)

    for position, date in enumerate(target.index):
        if position:
            turnover.iloc[position] = formation_turnover.iloc[position - 1]
        costs.iloc[position] = turnover.iloc[position] * cost_bps / 10_000.0
        net_return.iloc[position] = gross_return.iloc[position] - costs.iloc[position]
        nav = 1.0 + net_return.iloc[position]
        if nav <= 0.0:
            raise ValueError(f"portfolio NAV is non-positive at {date}")

        held_row = held.iloc[position]
        asset_growth = (
            1.0 + returns.iloc[position].where(held_row.ne(0.0), 0.0).fillna(0.0)
        )
        drifted = held_row.mul(asset_growth).div(nav)
        risky_turnover = target.iloc[position].sub(drifted).abs().sum()
        if include_cash:
            target_cash = 1.0 - target.iloc[position].sum()
            drifted_cash = 1.0 - drifted.sum()
            risky_turnover += abs(target_cash - drifted_cash)
        formation_turnover.iloc[position] = 0.5 * risky_turnover

    return turnover, costs, net_return


def backtest(
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = 10.0,
    *,
    exposure: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply prior-period weights and deduct costs from one-way traded notional.

    Gross returns use prior-period target weights. Formation turnover is
    shifted one period so rebalance costs are charged alongside the returns
    earned by the newly formed holdings. Initial deployment is charged in
    the first holding period, not before those holdings earn returns.

    Optional exposure scales normalized long-only weights between zero and
    one; residual capital is held as cash and included in turnover.

    Turnover is measured against post-return, drifted holdings, rather than
    the previous target weights. Drift is scaled by post-cost NAV, so each
    period's trading cost affects the next rebalance. Long-only turnover
    includes the cash leg; a non-positive post-cost NAV is rejected.
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if not returns.index.equals(weights.index) or list(returns.columns) != list(weights.columns):
        raise ValueError("returns and weights must have identical axes")

    if np.isinf(weights.to_numpy(dtype=float)).any():
        raise ValueError("weights must not contain infinite values")
    target = weights.clip(lower=0.0).fillna(0.0)
    total = target.sum(axis=1).replace(0.0, float("nan"))
    target = target.div(total, axis=0).fillna(0.0)
    if exposure is None:
        target_exposure = pd.Series(1.0, index=weights.index)
    else:
        if not exposure.index.equals(weights.index):
            raise ValueError("exposure must have the same index as weights")
        target_exposure = exposure.replace([np.inf, -np.inf], np.nan)
        if target_exposure.isna().any() or (
            (target_exposure < 0.0) | (target_exposure > 1.0)
        ).any():
            raise ValueError("exposure must be finite and lie in [0, 1]")
    target = target.mul(target_exposure, axis=0)
    held = target.shift(1).fillna(0.0)
    missing_held_returns = held.gt(0.0) & ~np.isfinite(returns)
    if missing_held_returns.any().any():
        date, asset = missing_held_returns.stack()[lambda x: x].index[0]
        raise ValueError(
            f"missing return for held asset {asset} at {date}; "
            "supply an explicit terminal-event treatment or repair the price history"
        )

    gross = (held * returns).sum(axis=1)
    turnover, costs, net_return = _drift_aware_turnover(
        target, held, returns, gross, cost_bps, include_cash=True
    )
    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": costs,
        "net_return": net_return,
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
    this one-way turnover measure. Drift is scaled by post-cost NAV, and
    non-positive NAV or missing/non-finite held returns raise an error.
    Cash financing, borrow fees, margin and short-sale proceeds are not
    separately modelled; turnover is measured on signed risky positions.
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if not returns.index.equals(weights.index) or list(returns.columns) != list(weights.columns):
        raise ValueError("returns and weights must have identical axes")

    if np.isinf(weights.to_numpy(dtype=float)).any():
        raise ValueError("weights must not contain infinite values")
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
    turnover, costs, net_return = _drift_aware_turnover(
        target, held, returns, gross, cost_bps, include_cash=False
    )
    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": costs,
        "net_return": net_return,
        "long_exposure": held.clip(lower=0.0).sum(axis=1),
        "short_exposure": -held.clip(upper=0.0).sum(axis=1),
        "net_exposure": held.sum(axis=1),
        "gross_exposure": held.abs().sum(axis=1),
    }, index=returns.index)


def backtest_forward_aligned_long_short(
    forward_returns: pd.DataFrame,
    formation_weights: pd.DataFrame,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Backtest weights and forward labels sharing the same formation dates.

    Unlike :func:`backtest_long_short`, which applies prior-row holdings to
    contemporaneous realised returns, this function applies the weights at
    date t directly to the forward return labelled t (the return from t to
    t+1). Turnover and costs are charged at that same formation date. This
    alignment is required for cross-sectional prediction/ablation studies
    whose target panel is already forward shifted.
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if not forward_returns.index.equals(formation_weights.index) or not forward_returns.columns.equals(
        formation_weights.columns
    ):
        raise ValueError("forward_returns and formation_weights must have identical axes")
    if np.isinf(formation_weights.to_numpy(dtype=float)).any():
        raise ValueError("weights must not contain infinite values")

    target = formation_weights.fillna(0.0).astype(float)
    missing = target.ne(0.0) & ~np.isfinite(forward_returns)
    if missing.any().any():
        date, asset = missing.stack()[lambda x: x].index[0]
        raise ValueError(
            f"missing forward return for held asset {asset} at {date}"
        )

    gross = (target * forward_returns.fillna(0.0)).sum(axis=1)
    turnover = pd.Series(0.0, index=target.index)
    costs = pd.Series(0.0, index=target.index)
    net = pd.Series(0.0, index=target.index)
    drifted_previous = pd.Series(0.0, index=target.columns)

    for position, date in enumerate(target.index):
        if position == 0:
            turnover.iloc[position] = 0.5 * float(target.iloc[position].abs().sum())
        else:
            turnover.iloc[position] = 0.5 * float(
                target.iloc[position].sub(drifted_previous).abs().sum()
            )
        costs.iloc[position] = turnover.iloc[position] * cost_bps / 10_000.0
        net.iloc[position] = gross.iloc[position] - costs.iloc[position]
        nav = 1.0 + net.iloc[position]
        if nav <= 0.0:
            raise ValueError(f"portfolio NAV is non-positive at {date}")
        asset_growth = 1.0 + forward_returns.iloc[position].where(
            target.iloc[position].ne(0.0), 0.0
        ).fillna(0.0)
        drifted_previous = target.iloc[position].mul(asset_growth).div(nav)

    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": costs,
        "net_return": net,
        "long_exposure": target.clip(lower=0.0).sum(axis=1),
        "short_exposure": -target.clip(upper=0.0).sum(axis=1),
        "net_exposure": target.sum(axis=1),
        "gross_exposure": target.abs().sum(axis=1),
    }, index=target.index)
