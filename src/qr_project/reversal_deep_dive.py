"""Deep-dive evaluation of H02 short-term reversal.

At formation month t, the primary signal is the negative return from t-1
month-end to t month-end. It predicts the return from t to t+1. Optional
daily prices separate the final five trading sessions from the earlier part
of the formation month; this is a diagnostic for microstructure contamination,
not a definitive bid-ask-bounce identification strategy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qr_project.backtest import long_short_weights
from qr_project.hypotheses import _hac_mean_irregular
from qr_project.momentum_deep_dive import (
    _block_bootstrap_ci,
    _rank_ic,
    _residual_rank_ic,
    _controls_for_date,
    _validate_panel,
)
from qr_project.research import quantile_portfolio_returns


def build_h02_signal(prices: pd.DataFrame) -> pd.DataFrame:
    """Return negative latest-completed-month simple returns at each formation month."""
    _validate_panel(prices)
    return -(prices.div(prices.shift(1)).sub(1.0))


def _validate_optional_panel(
    name: str, panel: pd.DataFrame | None, prices: pd.DataFrame
) -> None:
    if panel is None:
        return
    if not panel.index.equals(prices.index) or not panel.columns.equals(prices.columns):
        raise ValueError(f"{name} must have the same axes as prices")


def _daily_reversal_components(
    daily_prices: pd.DataFrame, formation_dates: pd.DatetimeIndex,
    assets: pd.Index,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the formation-month reversal into earlier and final-five-day returns."""
    if daily_prices.empty or not isinstance(daily_prices.index, pd.DatetimeIndex):
        raise ValueError("daily_prices must be a non-empty panel with a DatetimeIndex")
    if not daily_prices.index.is_monotonic_increasing or daily_prices.index.has_duplicates:
        raise ValueError("daily price dates must be sorted and unique")
    if not daily_prices.columns.equals(assets):
        raise ValueError("daily_prices must have the same asset columns as prices")
    if (daily_prices.notna() & daily_prices.le(0)).any().any():
        raise ValueError("observed daily prices must be strictly positive")

    daily = daily_prices.copy()
    daily_periods = daily.index.to_period("M")
    by_period = {period: daily.loc[daily_periods == period] for period in daily_periods.unique()}
    pre_final_week = pd.DataFrame(np.nan, index=formation_dates, columns=assets)
    final_week = pd.DataFrame(np.nan, index=formation_dates, columns=assets)

    for date in formation_dates:
        prior_period = date.to_period("M")
        base_period = date.to_period("M") - 1
        formation_month = by_period.get(prior_period)
        previous_month = by_period.get(base_period)
        if (
            formation_month is None or previous_month is None
            or len(formation_month) < 6 or previous_month.empty
        ):
            continue
        base_close = previous_month.iloc[-1]
        pre_final_close = formation_month.iloc[-6]
        month_close = formation_month.iloc[-1]
        pre_final_week.loc[date] = -(pre_final_close.div(base_close).sub(1.0))
        final_week.loc[date] = -(month_close.div(pre_final_close).sub(1.0))
    return pre_final_week, final_week


def _monthly_midquote_panel(
    daily_midquotes: pd.DataFrame,
    formation_dates: pd.DatetimeIndex,
    assets: pd.Index,
) -> pd.DataFrame:
    """Aggregate daily closing midquotes to month-end formation observations."""
    if daily_midquotes.empty or not isinstance(daily_midquotes.index, pd.DatetimeIndex):
        raise ValueError("daily_midquotes must be a non-empty panel with a DatetimeIndex")
    if not daily_midquotes.index.is_monotonic_increasing or daily_midquotes.index.has_duplicates:
        raise ValueError("daily midquote dates must be sorted and unique")
    if not daily_midquotes.columns.equals(assets):
        raise ValueError("daily_midquotes must have the same asset columns as prices")
    if (daily_midquotes.notna() & daily_midquotes.le(0)).any().any():
        raise ValueError("observed daily midquotes must be strictly positive")

    periods = daily_midquotes.index.to_period("M")
    monthly = daily_midquotes.groupby(periods).last()
    last_dates = pd.Series(
        daily_midquotes.index, index=periods
    ).groupby(level=0).last()
    formation_periods = formation_dates.to_period("M")
    for i, period in enumerate(formation_periods):
        if period in last_dates.index and last_dates.loc[period] > formation_dates[i]:
            raise ValueError(
                "formation date precedes daily midquote observations in that month"
            )
    aligned = monthly.reindex(formation_periods)
    aligned.index = formation_dates
    return aligned


def _portfolio_diagnostics(
    signal: pd.DataFrame,
    forward: pd.DataFrame,
    *,
    quantile: float,
    cost_bps: float,
) -> pd.DataFrame:
    eligible_signal = signal.where(forward.notna())
    weights = long_short_weights(
        eligible_signal, quantile=quantile, gross_exposure=2.0
    )
    previous = weights.shift(1).fillna(0.0)
    turnover = 0.5 * weights.sub(previous).abs().sum(axis=1)
    gross = (weights * forward).sum(axis=1, min_count=1)
    active = weights.abs().sum(axis=1) > 0
    gross = gross.where(active)
    cost = (turnover * cost_bps / 10_000.0).where(active)
    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover.where(active),
        "cost": cost,
        "net_return": gross - cost,
        "long_exposure": weights.clip(lower=0.0).sum(axis=1).where(active),
        "short_exposure": -weights.clip(upper=0.0).sum(axis=1).where(active),
    }, index=signal.index)


def evaluate_h02_reversal(
    prices: pd.DataFrame,
    *,
    market_cap: pd.DataFrame | None = None,
    industries: pd.DataFrame | None = None,
    dollar_volume: pd.DataFrame | None = None,
    daily_prices: pd.DataFrame | None = None,
    daily_midquotes: pd.DataFrame | None = None,
    daily_midquotes: pd.DataFrame | None = None,
    min_assets: int = 10,
    quantile: float = 0.20,
    cost_bps: float = 10.0,
    bootstrap_repetitions: int = 1000,
    seed: int = 73,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate H02 with predeclared primary test and mechanism diagnostics.

    Primary inference is the mean monthly rank IC of negative latest-completed-month
    returns. Other rows are sensitivity diagnostics and are not separate
    confirmatory discoveries. Liquidity and control panels must be point-in-time.
    """
    _validate_panel(prices)
    if min_assets < 5 or not 0 < quantile <= 0.5 or cost_bps < 0:
        raise ValueError("invalid min_assets, quantile, or cost_bps")
    for name, panel in (
        ("market_cap", market_cap),
        ("industries", industries),
        ("dollar_volume", dollar_volume),
    ):
        _validate_optional_panel(name, panel, prices)

    signal = build_h02_signal(prices)
    forward = prices.shift(-1).div(prices).sub(1.0)
    diagnostics = pd.DataFrame(index=prices.index)
    diagnostics["eligible_assets"] = (signal.notna() & forward.notna()).sum(axis=1)
    diagnostics["rank_ic"] = [
        _rank_ic(signal.loc[d], forward.loc[d], min_assets) for d in prices.index
    ]

    # Winsorise only the cross-sectional signal, preserving date-by-date ranks
    # except where extreme observations would otherwise dominate tie structure.
    winsor = signal.copy()
    for date in signal.index:
        row = signal.loc[date]
        valid = row.dropna()
        if len(valid) >= min_assets:
            lo, hi = valid.quantile([0.01, 0.99])
            winsor.loc[date] = row.clip(lower=lo, upper=hi)
    diagnostics["winsorized_rank_ic"] = [
        _rank_ic(winsor.loc[d], forward.loc[d], min_assets) for d in prices.index
    ]

    # A one-month-stale signal is a timing diagnostic, not the primary test.
    stale_signal = -(prices.shift(1).div(prices.shift(2)).sub(1.0))
    diagnostics["one_month_stale_rank_ic"] = [
        _rank_ic(stale_signal.loc[d], forward.loc[d], min_assets)
        for d in prices.index
    ]

    if market_cap is not None:
        diagnostics["size_neutral_rank_ic"] = [
            _residual_rank_ic(
                signal.loc[d], forward.loc[d],
                _controls_for_date(d, market_cap, None)[0], min_assets,
            ) for d in prices.index
        ]
    if industries is not None:
        diagnostics["industry_neutral_rank_ic"] = [
            _residual_rank_ic(
                signal.loc[d], forward.loc[d],
                _controls_for_date(d, None, industries)[1], min_assets,
            ) for d in prices.index
        ]
    if market_cap is not None and industries is not None:
        diagnostics["two_way_neutral_rank_ic"] = [
            _residual_rank_ic(
                signal.loc[d], forward.loc[d],
                _controls_for_date(d, market_cap, industries)[2], min_assets,
            ) for d in prices.index
        ]

    if dollar_volume is not None:
        # Use a trailing three-month average through t-1. This is an ex-ante
        # liquidity state and avoids conditioning on volume generated by the
        # same formation-month return whose reversal is being tested.
        formation_month_volume = dollar_volume.shift(1).rolling(
            3, min_periods=3
        ).mean()
        low_values, high_values = [], []
        for date in prices.index:
            volume = formation_month_volume.loc[date].replace([np.inf, -np.inf], np.nan).dropna()
            if len(volume) < 3 * min_assets:
                low_values.append(np.nan)
                high_values.append(np.nan)
                continue
            ranks = volume.rank(method="first")
            buckets = pd.qcut(ranks, 3, labels=False)
            low_assets = buckets.index[buckets == 0]
            high_assets = buckets.index[buckets == 2]
            low_values.append(_rank_ic(
                signal.loc[date, low_assets], forward.loc[date, low_assets], min_assets
            ))
            high_values.append(_rank_ic(
                signal.loc[date, high_assets], forward.loc[date, high_assets], min_assets
            ))
        diagnostics["low_liquidity_rank_ic"] = low_values
        diagnostics["high_liquidity_rank_ic"] = high_values

    if daily_midquotes is not None:
        midquote_monthly = _monthly_midquote_panel(
            daily_midquotes, prices.index, prices.columns
        )
        midquote_signal = -(midquote_monthly.div(midquote_monthly.shift(1)).sub(1.0))
        midquote_forward = midquote_monthly.shift(-1).div(midquote_monthly).sub(1.0)
        diagnostics["midquote_rank_ic"] = [
            _rank_ic(midquote_signal.loc[d], midquote_forward.loc[d], min_assets)
            for d in prices.index
        ]

    if daily_prices is not None:
        if not daily_prices.index.is_monotonic_increasing or daily_prices.index.has_duplicates:
            raise ValueError("daily price dates must be sorted and unique")
        if not daily_prices.columns.equals(prices.columns):
            raise ValueError("daily_prices must have the same asset columns as prices")
        daily_periods = daily_prices.index.to_period("M")
        daily_monthly_close = daily_prices.groupby(daily_periods).last()
        daily_last_dates = pd.Series(
            daily_prices.index, index=daily_periods
        ).groupby(level=0).last()
        monthly_by_period = prices.copy()
        monthly_dates = monthly_by_period.index.copy()
        monthly_by_period.index = monthly_by_period.index.to_period("M")
        common_periods = monthly_by_period.index.intersection(daily_monthly_close.index)
        for period in common_periods:
            if daily_last_dates.loc[period] > monthly_dates[
                monthly_by_period.index.get_loc(period)
            ]:
                raise ValueError(
                    "monthly formation date precedes daily observations in that month"
                )
        left = monthly_by_period.loc[common_periods].to_numpy(dtype=float)
        right = daily_monthly_close.loc[common_periods].to_numpy(dtype=float)
        if not np.isclose(left, right, rtol=1e-4, atol=1e-8, equal_nan=True).all():
            raise ValueError(
                "daily_prices month-end closes must match monthly prices; "
                "check adjusted-price basis and corporate-action handling"
            )
        pre_final_week, final_week = _daily_reversal_components(
            daily_prices, prices.index, prices.columns
        )
        diagnostics["pre_final_5d_rank_ic"] = [
            _rank_ic(pre_final_week.loc[d], forward.loc[d], min_assets)
            for d in prices.index
        ]
        diagnostics["final_5d_rank_ic"] = [
            _rank_ic(final_week.loc[d], forward.loc[d], min_assets)
            for d in prices.index
        ]

    quantiles = quantile_portfolio_returns(signal, forward, n_quantiles=5)
    portfolio = _portfolio_diagnostics(
        signal, forward, quantile=quantile, cost_bps=cost_bps
    )

    rows = []
    for column in [c for c in diagnostics if c.endswith("rank_ic")]:
        clean = diagnostics[column].dropna()
        test = _hac_mean_irregular(clean) if len(clean) >= 5 else pd.Series(dtype=float)
        lo, hi = _block_bootstrap_ci(
            diagnostics[column], repetitions=bootstrap_repetitions, seed=seed
        )
        rows.append({
            "Metric": column.replace("_", " ").title(),
            "Mean": float(clean.mean()) if len(clean) else np.nan,
            "HAC t-stat": float(test.get("t_stat", np.nan)),
            "Nominal p-value": float(test.get("p_value", np.nan)),
            "Months": int(len(clean)),
            "Block-bootstrap 95% low": lo,
            "Block-bootstrap 95% high": hi,
            "Role": "Primary" if column == "rank_ic" else "Diagnostic",
        })

    spread = quantiles["Long-Short"].dropna()
    spread_test = _hac_mean_irregular(spread) if len(spread) >= 5 else pd.Series(dtype=float)
    rows.append({
        "Metric": "Q5 Minus Q1",
        "Mean": float(spread.mean()) if len(spread) else np.nan,
        "HAC t-stat": float(spread_test.get("t_stat", np.nan)),
        "Nominal p-value": float(spread_test.get("p_value", np.nan)),
        "Months": int(len(spread)),
        "Block-bootstrap 95% low": np.nan,
        "Block-bootstrap 95% high": np.nan,
        "Role": "Portfolio diagnostic",
    })
    net = portfolio["net_return"].dropna()
    net_test = _hac_mean_irregular(net) if len(net) >= 5 else pd.Series(dtype=float)
    rows.append({
        "Metric": "Long Short Net Return",
        "Mean": float(net.mean()) if len(net) else np.nan,
        "HAC t-stat": float(net_test.get("t_stat", np.nan)),
        "Nominal p-value": float(net_test.get("p_value", np.nan)),
        "Months": int(len(net)),
        "Block-bootstrap 95% low": np.nan,
        "Block-bootstrap 95% high": np.nan,
        "Role": "Portfolio diagnostic",
    })

    summary = pd.DataFrame(rows).set_index("Metric")
    summary.attrs["primary_test"] = "Mean monthly Spearman rank IC of negative latest-completed-month return"
    summary.attrs["signal_definition"] = "-(P[t] / P[t-1] - 1)"
    summary.attrs["target_definition"] = "P[t+1] / P[t] - 1"
    summary.attrs["cost_bps"] = cost_bps
    summary.attrs["quantile"] = quantile
    return summary, diagnostics, quantiles, portfolio
