"""Deep-dive diagnostics for the canonical 12-1 momentum hypothesis.

The signal at formation month t is P[t-2] / P[t-13] - 1. The latest
completed month t-1 is skipped; the target is the return from t to t+1.
Optional size and industry controls must be point-in-time panels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qr_project.backtest import long_short_weights
from qr_project.hypotheses import _hac_mean_irregular


def _validate_panel(prices: pd.DataFrame) -> None:
    if prices.empty or not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must be a non-empty panel with a DatetimeIndex")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("price dates must be sorted and unique")
    if prices.columns.has_duplicates:
        raise ValueError("asset columns must be unique")
    periods = prices.index.to_period("M").asi8
    if len(periods) > 1 and not np.all(np.diff(periods) == 1):
        raise ValueError("prices must have consecutive monthly observations")
    if (prices.notna() & prices.le(0)).any().any():
        raise ValueError("observed prices must be strictly positive")


def build_h01_signal(prices: pd.DataFrame) -> pd.DataFrame:
    """Build conventional 12-1 momentum, excluding the latest completed month."""
    _validate_panel(prices)
    return prices.shift(2).div(prices.shift(13)).sub(1.0)


def _rank_ic(x: pd.Series, y: pd.Series, min_assets: int) -> float:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_assets or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return np.nan
    return float(spearmanr(pair["x"], pair["y"]).statistic)


def _residual_rank_ic(
    signal: pd.Series,
    target: pd.Series,
    controls: pd.DataFrame,
    min_assets: int,
) -> float:
    frame = pd.concat(
        [signal.rename("signal"), target.rename("target"), controls], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < max(min_assets, controls.shape[1] + 5):
        return np.nan
    design = np.column_stack(
        [np.ones(len(frame)), frame[controls.columns].to_numpy(dtype=float)]
    )
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return np.nan
    signal_values = frame["signal"].to_numpy(dtype=float)
    target_values = frame["target"].to_numpy(dtype=float)
    signal_resid = signal_values - design @ np.linalg.lstsq(
        design, signal_values, rcond=None
    )[0]
    target_resid = target_values - design @ np.linalg.lstsq(
        design, target_values, rcond=None
    )[0]
    return _rank_ic(
        pd.Series(signal_resid, index=frame.index),
        pd.Series(target_resid, index=frame.index),
        min_assets,
    )


def _controls_for_date(
    date: pd.Timestamp,
    market_cap: pd.DataFrame | None,
    industries: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    size = pd.DataFrame(index=market_cap.columns) if market_cap is not None else pd.DataFrame()
    industry = pd.DataFrame(index=industries.columns) if industries is not None else pd.DataFrame()
    if market_cap is not None:
        cap = market_cap.loc[date].where(market_cap.loc[date] > 0)
        size = pd.DataFrame({"log_market_cap": np.log(cap)})
    if industries is not None:
        labels = industries.loc[date].astype("object")
        industry = pd.get_dummies(labels, prefix="industry", drop_first=True, dtype=float)
    size_and_industry = pd.concat([size, industry], axis=1)
    return size, industry, size_and_industry


def _block_bootstrap_ci(
    series: pd.Series,
    *,
    block_length: int = 6,
    repetitions: int = 1000,
    seed: int = 73,
) -> tuple[float, float]:
    values = series.to_numpy(dtype=float)
    n = len(values)
    if n < max(12, block_length * 2) or repetitions < 100:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    blocks_needed = int(np.ceil(n / block_length))
    offsets = np.arange(block_length)
    for b in range(repetitions):
        starts = rng.integers(0, n, size=blocks_needed)
        indices = np.concatenate([(start + offsets) % n for start in starts])[:n]
        sample = values[indices]
        estimates[b] = np.nanmean(sample) if np.isfinite(sample).any() else np.nan
    valid = estimates[np.isfinite(estimates)]
    if not len(valid):
        return np.nan, np.nan
    return tuple(np.quantile(valid, [0.025, 0.975]).astype(float))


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
        "turnover": turnover,
        "cost": cost,
        "net_return": gross - cost,
        "long_exposure": weights.clip(lower=0.0).sum(axis=1),
        "short_exposure": -weights.clip(upper=0.0).sum(axis=1),
    }, index=signal.index)


def evaluate_h01_momentum(
    prices: pd.DataFrame,
    *,
    market_cap: pd.DataFrame | None = None,
    industries: pd.DataFrame | None = None,
    min_assets: int = 10,
    quantile: float = 0.20,
    cost_bps: float = 10.0,
    bootstrap_repetitions: int = 1000,
    seed: int = 73,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate 12-1 momentum with neutralisation, monotonicity and costs.

    Returns (summary, monthly_diagnostics, quantile_returns, portfolio).
    market_cap and industries, when supplied, must be point-in-time panels
    indexed and column-aligned exactly like prices.
    """
    _validate_panel(prices)
    if min_assets < 5 or not 0 < quantile <= 0.5 or cost_bps < 0:
        raise ValueError("invalid min_assets, quantile, or cost_bps")
    for name, panel in (("market_cap", market_cap), ("industries", industries)):
        if panel is not None and (
            not panel.index.equals(prices.index)
            or not panel.columns.equals(prices.columns)
        ):
            raise ValueError(f"{name} must have the same axes as prices")

    signal = build_h01_signal(prices)
    forward = prices.shift(-1).div(prices).sub(1.0)
    diagnostics = pd.DataFrame(index=prices.index)
    diagnostics["eligible_assets"] = (
        signal.notna() & forward.notna()
    ).sum(axis=1)
    diagnostics["rank_ic"] = [
        _rank_ic(signal.loc[d], forward.loc[d], min_assets) for d in prices.index
    ]

    if market_cap is not None:
        values = []
        for date in prices.index:
            size, _, _ = _controls_for_date(date, market_cap, None)
            values.append(_residual_rank_ic(
                signal.loc[date], forward.loc[date], size, min_assets
            ))
        diagnostics["size_neutral_rank_ic"] = values
    if industries is not None:
        values = []
        for date in prices.index:
            _, industry, _ = _controls_for_date(date, None, industries)
            values.append(_residual_rank_ic(
                signal.loc[date], forward.loc[date], industry, min_assets
            ))
        diagnostics["industry_neutral_rank_ic"] = values
    if market_cap is not None and industries is not None:
        values = []
        for date in prices.index:
            _, _, controls = _controls_for_date(date, market_cap, industries)
            values.append(_residual_rank_ic(
                signal.loc[date], forward.loc[date], controls, min_assets
            ))
        diagnostics["two_way_neutral_rank_ic"] = values

    # Five equal-count portfolios; Q5-Q1 is the cross-sectional spread.
    from qr_project.research import quantile_portfolio_returns
    quantiles = quantile_portfolio_returns(signal, forward, n_quantiles=5)
    quantiles["Q5_minus_Q1"] = quantiles["Q5"] - quantiles["Q1"]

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
            "p-value": float(test.get("p_value", np.nan)),
            "Months": int(len(clean)),
            "Block-bootstrap 95% low": lo,
            "Block-bootstrap 95% high": hi,
        })

    # A chronological midpoint split is fixed by sample order, not selected
    # after looking at the IC path. These rows are stability diagnostics.
    midpoint = len(diagnostics) // 2
    for label, sample in (
        ("Rank IC First Half", diagnostics["rank_ic"].iloc[:midpoint]),
        ("Rank IC Second Half", diagnostics["rank_ic"].iloc[midpoint:]),
    ):
        clean_sample = sample.dropna()
        sample_test = (
            _hac_mean_irregular(clean_sample)
            if len(clean_sample) >= 5 else pd.Series(dtype=float)
        )
        rows.append({
            "Metric": label,
            "Mean": float(clean_sample.mean()) if len(clean_sample) else np.nan,
            "HAC t-stat": float(sample_test.get("t_stat", np.nan)),
            "p-value": float(sample_test.get("p_value", np.nan)),
            "Months": int(len(clean_sample)),
            "Block-bootstrap 95% low": np.nan,
            "Block-bootstrap 95% high": np.nan,
        })

    spread = quantiles["Q5_minus_Q1"].dropna()
    spread_test = _hac_mean_irregular(spread) if len(spread) >= 5 else pd.Series(dtype=float)
    rows.append({
        "Metric": "Q5 Minus Q1",
        "Mean": float(spread.mean()) if len(spread) else np.nan,
        "HAC t-stat": float(spread_test.get("t_stat", np.nan)),
        "p-value": float(spread_test.get("p_value", np.nan)),
        "Months": int(len(spread)),
        "Block-bootstrap 95% low": np.nan,
        "Block-bootstrap 95% high": np.nan,
    })
    net = portfolio["net_return"].dropna()
    net_test = _hac_mean_irregular(net) if len(net) >= 5 else pd.Series(dtype=float)
    rows.append({
        "Metric": "Long Short Net Return",
        "Mean": float(net.mean()) if len(net) else np.nan,
        "HAC t-stat": float(net_test.get("t_stat", np.nan)),
        "p-value": float(net_test.get("p_value", np.nan)),
        "Months": int(len(net)),
        "Block-bootstrap 95% low": np.nan,
        "Block-bootstrap 95% high": np.nan,
    })
    summary = pd.DataFrame(rows).set_index("Metric")
    summary.attrs["signal_definition"] = "P[t-2] / P[t-13] - 1"
    summary.attrs["target_definition"] = "P[t+1] / P[t] - 1"
    summary.attrs["cost_bps"] = cost_bps
    summary.attrs["quantile"] = quantile
    return summary, diagnostics, quantiles, portfolio
