"""Point-in-time market states and exposure overlays for momentum crash risk."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest, top_quantile_weights
from .metrics import performance_summary
from .research import hac_mean_test


def _validate_monthly_panel(panel: pd.DataFrame, name: str) -> None:
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        raise ValueError(f"{name} must be a non-empty DataFrame")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must have a DatetimeIndex")
    if panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be unique and increasing")
    ordinals = panel.index.year.to_numpy() * 12 + panel.index.month.to_numpy()
    if len(ordinals) > 1 and not np.all(np.diff(ordinals) == 1):
        raise ValueError(f"{name} must have a contiguous monthly index")
    if not panel.columns.is_unique:
        raise ValueError(f"{name} columns must be unique")


def build_momentum_risk_states(
    returns: pd.DataFrame,
    *,
    volatility_window: int = 12,
    skewness_window: int = 36,
    min_skewness_observations: int = 24,
) -> pd.DataFrame:
    """Build market drawdown, volatility, skewness, and dispersion states.

    Every state at month t is shifted so it uses returns no later than t-1.
    The market proxy is the equal-weighted mean of the selected universe.
    """
    _validate_monthly_panel(returns, "returns")
    if volatility_window < 3:
        raise ValueError("volatility_window must be >= 3")
    if skewness_window < min_skewness_observations or min_skewness_observations < 12:
        raise ValueError("invalid skewness window or minimum observations")

    market_return = returns.mean(axis=1)
    market_volatility = (
        market_return.rolling(
            volatility_window, min_periods=volatility_window
        ).std(ddof=1).shift(1) * np.sqrt(12.0)
    )
    wealth = (1.0 + market_return).cumprod()
    rolling_peak = wealth.rolling(
        volatility_window, min_periods=volatility_window
    ).max()
    market_drawdown = (wealth / rolling_peak - 1.0).shift(1)
    cross_sectional_dispersion = (
        returns.std(axis=1, ddof=1)
        .rolling(volatility_window, min_periods=volatility_window)
        .mean()
        .shift(1)
    )
    market_skewness = (
        market_return.rolling(
            skewness_window, min_periods=min_skewness_observations
        ).skew().shift(1)
    )
    return pd.DataFrame({
        "market_volatility": market_volatility,
        "market_drawdown": market_drawdown,
        "cross_sectional_dispersion": cross_sectional_dispersion,
        "market_skewness": market_skewness,
    }, index=returns.index)


def build_momentum_risk_scalers(
    states: pd.DataFrame,
    *,
    target_volatility: float = 0.10,
) -> pd.DataFrame:
    """Create predeclared de-risking overlays; no scaler increases leverage."""
    required = {
        "market_volatility", "market_drawdown", "market_skewness",
    }
    missing = required.difference(states.columns)
    if missing:
        raise ValueError(f"risk states missing required columns: {sorted(missing)}")
    if target_volatility <= 0.0:
        raise ValueError("target_volatility must be positive")

    volatility = states["market_volatility"]
    drawdown = states["market_drawdown"]
    negative_skew = (-states["market_skewness"]).clip(lower=0.0)
    volatility_ratio = volatility / target_volatility

    inverse_vol = (target_volatility / volatility).clip(lower=0.25, upper=1.0)
    drawdown_vol = (
        1.0
        / (
            1.0
            + 0.50 * (volatility_ratio - 1.0).clip(lower=0.0)
            + 1.50 * (-drawdown).clip(lower=0.0)
        )
    ).clip(lower=0.25, upper=1.0)
    skew_vol = (
        1.0
        / (
            1.0
            + 0.25 * negative_skew * volatility_ratio.clip(lower=0.0)
        )
    ).clip(lower=0.25, upper=1.0)
    binary_drawdown_vol = pd.Series(
        np.where(
            (volatility > target_volatility) | (drawdown < -0.10),
            0.50,
            1.0,
        ),
        index=states.index,
    ).where(volatility.notna() & drawdown.notna())

    return pd.DataFrame({
        "market_inverse_volatility": inverse_vol,
        "drawdown_volatility": drawdown_vol,
        "negative_skew_volatility": skew_vol,
        "binary_drawdown_volatility": binary_drawdown_vol,
    }, index=states.index)


def _bh_qvalues(p_values: list[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    finite = np.isfinite(values)
    adjusted_input = np.where(finite, values, 1.0)
    order = np.argsort(adjusted_input)
    count = len(values)
    q_values = np.empty(count, dtype=float)
    running = 1.0
    for rank in range(count, 0, -1):
        index = order[rank - 1]
        running = min(running, adjusted_input[index] * count / rank)
        q_values[index] = min(running, 1.0)
    q_values[~finite] = np.nan
    return q_values


def _net_metrics(net_returns: pd.Series) -> dict[str, float]:
    clean = net_returns.replace([np.inf, -np.inf], np.nan).dropna()
    summary = performance_summary(clean) if len(clean) >= 2 else pd.Series(dtype=float)
    tail = float(clean.quantile(0.05)) if len(clean) else np.nan
    cvar = float(clean.loc[clean <= tail].mean()) if len(clean) else np.nan
    return {
        "Net CAGR": float(summary.get("CAGR", np.nan)),
        "Net Sharpe": float(summary.get("Sharpe Ratio", np.nan)),
        "Max drawdown": float(summary.get("Maximum Drawdown", np.nan)),
        "Worst month": float(clean.min()) if len(clean) else np.nan,
        "CVaR 5%": cvar,
        "Months": int(clean.size),
    }


def _conditional_metrics(net_returns: pd.Series) -> dict[str, float]:
    """Summarise an intermittent regime sample without annualising gaps."""
    clean = net_returns.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {
            "Mean monthly net return": np.nan,
            "Monthly volatility": np.nan,
            "Worst month": np.nan,
            "CVaR 5%": np.nan,
            "Months": 0,
        }
    tail = float(clean.quantile(0.05))
    return {
        "Mean monthly net return": float(clean.mean()),
        "Monthly volatility": float(clean.std(ddof=1)),
        "Worst month": float(clean.min()),
        "CVaR 5%": float(clean.loc[clean <= tail].mean()),
        "Months": int(clean.size),
    }


def evaluate_momentum_risk_overlays(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    states: pd.DataFrame,
    *,
    quantile: float = 0.20,
    cost_bps: float = 10.0,
    target_volatility: float = 0.10,
    eligible: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare static momentum with lagged risk overlays on identical dates."""
    _validate_monthly_panel(returns, "returns")
    if not signal.index.equals(returns.index) or not signal.columns.equals(returns.columns):
        raise ValueError("signal and returns must have identical axes")
    if not states.index.equals(returns.index):
        raise ValueError("risk states and returns must share dates")
    if not 0.0 < quantile <= 0.5 or cost_bps < 0.0:
        raise ValueError("invalid portfolio settings")
    if eligible is not None and (
        not eligible.index.equals(signal.index)
        or not eligible.columns.equals(signal.columns)
    ):
        raise ValueError("eligible mask must have the same axes as signal")

    scalers = build_momentum_risk_scalers(
        states, target_volatility=target_volatility
    )
    required_state_columns = [
        "market_volatility", "market_drawdown",
        "cross_sectional_dispersion", "market_skewness",
    ]
    common_dates = states[required_state_columns].notna().all(axis=1)
    base_weights = top_quantile_weights(
        signal, quantile=quantile, eligible=eligible
    ).where(common_dates, axis=0).fillna(0.0)

    strategy_exposures = {
        "Static momentum": pd.Series(1.0, index=signal.index)
    }
    for name in scalers.columns:
        strategy_exposures[name.replace("_", " ").title()] = (
            scalers[name].fillna(0.0)
        )

    active_dates = base_weights.index[base_weights.sum(axis=1) > 0.0]
    if active_dates.empty:
        raise ValueError("no eligible momentum portfolios are available")
    first_formation_position = returns.index.get_loc(active_dates[0])
    if first_formation_position + 1 >= len(returns.index):
        raise ValueError("no holding-period return follows the first active formation")
    sample_start = returns.index[first_formation_position + 1]

    net_returns = {}
    turnover = {}
    rows = []
    baseline_net = None
    for label, exposure in strategy_exposures.items():
        result = backtest(
            returns, base_weights, cost_bps=cost_bps, exposure=exposure
        )
        # Retain zero-return cash months after the first active formation date;
        # dropping them would compress the monthly calendar in performance/HAC.
        net = result["net_return"].loc[sample_start:]
        net_returns[label] = net
        turnover[label] = result["turnover"].loc[sample_start:]
        gross_exposure = (
            base_weights.sum(axis=1).mul(exposure).shift(1).fillna(0.0)
            .loc[sample_start:]
        )
        metrics = _net_metrics(net)
        rows.append({
            "Strategy": label,
            **metrics,
            "Mean one-way turnover": float(turnover[label].mean()),
            "Mean gross exposure": float(gross_exposure.mean()),
        })
        if label == "Static momentum":
            baseline_net = net

    comparison_labels = [label for label in net_returns if label != "Static momentum"]
    p_values = []
    for label in comparison_labels:
        paired = net_returns[label].sub(baseline_net).dropna()
        try:
            inference = hac_mean_test(paired, max_lags=3) if len(paired) >= 5 else {}
        except ValueError:
            inference = {}
        row = next(item for item in rows if item["Strategy"] == label)
        row["Incremental mean net return"] = (
            float(paired.mean()) if len(paired) else np.nan
        )
        row["Incremental HAC t-stat"] = float(inference.get("t_stat", np.nan))
        row["Incremental HAC p-value"] = float(inference.get("p_value", np.nan))
        p_values.append(row["Incremental HAC p-value"])
    q_values = _bh_qvalues(p_values)
    for label, q_value in zip(comparison_labels, q_values):
        next(item for item in rows if item["Strategy"] == label)[
            "Incremental HAC q-value"
        ] = q_value
    rows[0]["Incremental mean net return"] = 0.0
    rows[0]["Incremental HAC t-stat"] = np.nan
    rows[0]["Incremental HAC p-value"] = np.nan
    rows[0]["Incremental HAC q-value"] = np.nan
    summary = pd.DataFrame(rows).set_index("Strategy")

    dispersion = states["cross_sectional_dispersion"]
    past_median = dispersion.expanding(min_periods=24).median().shift(1)
    regime_available = dispersion.notna() & past_median.notna()
    formation_high_dispersion = (dispersion > past_median).where(regime_available)
    # Backtest return at t is earned by weights formed at t-1.
    holding_high_dispersion = formation_high_dispersion.shift(1)
    regime_rows = []
    for regime, mask in (
        ("High dispersion", holding_high_dispersion.eq(True)),
        ("Low dispersion", holding_high_dispersion.eq(False)),
    ):
        sample = baseline_net.reindex(mask.index).where(mask).dropna()
        regime_rows.append({
            "Regime": regime,
            **_conditional_metrics(sample),
            "Mean prior dispersion": float(dispersion.shift(1).where(mask).mean()),
        })
    regimes = pd.DataFrame(regime_rows).set_index("Regime")

    monthly = pd.DataFrame(net_returns).sort_index()
    monthly["high_dispersion"] = holding_high_dispersion.reindex(monthly.index)
    return summary, regimes, monthly
