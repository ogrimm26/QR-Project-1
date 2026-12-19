"""Out-of-sample persistence hypotheses H28-H30.

The module forecasts the next month's cross-sectional momentum rank IC from
past realised ICs. Forecasts at t use information through t-1 only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from qr_project.hypotheses import _bh_adjust
from qr_project.research import forward_returns


def _rank_ic(signal: pd.Series, target: pd.Series, min_assets: int) -> float:
    pair = pd.concat([signal.rename("signal"), target.rename("target")], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_assets or pair["signal"].nunique() < 2 or pair["target"].nunique() < 2:
        return np.nan
    return float(spearmanr(pair["signal"], pair["target"]).statistic)


def _hac_slope(y: pd.Series, x: pd.Series, min_obs: int, max_lags: int = 6):
    pair = pd.concat([y.rename("y"), x.rename("x")], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_obs or pair["x"].nunique() < 2:
        return np.nan, np.nan, np.nan, len(pair)
    design = sm.add_constant(pair["x"].to_numpy(dtype=float))
    fit = sm.OLS(pair["y"].to_numpy(dtype=float), design).fit(
        cov_type="HAC", cov_kwds={"maxlags": min(max_lags, len(pair) - 1)}
    )
    return float(fit.params[1]), float(fit.tvalues[1]), float(fit.pvalues[1]), int(fit.nobs)


def _hac_mean(series: pd.Series, min_obs: int, max_lags: int = 6):
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(clean) < min_obs:
        return np.nan, np.nan, np.nan, len(clean)
    fit = sm.OLS(clean.to_numpy(), np.ones((len(clean), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": min(max_lags, len(clean) - 1)}
    )
    return float(fit.params[0]), float(fit.tvalues[0]), float(fit.pvalues[0]), int(fit.nobs)


def evaluate_signal_persistence(
    momentum_signal: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    min_assets: int = 5,
    min_train_months: int = 36,
    min_test_months: int = 12,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate IC persistence and strictly walk-forward IC forecast skill.

    H28: current monthly rank IC is positively associated with the prior
         month's realised rank IC (HAC regression).
    H29: current monthly rank IC is positively associated with the trailing
         12-month mean rank IC, calculated strictly through t-1.
    H30: an expanding-window AR(1) forecast beats the expanding historical
         mean benchmark on next-month IC squared error. The loss differential
         is tested with HAC errors; positive OOS R² indicates improvement.

    H28-H30 share one Benjamini-Hochberg correction. H30 forecasts are made
    before observing the target month's forward returns. The supplied signal
    must itself be point-in-time (e.g. the canonical 12-1 momentum signal).
    """
    if momentum_signal.empty or prices.empty:
        raise ValueError("momentum_signal and prices must be non-empty")
    if not momentum_signal.index.equals(prices.index) or not momentum_signal.columns.equals(prices.columns):
        raise ValueError("momentum_signal and prices must have identical axes")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must use a DatetimeIndex")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("monthly dates must be sorted and unique")
    if (prices.dropna() <= 0).any().any():
        raise ValueError("observed prices must be strictly positive")
    if min_assets < 3 or min_train_months < 12 or min_test_months < 5:
        raise ValueError("invalid minimum sample configuration")
    if not 0 < fdr_q <= 1:
        raise ValueError("fdr_q must be in (0, 1]")

    periods = prices.index.to_period("M")
    if periods.has_duplicates or (periods.asi8[1:] - periods.asi8[:-1] != 1).any():
        raise ValueError("prices must contain one consecutive observation per calendar month")

    forward = forward_returns(prices, horizon=1)
    ic = pd.Series(
        [_rank_ic(momentum_signal.loc[d], forward.loc[d], min_assets) for d in prices.index],
        index=prices.index,
        name="momentum_rank_ic_1m",
    )
    lag1 = ic.shift(1).rename("lagged_rank_ic_1m")
    trailing_mean = ic.shift(1).rolling(12, min_periods=12).mean().rename("trailing_12m_mean_rank_ic")

    h28 = _hac_slope(ic, lag1, min_train_months)
    h29 = _hac_slope(ic, trailing_mean, min_train_months)

    forecast = pd.Series(np.nan, index=ic.index, name="ar1_forecast")
    benchmark = pd.Series(np.nan, index=ic.index, name="expanding_mean_forecast")
    for i in range(len(ic)):
        history = ic.iloc[:i]
        observed_history = history.dropna()
        if len(observed_history) < min_train_months:
            continue
        benchmark.iloc[i] = float(observed_history.mean())
        # Preserve calendar gaps: never compress missing IC months into
        # adjacent observations when constructing AR(1) training pairs.
        train = pd.concat(
            [history.rename("y"), history.shift(1).rename("x")], axis=1
        ).dropna()
        if (
            len(train) < min_train_months
            or train["x"].nunique() < 2
            or pd.isna(history.iloc[-1])
        ):
            continue
        design = sm.add_constant(train["x"].to_numpy(dtype=float))
        fit = sm.OLS(train["y"].to_numpy(dtype=float), design).fit()
        forecast.iloc[i] = float(fit.params[0] + fit.params[1] * history.iloc[-1])

    loss_diff = (ic - benchmark).pow(2) - (ic - forecast).pow(2)
    loss_diff.name = "benchmark_minus_ar1_squared_error"
    h30 = _hac_mean(loss_diff, min_test_months)
    paired = pd.concat([ic.rename("actual"), forecast, benchmark], axis=1).dropna()
    benchmark_sse = float((paired["actual"] - paired["expanding_mean_forecast"]).pow(2).sum())
    model_sse = float((paired["actual"] - paired["ar1_forecast"]).pow(2).sum())
    oos_r2 = 1.0 - model_sse / benchmark_sse if benchmark_sse > 0 else np.nan

    rows = [
        ("H28", "Momentum rank IC is positively persistent", *h28, "positive"),
        ("H29", "Trailing 12-month IC predicts current IC", *h29, "positive"),
        ("H30", "Walk-forward AR(1) forecasts beat the expanding-mean benchmark",
         *h30, "positive"),
    ]
    summary_rows = []
    for code, label, effect, t_stat, p_value, observations, mode in rows:
        summary_rows.append({
            "ID": code, "Hypothesis": label, "Effect": effect,
            "HAC t-stat": t_stat, "p-value": p_value,
            "Months": observations, "Test": "Newey-West HAC",
            "_mode": mode,
        })
    q_values = _bh_adjust([row["p-value"] for row in summary_rows])
    for row, q_value in zip(summary_rows, q_values):
        row["q-value"] = q_value
        effect, mode = row["Effect"], row.pop("_mode")
        required = min_test_months if row["ID"] == "H30" else min_train_months
        if row["Months"] < required or not np.isfinite(effect) or not np.isfinite(q_value):
            status = "Insufficient evidence"
        elif q_value < fdr_q and effect > 0:
            status = "Supported"
        else:
            status = "Not supported"
        row["Status"] = status
    summary = pd.DataFrame(summary_rows).set_index("ID")
    summary["OOS R-squared"] = np.nan
    summary.loc["H30", "OOS R-squared"] = oos_r2
    summary = summary[[
        "Hypothesis", "Effect", "HAC t-stat", "p-value", "q-value",
        "Months", "OOS R-squared", "Test", "Status",
    ]]

    diagnostics = pd.concat(
        [ic, lag1, trailing_mean, forecast, benchmark, loss_diff], axis=1
    )
    return summary, diagnostics
