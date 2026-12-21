"""Temporal stability hypotheses H22-H24.

The module evaluates momentum rank-IC persistence, a predeclared midpoint
structural-break diagnostic, and forward-horizon sensitivity. These are
predictive diagnostics, not causal identification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t

from qr_project.hypotheses import _bh_adjust
from qr_project.research import forward_returns, hac_mean_test


def _rank_ic(signal: pd.Series, target: pd.Series, min_assets: int) -> float:
    pair = pd.concat(
        [signal.rename("signal"), target.rename("target")], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_assets or pair["signal"].nunique() < 2 or pair["target"].nunique() < 2:
        return np.nan
    return float(spearmanr(pair["signal"], pair["target"]).statistic)


def _monthly_ordinals(index: pd.Index) -> np.ndarray:
    dates = pd.DatetimeIndex(index)
    return dates.year.to_numpy() * 12 + dates.month.to_numpy()


def _hac_regression(
    dependent: pd.Series,
    regressor: pd.Series,
    *,
    min_months: int,
    max_lags: int,
) -> pd.Series:
    """OLS slope with Newey-West errors matched by calendar-month distance."""
    pair = pd.concat(
        [dependent.rename("y"), regressor.rename("x")], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_months or pair["x"].nunique() < 2:
        return pd.Series({
            "effect": np.nan, "t_stat": np.nan, "p_value": np.nan,
            "observations": len(pair), "hac_lags": np.nan,
        })
    if not isinstance(pair.index, pd.DatetimeIndex):
        raise ValueError("HAC regression requires a DatetimeIndex")

    ordinals = _monthly_ordinals(pair.index)
    calendar_span = int(ordinals[-1] - ordinals[0] + 1)
    if max_lags < 0 or max_lags >= calendar_span:
        raise ValueError("max_lags must be non-negative and smaller than calendar span")

    x = pair["x"].to_numpy(dtype=float)
    y = pair["y"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(pair)), x])
    if np.linalg.matrix_rank(design) < 2:
        return pd.Series({
            "effect": np.nan, "t_stat": np.nan, "p_value": np.nan,
            "observations": len(pair), "hac_lags": int(max_lags),
        })

    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ coefficients
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    period_to_position = {
        int(period): position for position, period in enumerate(ordinals)
    }
    for lag in range(1, max_lags + 1):
        pairs = [
            (position, period_to_position[int(period + lag)])
            for position, period in enumerate(ordinals)
            if int(period + lag) in period_to_position
        ]
        if not pairs:
            continue
        left, right = np.asarray(pairs, dtype=int).T
        cross = scores[left].T @ scores[right]
        weight = 1.0 - lag / (max_lags + 1.0)
        meat += weight * (cross + cross.T)

    bread = np.linalg.pinv(design.T @ design)
    covariance = bread @ meat @ bread
    degrees_of_freedom = len(pair) - design.shape[1]
    if degrees_of_freedom > 0:
        covariance *= len(pair) / degrees_of_freedom
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    slope_se = float(standard_errors[1])
    slope_t = (
        float(coefficients[1] / slope_se) if slope_se > 0.0 else np.nan
    )
    p_value = (
        float(2.0 * student_t.sf(abs(slope_t), df=degrees_of_freedom))
        if np.isfinite(slope_t) and degrees_of_freedom > 0 else np.nan
    )
    return pd.Series({
        "effect": float(coefficients[1]),
        "t_stat": slope_t,
        "p_value": p_value,
        "observations": len(pair),
        "hac_lags": int(max_lags),
    })


def _hac_mean(
    series: pd.Series,
    *,
    min_months: int,
    max_lags: int,
) -> pd.Series:
    """Test a mean without compressing gaps in the monthly calendar."""
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if not isinstance(clean.index, pd.DatetimeIndex):
        raise ValueError("HAC mean test requires a DatetimeIndex")
    if len(clean) < min_months:
        return pd.Series({
            "effect": np.nan, "t_stat": np.nan, "p_value": np.nan,
            "observations": len(clean), "hac_lags": np.nan,
        })
    inference = hac_mean_test(clean, max_lags=max_lags)
    return pd.Series({
        "effect": float(inference["mean"]),
        "t_stat": float(inference["t_stat"]),
        "p_value": float(inference["p_value"]),
        "observations": int(inference["observations"]),
        "hac_lags": int(inference["hac_lags"]),
    })


def evaluate_temporal_stability(
    momentum_signal: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 3, 6),
    min_months: int = 24,
    min_assets: int = 5,
    rolling_window: int = 36,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate H22-H24 and return a five-row summary and monthly diagnostics.

    H22 tests the linear trend in monthly one-month momentum rank IC, with time
    measured in years and HAC errors.
    H23 tests for a mean IC shift at the sample midpoint using a two-sided
    HAC regression. The split is fixed before observing results.
    H24 tests mean momentum rank IC for 1-, 3-, and 6-month forward returns.
    Multi-month returns overlap, so HAC lag length is at least horizon - 1.

    BH correction covers all five predeclared tests. Missing/short samples
    remain insufficient; no synthetic values are substituted.
    """
    if momentum_signal.empty or prices.empty:
        raise ValueError("momentum_signal and prices must be non-empty")
    if not momentum_signal.index.equals(prices.index) or not momentum_signal.columns.equals(prices.columns):
        raise ValueError("momentum_signal and prices must have identical axes")
    if not isinstance(momentum_signal.index, pd.DatetimeIndex):
        raise ValueError("monthly index must be a DatetimeIndex")
    dates = momentum_signal.index
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("monthly index must be unique and increasing")
    ordinals = _monthly_ordinals(dates)
    if len(ordinals) > 1 and not np.all(np.diff(ordinals) == 1):
        raise ValueError("monthly index must be contiguous for row-shift forward returns")
    if min_months < 12 or min_assets < 3 or rolling_window < 2:
        raise ValueError("invalid minimum sample or rolling-window configuration")
    if not horizons or tuple(sorted(set(horizons))) != horizons or any(h < 1 for h in horizons):
        raise ValueError("horizons must be unique, increasing positive integers")
    if not 0.0 < fdr_q <= 1.0:
        raise ValueError("fdr_q must be in (0, 1]")
    if horizons != (1, 3, 6):
        raise ValueError("H24 uses the predeclared 1-, 3-, and 6-month horizons")

    one_month = forward_returns(prices, horizon=1)
    one_month_ic = pd.Series(
        [_rank_ic(momentum_signal.loc[d], one_month.loc[d], min_assets)
         for d in momentum_signal.index],
        index=momentum_signal.index,
        name="momentum_rank_ic_1m",
    )
    diagnostics = pd.DataFrame(index=momentum_signal.index)
    diagnostics["momentum_rank_ic_1m"] = one_month_ic
    diagnostics["rolling_36m_rank_ic"] = one_month_ic.rolling(
        rolling_window, min_periods=rolling_window
    ).mean()

    ordinals = _monthly_ordinals(momentum_signal.index)
    time_years = pd.Series(
        (ordinals - ordinals[0]) / 12.0,
        index=momentum_signal.index,
        name="time_years",
    )
    h22 = _hac_regression(
        one_month_ic, time_years, min_months=min_months, max_lags=6
    )
    midpoint = len(momentum_signal.index) // 2
    post = pd.Series(
        (np.arange(len(momentum_signal.index)) >= midpoint).astype(float),
        index=momentum_signal.index,
        name="post_midpoint",
    )
    h23 = _hac_regression(
        one_month_ic, post, min_months=min_months, max_lags=6
    )
    diagnostics["time_years"] = time_years
    diagnostics["post_midpoint"] = post

    rows = [
        {
            "ID": "H22",
            "Hypothesis": "Momentum rank IC is stable or improves over time",
            "Effect": float(h22["effect"]),
            "HAC t-stat": float(h22["t_stat"]),
            "p-value": float(h22["p_value"]),
            "Months": int(h22["observations"]),
            "HAC lags": h22["hac_lags"],
            "Test": "Linear trend in monthly 1-month momentum rank IC",
            "_mode": "nonnegative",
        },
        {
            "ID": "H23",
            "Hypothesis": "Momentum rank IC changes across the sample midpoint",
            "Effect": float(h23["effect"]),
            "HAC t-stat": float(h23["t_stat"]),
            "p-value": float(h23["p_value"]),
            "Months": int(h23["observations"]),
            "HAC lags": h23["hac_lags"],
            "Test": "Post-midpoint minus pre-midpoint rank IC",
            "_mode": "two-sided",
        },
    ]
    for horizon in horizons:
        target = forward_returns(prices, horizon=horizon)
        ic = pd.Series(
            [_rank_ic(momentum_signal.loc[d], target.loc[d], min_assets)
             for d in momentum_signal.index],
            index=momentum_signal.index,
            name=f"momentum_rank_ic_{horizon}m",
        )
        diagnostics[ic.name] = ic
        test = _hac_mean(
            ic, min_months=min_months, max_lags=max(0, horizon - 1)
        )
        rows.append({
            "ID": f"H24-{horizon}M",
            "Hypothesis": f"Momentum predicts cumulative {horizon}-month returns",
            "Effect": float(test["effect"]),
            "HAC t-stat": float(test["t_stat"]),
            "p-value": float(test["p_value"]),
            "Months": int(test["observations"]),
            "HAC lags": test["hac_lags"],
            "Test": f"Mean {horizon}-month forward-return rank IC",
            "_mode": "positive",
        })

    q_values = _bh_adjust([row["p-value"] for row in rows])
    for row, q_value in zip(rows, q_values):
        row["q-value"] = q_value
        mode = row.pop("_mode")
        effect = row["Effect"]
        if row["Months"] < min_months or not np.isfinite(effect) or not np.isfinite(q_value):
            status = "Insufficient evidence"
        elif q_value < fdr_q and (
            (mode == "positive" and effect > 0)
            or (mode == "nonnegative" and effect >= 0)
            or mode == "two-sided"
        ):
            status = "Supported"
        else:
            status = "Not supported"
        row["Status"] = status
    summary = pd.DataFrame(rows).set_index("ID")
    summary = summary[
        ["Hypothesis", "Effect", "HAC t-stat", "p-value", "q-value",
         "Months", "HAC lags", "Test", "Status"]
    ]
    return summary, diagnostics
