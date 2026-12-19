"""Temporal stability hypotheses H22-H24.

The module evaluates momentum rank-IC persistence, a predeclared midpoint
structural-break diagnostic, and forward-horizon sensitivity. These are
predictive diagnostics, not causal identification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from qr_project.hypotheses import _bh_adjust
from qr_project.research import forward_returns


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
    pair = pd.concat(
        [dependent.rename("y"), regressor.rename("x")], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_months or pair["x"].nunique() < 2:
        return pd.Series({
            "effect": np.nan, "t_stat": np.nan, "p_value": np.nan,
            "observations": len(pair), "hac_lags": np.nan,
        })
    design = sm.add_constant(pair["x"].to_numpy(dtype=float))
    model = sm.OLS(pair["y"].to_numpy(dtype=float), design).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": min(max_lags, len(pair) - 1)},
    )
    return pd.Series({
        "effect": float(model.params[1]),
        "t_stat": float(model.tvalues[1]),
        "p_value": float(model.pvalues[1]),
        "observations": int(model.nobs),
        "hac_lags": min(max_lags, len(pair) - 1),
    })


def _hac_mean(
    series: pd.Series,
    *,
    min_months: int,
    max_lags: int,
) -> pd.Series:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(clean) < min_months:
        return pd.Series({
            "effect": np.nan, "t_stat": np.nan, "p_value": np.nan,
            "observations": len(clean), "hac_lags": np.nan,
        })
    model = sm.OLS(clean.to_numpy(), np.ones((len(clean), 1))).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": min(max_lags, len(clean) - 1)},
    )
    return pd.Series({
        "effect": float(model.params[0]),
        "t_stat": float(model.tvalues[0]),
        "p_value": float(model.pvalues[0]),
        "observations": int(model.nobs),
        "hac_lags": min(max_lags, len(clean) - 1),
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
