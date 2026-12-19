"""Factor breadth and redundancy hypotheses H25-H27.

Cross-sectional factor correlation is summarised by spectral effective rank.
All explanatory state variables are observable at formation time; H27 uses
only the next month's realised cross-sectional return dispersion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from qr_project.hypotheses import _bh_adjust


def _hac_slope(y: pd.Series, x: pd.Series, min_months: int, max_lags: int = 6):
    pair = pd.concat([y.rename("y"), x.rename("x")], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_months or pair["x"].nunique() < 2:
        return np.nan, np.nan, np.nan, len(pair)
    design = sm.add_constant(pair["x"].to_numpy(dtype=float))
    fit = sm.OLS(pair["y"].to_numpy(dtype=float), design).fit(
        cov_type="HAC", cov_kwds={"maxlags": min(max_lags, len(pair) - 1)}
    )
    return float(fit.params[1]), float(fit.tvalues[1]), float(fit.pvalues[1]), int(fit.nobs)


def evaluate_factor_breadth(
    factor_panels: dict[str, pd.DataFrame],
    monthly_returns: pd.DataFrame,
    *,
    min_assets: int = 8,
    min_months: int = 24,
    rolling_vol_window: int = 12,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate factor redundancy, stress sensitivity, and predictive breadth.

    H25: spectral effective rank falls as lagged market volatility rises.
    H26: the dominant eigenvalue share rises as lagged market volatility rises.
    H27: current effective rank predicts next-month cross-sectional return
         dispersion (two-sided; a diversification-state diagnostic).

    The three predeclared p-values share one Benjamini-Hochberg correction.
    """
    if not factor_panels or len(factor_panels) < 3:
        raise ValueError("at least three factor panels are required")
    if monthly_returns.empty:
        raise ValueError("monthly_returns must be non-empty")
    if min_assets < 5 or min_months < 12 or rolling_vol_window < 3:
        raise ValueError("invalid minimum sample configuration")
    if not 0 < fdr_q <= 1:
        raise ValueError("fdr_q must be in (0, 1]")

    index, columns = monthly_returns.index, monthly_returns.columns
    for name, panel in factor_panels.items():
        if not panel.index.equals(index) or not panel.columns.equals(columns):
            raise ValueError(f"factor panel {name!r} must have identical axes")

    diagnostics = pd.DataFrame(index=index)
    effective_rank = pd.Series(np.nan, index=index, dtype=float)
    top_share = pd.Series(np.nan, index=index, dtype=float)
    mean_abs_corr = pd.Series(np.nan, index=index, dtype=float)
    factor_names = list(factor_panels)
    for date in index:
        cross_section = pd.DataFrame({
            name: panel.loc[date] for name, panel in factor_panels.items()
        }).replace([np.inf, -np.inf], np.nan).dropna()
        if len(cross_section) < min_assets:
            continue
        corr = cross_section.corr().replace([np.inf, -np.inf], np.nan)
        if corr.isna().any().any():
            continue
        eigenvalues = np.linalg.eigvalsh(corr.to_numpy(dtype=float))
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        total = eigenvalues.sum()
        if total <= 0:
            continue
        probabilities = eigenvalues / total
        positive = probabilities[probabilities > 0]
        effective_rank.loc[date] = float(np.exp(-(positive * np.log(positive)).sum()))
        top_share.loc[date] = float(probabilities.max())
        upper = corr.to_numpy()[np.triu_indices(len(factor_names), k=1)]
        mean_abs_corr.loc[date] = float(np.mean(np.abs(upper)))

    market_return = monthly_returns.mean(axis=1, skipna=True)
    lagged_vol = market_return.rolling(
        rolling_vol_window, min_periods=rolling_vol_window
    ).std().shift(1)
    next_dispersion = monthly_returns.shift(-1).std(axis=1, skipna=True)
    diagnostics["effective_rank"] = effective_rank
    diagnostics["top_eigenvalue_share"] = top_share
    diagnostics["mean_abs_factor_correlation"] = mean_abs_corr
    diagnostics["lagged_market_volatility"] = lagged_vol
    diagnostics["next_month_cross_sectional_dispersion"] = next_dispersion

    tests = [
        ("H25", "Factor effective rank falls in high-volatility states",
         *_hac_slope(effective_rank, lagged_vol, min_months), "negative"),
        ("H26", "Dominant factor share rises in high-volatility states",
         *_hac_slope(top_share, lagged_vol, min_months), "positive"),
        ("H27", "Factor effective rank predicts next-month return dispersion",
         *_hac_slope(next_dispersion, effective_rank, min_months), "two-sided"),
    ]
    rows = []
    for code, label, effect, t_stat, p_value, observations, mode in tests:
        rows.append({
            "ID": code, "Hypothesis": label, "Effect": effect,
            "HAC t-stat": t_stat, "p-value": p_value,
            "Months": observations, "Test": "Newey-West HAC slope",
            "_mode": mode,
        })
    q_values = _bh_adjust([row["p-value"] for row in rows])
    for row, q_value in zip(rows, q_values):
        row["q-value"] = q_value
        effect, mode = row["Effect"], row.pop("_mode")
        if row["Months"] < min_months or not np.isfinite(effect) or not np.isfinite(q_value):
            status = "Insufficient evidence"
        elif q_value < fdr_q and (
            (mode == "negative" and effect < 0)
            or (mode == "positive" and effect > 0)
            or mode == "two-sided"
        ):
            status = "Supported"
        else:
            status = "Not supported"
        row["Status"] = status
    summary = pd.DataFrame(rows).set_index("ID")
    summary = summary[[
        "Hypothesis", "Effect", "HAC t-stat", "p-value", "q-value",
        "Months", "Test", "Status",
    ]]
    return summary, diagnostics
