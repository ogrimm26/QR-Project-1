"""Signal robustness hypotheses H19-H21.

H19 tests whether lagged factor crowding predicts momentum IC decay.
H20 compares absolute and industry-demeaned momentum on the same sample.
H21 reports momentum rank IC separately across point-in-time size terciles.

These are predictive diagnostics, not causal tests. All cross-sectional inputs
must already be point-in-time aligned at the formation date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qr_project.hypotheses import _bh_adjust, _hac_mean_irregular, _hac_slope


def _validate_panels(
    signal: pd.DataFrame,
    target: pd.DataFrame,
    panel: pd.DataFrame,
    name: str,
) -> None:
    if signal.empty:
        raise ValueError("signal cannot be empty")
    for frame in (target, panel):
        if not signal.index.equals(frame.index) or not signal.columns.equals(frame.columns):
            raise ValueError(f"{name} panels must have identical axes")


def _rank_ic(signal: pd.Series, target: pd.Series, min_assets: int) -> float:
    pair = pd.concat(
        [signal.rename("signal"), target.rename("target")], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if (
        len(pair) < min_assets
        or pair["signal"].nunique() < 2
        or pair["target"].nunique() < 2
    ):
        return np.nan
    return float(spearmanr(pair["signal"], pair["target"]).statistic)


def _factor_crowding(signals: dict[str, pd.DataFrame]) -> pd.Series:
    """Mean absolute pairwise cross-factor correlation at each formation date."""
    selected = [
        key for key in (
            "momentum_12_1", "reversal_1m", "low_volatility",
            "book_to_market", "gross_profitability", "asset_growth",
            "peer_momentum", "network_in_strength",
        ) if key in signals
    ]
    if len(selected) < 2:
        raise ValueError("at least two factor panels are required for crowding")
    dates = signals[selected[0]].index
    columns = signals[selected[0]].columns
    for key in selected[1:]:
        _validate_panels(signals[selected[0]], signals[key], signals[key], key)
    values = []
    for date in dates:
        cross_section = pd.DataFrame({
            key: signals[key].loc[date] for key in selected
        }).replace([np.inf, -np.inf], np.nan)
        corr = cross_section.corr(min_periods=5)
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
        values.append(float(upper.abs().mean()) if len(upper) else np.nan)
    return pd.Series(values, index=dates, name="factor_crowding")


def _industry_relative_signal(
    signal: pd.DataFrame,
    industry: pd.DataFrame,
    min_industry_assets: int,
) -> pd.DataFrame:
    """Subtract the contemporaneous industry median; singleton groups are missing."""
    output = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for date in signal.index:
        pair = pd.DataFrame({
            "signal": signal.loc[date],
            "industry": industry.loc[date],
        }).replace([np.inf, -np.inf], np.nan).dropna()
        counts = pair.groupby("industry", observed=True)["signal"].transform("size")
        medians = pair.groupby("industry", observed=True)["signal"].transform("median")
        valid = counts >= min_industry_assets
        output.loc[date, pair.index[valid]] = (
            pair.loc[valid, "signal"] - medians.loc[valid]
        )
    return output


def evaluate_robustness_hypotheses(
    signals: dict[str, pd.DataFrame],
    realised_returns: pd.DataFrame,
    market_cap: pd.DataFrame | None,
    industry: pd.DataFrame | None,
    *,
    min_months: int = 24,
    min_assets: int = 5,
    min_industry_assets: int = 2,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate H19-H21 and return a five-row summary plus monthly diagnostics.

    H19 uses prior-month crowding to explain current momentum rank IC.
    H20 compares industry-demeaned and absolute momentum rank IC on a common
    complete-case sample.
    H21 uses point-in-time market-cap terciles and reports each segment's IC.
    BH correction is applied once across the five predeclared inferential rows.
    """
    if min_months < 5 or min_assets < 3 or min_industry_assets < 2:
        raise ValueError("invalid minimum-observation configuration")
    if not 0.0 < fdr_q <= 1.0:
        raise ValueError("fdr_q must be in (0, 1]")
    momentum = signals.get("momentum_12_1")
    if momentum is None:
        raise ValueError("momentum_12_1 signal is required")
    _validate_panels(momentum, realised_returns, realised_returns, "return")
    if market_cap is not None:
        _validate_panels(momentum, market_cap, market_cap, "market-cap")
    if industry is not None:
        _validate_panels(momentum, industry, industry, "industry")

    diagnostics = pd.DataFrame(index=momentum.index)
    rows: list[dict] = []
    p_values: list[float] = []

    # H19: lagged crowding is known at t-1 when predicting t's forward-return IC.
    crowding = _factor_crowding(signals)
    momentum_ic = pd.Series(
        [_rank_ic(momentum.loc[d], realised_returns.loc[d], min_assets)
         for d in momentum.index],
        index=momentum.index,
        name="momentum_rank_ic",
    )
    h19 = _hac_slope(momentum_ic, crowding.shift(1), min_observations=min_months)
    p19 = float(h19.get("p_value", np.nan))
    p_values.append(p19)
    rows.append({
        "ID": "H19", "Hypothesis": "Elevated factor crowding precedes momentum decay",
        "Effect": float(h19.get("effect", np.nan)),
        "HAC t-stat": float(h19.get("t_stat", np.nan)),
        "p-value": p19, "Months": int(h19.get("observations", 0)),
        "Test": "Momentum IC on lagged factor crowding", "_expected": -1,
    })
    diagnostics["factor_crowding"] = crowding
    diagnostics["lagged_factor_crowding"] = crowding.shift(1)
    diagnostics["momentum_rank_ic"] = momentum_ic

    # H20: both variants use identical asset-date observations.
    if industry is not None:
        relative = _industry_relative_signal(
            momentum, industry, min_industry_assets
        )
        absolute_ic, relative_ic = [], []
        for date in momentum.index:
            common = pd.concat({
                "absolute": momentum.loc[date],
                "relative": relative.loc[date],
                "target": realised_returns.loc[date],
            }, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
            absolute_ic.append(_rank_ic(common["absolute"], common["target"], min_assets))
            relative_ic.append(_rank_ic(common["relative"], common["target"], min_assets))
        absolute = pd.Series(absolute_ic, index=momentum.index)
        industry_ic = pd.Series(relative_ic, index=momentum.index)
        difference = (industry_ic - absolute).dropna()
        h20 = _hac_mean_irregular(difference) if len(difference) >= 5 else pd.Series(dtype=float)
    else:
        absolute = pd.Series(np.nan, index=momentum.index)
        industry_ic = pd.Series(np.nan, index=momentum.index)
        h20 = pd.Series(dtype=float)
    p20 = float(h20.get("p_value", np.nan))
    p_values.append(p20)
    rows.append({
        "ID": "H20", "Hypothesis": "Industry-relative momentum adds predictive information",
        "Effect": float(h20.get("mean", np.nan)),
        "HAC t-stat": float(h20.get("t_stat", np.nan)),
        "p-value": p20, "Months": int(h20.get("observations", 0)),
        "Test": "Industry-relative minus absolute rank IC", "_expected": 1,
    })
    diagnostics["absolute_momentum_rank_ic"] = absolute
    diagnostics["industry_relative_momentum_rank_ic"] = industry_ic
    diagnostics["industry_relative_minus_absolute_ic"] = industry_ic - absolute

    # H21: independently estimate predictive rank IC in point-in-time size terciles.
    size_series = {}
    if market_cap is not None:
        segment_values = {"Small": [], "Mid": [], "Large": []}
        for date in momentum.index:
            sample = pd.concat({
                "signal": momentum.loc[date],
                "target": realised_returns.loc[date],
                "market_cap": market_cap.loc[date],
            }, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
            sample = sample.loc[sample["market_cap"] > 0]
            if len(sample) < 3 * min_assets or sample["market_cap"].nunique() < 3:
                for values in segment_values.values():
                    values.append(np.nan)
                continue
            size_rank = sample["market_cap"].rank(method="first", pct=True)
            masks = {
                "Small": size_rank <= 1.0 / 3.0,
                "Mid": (size_rank > 1.0 / 3.0) & (size_rank <= 2.0 / 3.0),
                "Large": size_rank > 2.0 / 3.0,
            }
            for label, mask in masks.items():
                segment = sample.loc[mask]
                segment_values[label].append(
                    _rank_ic(segment["signal"], segment["target"], min_assets)
                )
        for label, values in segment_values.items():
            series = pd.Series(values, index=momentum.index, name=f"{label.lower()}_size_momentum_rank_ic")
            size_series[label] = series
            test = _hac_mean_irregular(series.dropna()) if series.notna().sum() >= 5 else pd.Series(dtype=float)
            p_value = float(test.get("p_value", np.nan))
            p_values.append(p_value)
            rows.append({
                "ID": f"H21-{label[0]}", "Hypothesis": f"Momentum predicts returns in {label.lower()} caps",
                "Effect": float(test.get("mean", np.nan)),
                "HAC t-stat": float(test.get("t_stat", np.nan)),
                "p-value": p_value, "Months": int(test.get("observations", 0)),
                "Test": f"{label} market-cap tercile mean rank IC", "_expected": 1,
            })
    else:
        for label in ("Small", "Mid", "Large"):
            size_series[label] = pd.Series(np.nan, index=momentum.index)
            p_values.append(np.nan)
            rows.append({
                "ID": f"H21-{label[0]}", "Hypothesis": f"Momentum predicts returns in {label.lower()} caps",
                "Effect": np.nan, "HAC t-stat": np.nan, "p-value": np.nan,
                "Months": 0, "Test": f"{label} market-cap tercile mean rank IC",
                "_expected": 1,
            })
    for label, series in size_series.items():
        diagnostics[series.name] = series

    q_values = _bh_adjust(p_values)
    for row, q_value in zip(rows, q_values):
        row["q-value"] = q_value
        expected = row.pop("_expected")
        effect = row["Effect"]
        if row["Months"] < min_months or not np.isfinite(effect) or not np.isfinite(q_value):
            status = "Insufficient evidence"
        elif effect * expected > 0 and q_value < fdr_q:
            status = "Supported"
        else:
            status = "Not supported"
        row["Status"] = status
    summary = pd.DataFrame(rows).set_index("ID")
    summary = summary[
        ["Hypothesis", "Effect", "HAC t-stat", "p-value", "q-value",
         "Months", "Test", "Status"]
    ]
    return summary, diagnostics
