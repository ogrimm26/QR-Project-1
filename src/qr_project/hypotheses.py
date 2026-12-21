"""Predeclared empirical hypothesis suite for point-in-time equity research.

The suite evaluates 14 cross-sectional return hypotheses and one conditional
market-state hypothesis. It reports HAC inference and applies one
Benjamini-Hochberg correction across the complete family of tests.

A positive result is evidence consistent with a hypothesis, not proof of a
causal mechanism or a tradable anomaly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from qr_project.research import information_coefficients
from qr_project.fundamentals import build_pit_fundamental_characteristics
from qr_project.fundamental_revisions import (
    REVISION_FIELDS,
    build_pit_revision_characteristics,
    standardize_revision_characteristics,
)


SIGNAL_SPECS = [
    ("H01", "12–1 momentum", "momentum_12_1", 1, "Classic medium-term return continuation."),
    ("H02", "Short-term reversal", "reversal_1m", 1, "Recent losers outperform recent winners."),
    ("H03", "Low-volatility premium", "low_volatility", 1, "Lower trailing volatility predicts higher returns."),
    ("H04", "Value", "book_to_market", 1, "Higher book-to-market predicts higher returns."),
    ("H05", "Profitability", "gross_profitability", 1, "More profitable firms earn higher subsequent returns."),
    ("H06", "Conservative investment", "asset_growth", 1, "Lower asset growth predicts higher subsequent returns."),
    ("H07", "Peer momentum", "peer_momentum", 1, "Past returns of predictive neighbours forecast own returns."),
    ("H08", "Network centrality discount", "network_in_strength", -1, "Higher return-network in-strength predicts lower returns."),
    ("H09", "Incremental peer momentum", "peer_momentum_residual", 1, "Peer momentum adds information beyond own momentum."),
    ("H10", "ROA trend", "roa_trend", 1, "Improving profitability across fiscal periods predicts future returns."),
    ("H11", "Filing freshness", "filing_freshness", 1, "More recently disclosed accounting information is more informative."),
    ("H12", "Filing timeliness", "filing_timeliness", 1, "Faster reporting predicts stronger future performance."),
    ("H13", "Price–fundamental confirmation", "price_fundamental_confirmation", 1, "Momentum confirmed by profitability is more informative."),
    ("H14", "ROA revision momentum", "roa_revision_momentum", 1, "Positive changes in previously reported return on assets predict future returns."),
]


def _validate_axes(prices: pd.DataFrame, returns: pd.DataFrame) -> None:
    if prices.empty or not prices.index.equals(returns.index):
        raise ValueError("prices and returns must have identical non-empty indexes")
    if not prices.columns.equals(returns.columns):
        raise ValueError("prices and returns must have identical asset columns")


def _residualize_cross_section(
    signal: pd.DataFrame, control: pd.DataFrame
) -> pd.DataFrame:
    output = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for date in signal.index:
        pair = pd.concat(
            [signal.loc[date].rename("signal"), control.loc[date].rename("control")],
            axis=1,
        ).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 5 or pair["control"].nunique() < 2:
            continue
        design = sm.add_constant(pair["control"].to_numpy(dtype=float))
        residual = pair["signal"].to_numpy(dtype=float) - (
            design @ np.linalg.lstsq(design, pair["signal"].to_numpy(dtype=float), rcond=None)[0]
        )
        output.loc[date, pair.index] = residual
    return output


def _filing_information_panels(
    dates: pd.DatetimeIndex,
    assets: pd.Index,
    filings: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    names = (
        "roa_trend", "filing_revision_surprise", "filing_freshness",
        "filing_timeliness", "roa_revision_momentum",
        "roa_revision_acceleration", "book_equity_revision_momentum",
        "revision_count_lookback", "days_since_last_revision", "filing_age_days",
    )
    output = {
        name: pd.DataFrame(np.nan, index=dates, columns=assets)
        for name in names
    }
    required = {
        "asset", "fiscal_period_end", "available_date",
        "operating_income", "total_assets",
    }
    if filings.empty or not required.issubset(filings.columns):
        return output

    frame = filings.copy()
    frame["asset"] = frame["asset"].astype(str)
    frame["fiscal_period_end"] = pd.to_datetime(frame["fiscal_period_end"], errors="coerce")
    frame["available_date"] = pd.to_datetime(frame["available_date"], errors="coerce")
    frame["operating_income"] = pd.to_numeric(frame["operating_income"], errors="coerce")
    frame["total_assets"] = pd.to_numeric(frame["total_assets"], errors="coerce")
    frame = frame.dropna(subset=["asset", "fiscal_period_end", "available_date"])
    frame = frame.loc[frame["total_assets"] > 0].copy()
    frame["roa"] = frame["operating_income"] / frame["total_assets"]

    for date in dates:
        known = frame.loc[frame["available_date"] <= date]
        if known.empty:
            continue
        vintage = (
            known.sort_values(["available_date", "fiscal_period_end"])
            .drop_duplicates(["asset", "fiscal_period_end"], keep="last")
        )
        for asset, group in vintage.groupby("asset"):
            if asset not in assets:
                continue
            known_asset = known.loc[known["asset"] == asset]
            latest_filing = known_asset.sort_values("available_date").iloc[-1]
            output["filing_freshness"].at[date, asset] = -float(
                (date - latest_filing["available_date"]).days
            )
            output["filing_timeliness"].at[date, asset] = -float(
                (latest_filing["available_date"] - latest_filing["fiscal_period_end"]).days
            )

            group = group.sort_values("fiscal_period_end")
            roa_group = group.dropna(subset=["roa"])
            if len(roa_group) >= 5:
                latest_roa = roa_group.iloc[-1]
                prior_roa = roa_group.iloc[-5]
                period_gap = (
                    latest_roa["fiscal_period_end"] - prior_roa["fiscal_period_end"]
                ).days
                if 330 <= period_gap <= 400:
                    output["roa_trend"].at[date, asset] = (
                        float(latest_roa["roa"]) - float(prior_roa["roa"])
                    )

    revision_required = {
        "asset", "fiscal_period_end", "available_date", "revision",
        "book_equity", "total_assets", "revenue", "gross_profit",
        "operating_income", "total_debt", "shares_outstanding",
    }
    if {"asset", "fiscal_period_end", "available_date",
        "operating_income", "total_assets"}.issubset(frame.columns):
        revision_frame = frame.copy()
        for field in revision_required.difference(revision_frame.columns):
            if field == "revision":
                revision_frame[field] = 0
            elif field == "shares_outstanding":
                revision_frame[field] = 1.0
            else:
                revision_frame[field] = np.nan
        axis_panel = pd.DataFrame(np.nan, index=dates, columns=assets)
        revision_panels = build_pit_revision_characteristics(
            axis_panel, revision_frame
        )
        for name, panel in revision_panels.items():
            output[name] = panel
        # Retain the historical H14 key for downstream consumers while making
        # the economic definition explicit in the predeclared signal catalogue.
        output["filing_revision_surprise"] = output["roa_revision_momentum"]
    return output


def build_hypothesis_features(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    standardized: dict[str, pd.DataFrame],
    filings: pd.DataFrame,
    market_prices: pd.DataFrame | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.Series, pd.DataFrame]:
    """Build the predeclared signal panels and lagged market-volatility regime.

    At formation date t (month-end), price signals may use information through t.
    The target used by the evaluator is the return from t to t+1. The H15
    market-volatility state is deliberately lagged through t-1.
    """
    _validate_axes(prices, returns)
    required = {
        "momentum_12_1", "reversal_1m", "low_volatility",
        "book_to_market", "gross_profitability", "asset_growth",
        "peer_momentum", "network_in_strength",
    }
    missing = required.difference(standardized)
    if missing:
        raise ValueError(f"standardized characteristics missing: {sorted(missing)}")
    for name in required:
        frame = standardized[name]
        if not frame.index.equals(prices.index) or not frame.columns.equals(prices.columns):
            raise ValueError(
                f"standardized characteristic {name} must have the same axes as prices"
            )

    signals = {
        name: standardized[name].copy()
        for name in (
            "momentum_12_1", "reversal_1m", "low_volatility",
            "book_to_market", "gross_profitability", "asset_growth",
            "peer_momentum", "network_in_strength",
        )
    }
    # H01/H02 rank ICs use raw return signals. Clipped z-scores can create
    # artificial ties in the tails and distort rank-based inference.
    signals["momentum_12_1"] = prices.shift(1).div(prices.shift(13)).sub(1.0)
    signals["reversal_1m"] = -(prices.div(prices.shift(1)).sub(1.0))
    # H03 rank inference uses the raw, unclipped trailing volatility signal.
    signals["low_volatility"] = -returns.shift(1).rolling(12, min_periods=12).std(ddof=1)
    # H04/H05 use raw point-in-time accounting ratios for rank inference.
    required_filing_fields = {
        "asset", "fiscal_period_end", "available_date", "revision",
        "book_equity", "total_assets", "revenue", "gross_profit",
        "operating_income", "total_debt", "shares_outstanding",
    }
    if required_filing_fields.issubset(filings.columns):
        signals["book_to_market"] = build_pit_fundamental_characteristics(
            prices, filings, market_prices=market_prices
        )["book_to_market"]
        # H05 gross profitability is raw gross profit / total assets.
        signals["gross_profitability"] = build_pit_fundamental_characteristics(
            prices, filings, market_prices=market_prices
        )["gross_profitability"]
        # H06 uses raw point-in-time year-over-year asset growth.
        signals["asset_growth"] = build_pit_fundamental_characteristics(
            prices, filings, market_prices=market_prices
        )["asset_growth"]

    signals["peer_momentum_residual"] = _residualize_cross_section(
        standardized["peer_momentum"], standardized["momentum_12_1"]
    )

    filing_panels = _filing_information_panels(
        prices.index, prices.columns, filings
    )
    revision_names = set(REVISION_FIELDS) | {"filing_revision_surprise"}
    revision_panels = {
        name: frame for name, frame in filing_panels.items()
        if name in revision_names
    }
    filing_standardized = standardize_revision_characteristics(revision_panels)
    for name, frame in filing_panels.items():
        if name in revision_names:
            continue
        mean = frame.mean(axis=1)
        std = frame.std(axis=1, ddof=0).replace(0.0, np.nan)
        filing_standardized[name] = frame.sub(mean, axis=0).div(
            std, axis=0
        ).clip(-3, 3)
    signals.update(filing_standardized)

    signals["price_fundamental_confirmation"] = pd.DataFrame(
        np.minimum(
            standardized["momentum_12_1"].to_numpy(dtype=float),
            standardized["gross_profitability"].to_numpy(dtype=float),
        ),
        index=prices.index,
        columns=prices.columns,
    ).where(
        standardized["momentum_12_1"].notna()
        & standardized["gross_profitability"].notna()
    )

    market_return = returns.shift(1).mean(axis=1)
    market_volatility = market_return.rolling(12, min_periods=12).std()
    # Expanding historical median: never use the full-sample distribution to
    # classify an earlier month as high/low volatility.
    threshold = market_volatility.shift(1).expanding(min_periods=12).median()
    high_volatility = market_volatility.gt(threshold).where(
        market_volatility.notna() & threshold.notna()
    )

    return signals, high_volatility, filing_panels


def _month_ordinals(index: pd.Index) -> np.ndarray:
    if isinstance(index, pd.DatetimeIndex):
        return index.to_period("M").asi8.astype(int)
    return np.arange(len(index), dtype=int)


def _hac_mean_irregular(series: pd.Series) -> pd.Series:
    """Newey-West mean test that preserves gaps in monthly observations."""
    clean = series.dropna().astype(float)
    if len(clean) < 5:
        raise ValueError("at least five observations are required")
    values = clean.to_numpy(dtype=float)
    periods = _month_ordinals(clean.index)
    n = len(values)
    lags = max(1, int(4 * (n / 100) ** (2 / 9)))
    lags = min(lags, max(0, int(periods.max() - periods.min())))
    residual = values - values.mean()
    long_run_sum = float(residual @ residual)
    for lag in range(1, lags + 1):
        left = np.flatnonzero(np.isin(periods + lag, periods))
        if not len(left):
            continue
        right_lookup = {period: i for i, period in enumerate(periods)}
        right = np.asarray([right_lookup[periods[i] + lag] for i in left])
        weight = 1.0 - lag / (lags + 1.0)
        long_run_sum += 2.0 * weight * float(residual[left] @ residual[right])
    variance_mean = max(long_run_sum, 0.0) / (n * n)
    standard_error = float(np.sqrt(variance_mean))
    t_stat = values.mean() / standard_error if standard_error > 0 else np.nan
    p_value = float(2.0 * norm.sf(abs(t_stat))) if np.isfinite(t_stat) else np.nan
    return pd.Series({
        "mean": float(values.mean()),
        "hac_std_error": standard_error,
        "t_stat": float(t_stat),
        "p_value": p_value,
        "observations": n,
        "hac_lags": lags,
    })


def _hac_slope(
    dependent: pd.Series, regressor: pd.Series, min_observations: int = 12
) -> pd.Series:
    pair = pd.concat(
        [dependent.rename("y"), regressor.rename("x")], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_observations or pair["x"].nunique() < 2:
        return pd.Series({
            "effect": np.nan, "t_stat": np.nan, "p_value": np.nan,
            "observations": len(pair),
        })
    design = sm.add_constant(pair["x"].to_numpy(dtype=float))
    values = pair["y"].to_numpy(dtype=float)
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    residual = values - design @ beta
    periods = _month_ordinals(pair.index)
    n, k = design.shape
    lags = max(1, int(4 * (n / 100) ** (2 / 9)))
    lags = min(lags, max(0, int(periods.max() - periods.min())))
    meat = (design * residual[:, None]).T @ (design * residual[:, None])
    for lag in range(1, lags + 1):
        left = np.flatnonzero(np.isin(periods + lag, periods))
        if not len(left):
            continue
        right_lookup = {period: i for i, period in enumerate(periods)}
        right = np.asarray([right_lookup[periods[i] + lag] for i in left])
        score_left = design[left] * residual[left, None]
        score_right = design[right] * residual[right, None]
        weight = 1.0 - lag / (lags + 1.0)
        cross = score_left.T @ score_right
        meat += weight * (cross + cross.T)
    bread = np.linalg.pinv(design.T @ design)
    covariance = bread @ meat @ bread
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    t_stat = beta[1] / standard_error[1] if standard_error[1] > 0 else np.nan
    p_value = float(2.0 * norm.sf(abs(t_stat))) if np.isfinite(t_stat) else np.nan
    return pd.Series({
        "effect": float(beta[1]),
        "t_stat": float(t_stat),
        "p_value": p_value,
        "observations": n,
    })


def _factor_crowding(
    signals: dict[str, pd.DataFrame], dates: pd.DatetimeIndex
) -> pd.Series:
    selected = [
        "momentum_12_1", "reversal_1m", "low_volatility",
        "book_to_market", "gross_profitability", "asset_growth",
        "peer_momentum", "network_in_strength",
    ]
    values = []
    for date in dates:
        cross_section = pd.DataFrame({
            name: signals[name].loc[date] for name in selected
        }).replace([np.inf, -np.inf], np.nan)
        corr = cross_section.corr(min_periods=5)
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
        values.append(float(upper.abs().mean()) if len(upper) else np.nan)
    return pd.Series(values, index=dates, name="factor_crowding")


def _bh_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    valid = np.isfinite(p)
    if not valid.any():
        return np.full(len(p), np.nan).tolist()

    # Keep the predeclared family size fixed: unavailable tests count as p=1
    # for adjustment, while their displayed q-value remains missing.
    safe_p = np.where(valid, p, 1.0)
    order = np.argsort(safe_p)
    ranked = safe_p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.full(len(p), np.nan)
    q[order] = np.minimum(adjusted, 1.0)
    q[~valid] = np.nan
    return q.tolist()


def evaluate_hypothesis_suite(
    signals: dict[str, pd.DataFrame],
    realised_returns: pd.DataFrame,
    high_volatility: pd.Series,
    *,
    min_months: int = 24,
    fdr_q: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate 15 predeclared hypotheses with HAC inference and BH correction.

    H01-H14 are mean monthly cross-sectional rank-IC tests.
    H15 tests whether momentum rank IC weakens in high-volatility states.
    The factor-crowding time series is returned as a descriptive diagnostic.
    """
    if min_months < 5 or not 0.0 < fdr_q <= 1.0:
        raise ValueError("min_months must be >= 5 and fdr_q must be in (0, 1]")
    if not signals:
        raise ValueError("signals cannot be empty")
    first = next(iter(signals.values()))
    if not first.index.equals(realised_returns.index):
        raise ValueError("signals and realised_returns must share an index")
    if not high_volatility.index.equals(realised_returns.index):
        raise ValueError("high_volatility and realised_returns must share an index")

    ic_panels = {}
    rows = []
    p_values = []
    for code, label, key, expected, rationale in SIGNAL_SPECS:
        if key not in signals:
            raise ValueError(f"missing hypothesis signal: {key}")
        ic = information_coefficients(signals[key], realised_returns)["Rank IC"]
        ic_panels[code] = ic
        clean = ic.dropna()
        test = _hac_mean_irregular(clean) if len(clean) >= 5 else pd.Series(dtype=float)
        effect = float(test.get("mean", np.nan))
        p_value = float(test.get("p_value", np.nan))
        p_values.append(p_value)
        rows.append({
            "ID": code, "Hypothesis": label, "Expected sign": "+" if expected > 0 else "−",
            "Effect": effect, "HAC t-stat": float(test.get("t_stat", np.nan)),
            "p-value": p_value, "Months": len(clean), "Test": "Mean rank IC",
            "Rationale": rationale, "_expected": expected,
        })

    momentum_ic = ic_panels["H01"]
    interaction = _hac_slope(momentum_ic, high_volatility.astype(float))
    p_values.append(float(interaction["p_value"]))
    rows.append({
        "ID": "H15", "Hypothesis": "Momentum weakens in high-volatility regimes",
        "Expected sign": "−", "Effect": float(interaction["effect"]),
        "HAC t-stat": float(interaction["t_stat"]),
        "p-value": float(interaction["p_value"]),
        "Months": int(interaction["observations"]), "Test": "High-volatility IC interaction",
        "Rationale": "Tests conditional momentum efficacy using a lagged market-volatility state.",
        "_expected": -1,
    })

    crowding = _factor_crowding(signals, realised_returns.index)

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
        ["Hypothesis", "Expected sign", "Effect", "HAC t-stat", "p-value",
         "q-value", "Months", "Test", "Status", "Rationale"]
    ]

    ic_frame = pd.DataFrame(ic_panels)
    regime_frame = pd.DataFrame({
        "high_volatility": high_volatility,
        "momentum_rank_ic": momentum_ic,
        "factor_crowding": crowding,
    })
    return summary, ic_frame, regime_frame


def run_hypothesis_suite(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    realised_returns: pd.DataFrame,
    standardized: dict[str, pd.DataFrame],
    filings: pd.DataFrame,
    *,
    min_months: int = 24,
    fdr_q: float = 0.10,
    market_prices: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build features and evaluate the complete 15-hypothesis research suite."""
    signals, high_volatility, filing_panels = build_hypothesis_features(
        prices, returns, standardized, filings, market_prices=market_prices,
    )
    summary, ic, regimes = evaluate_hypothesis_suite(
        signals, realised_returns, high_volatility,
        min_months=min_months, fdr_q=fdr_q,
    )
    return summary, ic, regimes, signals
