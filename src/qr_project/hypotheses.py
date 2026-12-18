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

from qr_project.research import hac_mean_test, information_coefficients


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
    ("H14", "Filing revision surprise", "filing_revision_surprise", 1, "Upward revisions to previously reported profitability predict future returns."),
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
    names = ("roa_trend", "filing_revision_surprise", "filing_freshness", "filing_timeliness")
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
            group = group.sort_values("fiscal_period_end")
            latest = group.iloc[-1]
            output["filing_freshness"].at[date, asset] = -float(
                (date - latest["available_date"]).days
            )
            output["filing_timeliness"].at[date, asset] = -float(
                (latest["available_date"] - latest["fiscal_period_end"]).days
            )
            roa_group = group.dropna(subset=["roa"])
            if len(roa_group) >= 5:
                output["roa_trend"].at[date, asset] = (
                    float(roa_group.iloc[-1]["roa"]) - float(roa_group.iloc[-5]["roa"])
                )

            # Compare the latest known vintage with the immediately preceding
            # vintage for each fiscal period. Use the most recently published
            # revision; do not confuse a new quarter with a revision.
            revisions = []
            for _, period_group in known.loc[
                known["asset"] == asset
            ].dropna(subset=["roa"]).groupby("fiscal_period_end"):
                period_group = period_group.sort_values("available_date")
                if len(period_group) >= 2:
                    revisions.append((
                        period_group.iloc[-1]["available_date"],
                        float(period_group.iloc[-1]["roa"] - period_group.iloc[-2]["roa"]),
                    ))
            if revisions:
                revisions.sort(key=lambda item: item[0])
                output["filing_revision_surprise"].at[date, asset] = revisions[-1][1]
    return output


def build_hypothesis_features(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    standardized: dict[str, pd.DataFrame],
    filings: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.Series, pd.DataFrame]:
    """Build the predeclared signal panels and lagged market-volatility regime.

    At formation date t, all price and market-state inputs are lagged through
    t-1. The target used by the evaluator must be the return from t to t+1.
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

    signals = {
        name: standardized[name].copy()
        for name in (
            "momentum_12_1", "reversal_1m", "low_volatility",
            "book_to_market", "gross_profitability", "asset_growth",
            "peer_momentum", "network_in_strength",
        )
    }
    signals["peer_momentum_residual"] = _residualize_cross_section(
        standardized["peer_momentum"], standardized["momentum_12_1"]
    )

    filing_panels = _filing_information_panels(
        prices.index, prices.columns, filings
    )
    filing_standardized = {}
    for name, frame in filing_panels.items():
        mean = frame.mean(axis=1)
        std = frame.std(axis=1, ddof=0).replace(0.0, np.nan)
        filing_standardized[name] = frame.sub(mean, axis=0).div(std, axis=0).clip(-3, 3)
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
    model = sm.OLS(pair["y"].to_numpy(dtype=float), design).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": max(1, int(4 * (len(pair) / 100) ** (2 / 9)))},
    )
    return pd.Series({
        "effect": float(model.params[1]),
        "t_stat": float(model.tvalues[1]),
        "p_value": float(model.pvalues[1]),
        "observations": int(model.nobs),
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
    q = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return q.tolist()
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * len(valid) / np.arange(1, len(valid) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.minimum(adjusted, 1.0)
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
        test = hac_mean_test(clean) if len(clean) >= 5 else pd.Series(dtype=float)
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build features and evaluate the complete 15-hypothesis research suite."""
    signals, high_volatility, filing_panels = build_hypothesis_features(
        prices, returns, standardized, filings
    )
    summary, ic, regimes = evaluate_hypothesis_suite(
        signals, realised_returns, high_volatility,
        min_months=min_months, fdr_q=fdr_q,
    )
    return summary, ic, regimes, signals
