"""Synthetic point-in-time quarterly fundamentals for research prototypes.

The panel deliberately distinguishes fiscal period end, first-publication date,
and later revision dates. It is synthetic data, not an issuer database.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


FUNDAMENTAL_FIELDS = (
    "book_to_market",
    "gross_profitability",
    "asset_growth",
    "return_on_assets",
    "operating_profitability",
    "leverage",
)


def generate_synthetic_filings(
    prices: pd.DataFrame,
    seed: int = 7,
    min_reporting_lag_days: int = 35,
    max_reporting_lag_days: int = 75,
    revision_probability: float = 0.08,
) -> pd.DataFrame:
    """Generate quarterly filings with publication lags and occasional revisions.

    Initial reports become available 35–75 calendar days after quarter end.
    A subset receives a revised vintage 180–360 days after initial publication.
    Revisions are intentionally non-trivial to make vintage selection testable.
    """
    if prices.empty or prices.isna().any().any() or (prices <= 0).any().any():
        raise ValueError("prices must be non-empty, complete, and strictly positive")
    if min_reporting_lag_days < 1 or max_reporting_lag_days < min_reporting_lag_days:
        raise ValueError("invalid reporting-lag bounds")
    if not 0.0 <= revision_probability <= 1.0:
        raise ValueError("revision_probability must be between zero and one")

    rng = np.random.default_rng(seed)
    assets = list(prices.columns)
    quarter_prices = prices.resample("QE").last().dropna(how="all")
    shares = pd.Series(rng.uniform(80.0, 140.0, len(assets)), index=assets)
    initial_market_caps = prices.iloc[0] * shares
    base_assets = initial_market_caps * rng.uniform(0.7, 1.4, len(assets))
    asset_growth = rng.normal(0.012, 0.008, len(assets))
    gross_margins = rng.uniform(0.18, 0.55, len(assets))
    operating_margins = rng.uniform(0.04, 0.24, len(assets))
    leverage_ratios = rng.uniform(0.10, 0.65, len(assets))
    equity_ratios = rng.uniform(0.25, 0.75, len(assets))
    sic_codes = rng.choice(
        [2834, 3571, 3663, 4512, 4813, 6021, 6311, 7372, 8011, 5812],
        size=len(assets),
    )

    rows: list[dict] = []
    for quarter_number, period_end in enumerate(quarter_prices.index):
        for j, asset in enumerate(assets):
            growth_noise = rng.normal(0.0, 0.025)
            assets_value = base_assets.iloc[j] * (
                (1.0 + asset_growth[j]) ** quarter_number
            ) * (1.0 + growth_noise)
            revenue = assets_value * rng.uniform(0.22, 0.38)
            gross_profit = revenue * gross_margins[j] * rng.normal(1.0, 0.04)
            operating_income = gross_profit * operating_margins[j] / gross_margins[j]
            debt = assets_value * leverage_ratios[j] * rng.normal(1.0, 0.03)
            book_equity = assets_value * equity_ratios[j] * rng.normal(1.0, 0.025)
            lag = int(rng.integers(
                min_reporting_lag_days, max_reporting_lag_days + 1
            ))
            available = period_end + pd.Timedelta(days=lag)
            values = {
                "book_equity": max(book_equity, 1e-8),
                "total_assets": max(assets_value, 1e-8),
                "revenue": max(revenue, 1e-8),
                "gross_profit": max(gross_profit, 1e-8),
                "operating_income": max(operating_income, 1e-8),
                "total_debt": max(debt, 1e-8),
                "shares_outstanding": shares.iloc[j],
            }
            rows.append({
                "asset": asset,
                "fiscal_period_end": period_end,
                "available_date": available,
                "revision": 0,
                "sic": int(sic_codes[j]),
                **values,
            })

            if rng.random() < revision_probability:
                revised = values.copy()
                for field in (
                    "book_equity", "total_assets", "revenue", "gross_profit",
                    "operating_income", "total_debt",
                ):
                    revised[field] *= float(rng.lognormal(mean=0.0, sigma=0.045))
                revised["total_assets"] = max(revised["total_assets"], 1e-8)
                revision_date = available + pd.Timedelta(
                    days=int(rng.integers(180, 361))
                )
                rows.append({
                    "asset": asset,
                    "fiscal_period_end": period_end,
                    "available_date": revision_date,
                    "revision": 1,
                    "sic": int(sic_codes[j]),
                    **revised,
                })

    filings = pd.DataFrame(rows)
    return filings.sort_values(
        ["asset", "fiscal_period_end", "available_date"]
    ).reset_index(drop=True)


def validate_filings(
    filings: pd.DataFrame, required_assets: list[str] | None = None
) -> pd.DataFrame:
    """Validate and normalise a provider-neutral point-in-time filing table.

    Required fields distinguish fiscal_period_end from available_date and
    retain separate vintages for the same asset/fiscal period.
    """
    required = {
        "asset", "fiscal_period_end", "available_date", "revision",
        "book_equity", "total_assets", "revenue", "gross_profit",
        "operating_income", "total_debt", "shares_outstanding",
    }
    missing = required.difference(filings.columns)
    if missing:
        raise ValueError(f"filings missing columns: {sorted(missing)}")
    clean = filings.copy()
    clean["fiscal_period_end"] = pd.to_datetime(
        clean["fiscal_period_end"], errors="coerce"
    )
    clean["available_date"] = pd.to_datetime(
        clean["available_date"], errors="coerce"
    )
    if clean[["fiscal_period_end", "available_date"]].isna().any().any():
        raise ValueError("filing dates must be valid")
    if (clean["available_date"] < clean["fiscal_period_end"]).any():
        raise ValueError("a filing cannot be available before its fiscal period end")
    if clean.duplicated(["asset", "fiscal_period_end", "available_date"]).any():
        raise ValueError("duplicate filing vintage for asset and fiscal period")
    numeric = [
        "revision", "book_equity", "total_assets", "revenue", "gross_profit",
        "operating_income", "total_debt", "shares_outstanding",
    ]
    for field in numeric:
        clean[field] = pd.to_numeric(clean[field], errors="coerce")
    if clean["revision"].isna().any() or not np.isfinite(
        clean["revision"].to_numpy(dtype=float)
    ).all():
        raise ValueError("revision numbers must be finite numeric values")
    for field in numeric[1:]:
        observed = clean[field].dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all():
            raise ValueError(f"{field} values must be finite when present")
    if clean[["total_assets", "shares_outstanding"]].isna().any().any():
        raise ValueError("total_assets and shares_outstanding are required")
    if (clean["total_assets"] <= 0).any() or (clean["shares_outstanding"] <= 0).any():
        raise ValueError("total_assets and shares_outstanding must be positive")
    if (clean["revision"] < 0).any() or not np.equal(
        clean["revision"], np.floor(clean["revision"])
    ).all():
        raise ValueError("revision numbers must be non-negative integers")
    if required_assets is not None and not set(required_assets).issubset(
        set(clean["asset"])
    ):
        raise ValueError("filings must cover every required asset")
    return clean.sort_values(
        ["asset", "fiscal_period_end", "available_date"]
    ).reset_index(drop=True)


def _latest_known_vintages(
    filings: pd.DataFrame, formation_date: pd.Timestamp
) -> pd.DataFrame:
    known = filings.loc[filings["available_date"] <= formation_date]
    if known.empty:
        return known
    return (
        known.sort_values("available_date")
        .drop_duplicates(["asset", "fiscal_period_end"], keep="last")
        .sort_values(["asset", "fiscal_period_end"])
    )


def build_pit_fundamental_characteristics(
    prices: pd.DataFrame,
    filings: pd.DataFrame,
    market_prices: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Build monthly accounting signals from the latest vintage known at t.

    For each formation date, each fiscal period is represented by its latest
    revision published by that date. No filing with available_date > t is used.
    """
    if prices.empty or not prices.index.is_monotonic_increasing:
        raise ValueError("prices must have a non-empty increasing date index")
    filings = validate_filings(filings)
    market_prices = prices if market_prices is None else market_prices
    if not market_prices.index.equals(prices.index) or not market_prices.columns.equals(prices.columns):
        raise ValueError("market_prices must have the same axes as prices")

    output = {
        name: pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        for name in FUNDAMENTAL_FIELDS
    }

    for date in prices.index:
        known = _latest_known_vintages(filings, date)
        if known.empty:
            continue
        known_by_asset = {
            asset: group.sort_values("fiscal_period_end")
            for asset, group in known.groupby("asset")
        }
        for asset in prices.columns:
            asset_filings = known_by_asset.get(asset)
            if asset_filings is None or asset_filings.empty:
                continue
            latest = asset_filings.iloc[-1]
            market_cap = market_prices.loc[date, asset] * latest["shares_outstanding"]
            # Negative or zero common equity has no economically meaningful
            # positive book-to-market ranking; keep it unavailable, not cheap.
            if market_cap > 0 and pd.notna(latest["book_equity"]) and latest["book_equity"] > 0:
                output["book_to_market"].loc[date, asset] = (
                    latest["book_equity"] / market_cap
                )
            if latest["total_assets"] > 0:
                output["gross_profitability"].loc[date, asset] = (
                    latest["gross_profit"] / latest["total_assets"]
                )
                output["return_on_assets"].loc[date, asset] = (
                    latest["operating_income"] / latest["total_assets"]
                )
                if pd.notna(latest["book_equity"]) and latest["book_equity"] > 0:
                    output["operating_profitability"].loc[date, asset] = (
                        latest["operating_income"] / latest["book_equity"]
                    )
                output["leverage"].loc[date, asset] = (
                    -latest["total_debt"] / latest["total_assets"]
                )

            # Match a fiscal observation approximately one year earlier.
            # A positional -5 row assumes perfectly regular quarterly reports
            # and can silently compare the wrong periods after missing filings.
            prior_candidates = asset_filings.loc[
                (asset_filings["fiscal_period_end"] < latest["fiscal_period_end"])
            ].copy()
            if not prior_candidates.empty:
                prior_candidates["period_gap_days"] = (
                    latest["fiscal_period_end"] - prior_candidates["fiscal_period_end"]
                ).dt.days
                prior_candidates = prior_candidates.loc[
                    prior_candidates["period_gap_days"].between(330, 400)
                ]
                if not prior_candidates.empty:
                    prior_year = prior_candidates.iloc[
                        (prior_candidates["period_gap_days"] - 365).abs().argmin()
                    ]
                    if prior_year["total_assets"] > 0:
                        output["asset_growth"].loc[date, asset] = -(
                            latest["total_assets"] / prior_year["total_assets"] - 1.0
                        )

    return output



def build_pit_neutralization_panels(
    prices: pd.DataFrame,
    filings: pd.DataFrame,
    market_prices: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build point-in-time market-cap and SIC-industry panels.

    Shares and SIC are taken from the latest filing vintage publicly available
    at each formation date. Market capitalisation uses the contemporaneous
    unadjusted market price supplied by the caller. Missing SIC is retained as
    missing; provider categories are never substituted for industry codes.
    """
    if prices.empty or not prices.index.is_monotonic_increasing:
        raise ValueError("prices must have a non-empty increasing date index")
    clean = validate_filings(filings)
    market_prices = prices if market_prices is None else market_prices
    if not market_prices.index.equals(prices.index) or not market_prices.columns.equals(prices.columns):
        raise ValueError("market_prices must have the same axes as prices")

    market_cap = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    industry = pd.DataFrame(pd.NA, index=prices.index, columns=prices.columns, dtype="string")
    for date in prices.index:
        known = _latest_known_vintages(clean, date)
        if known.empty:
            continue
        latest_by_asset = known.sort_values("fiscal_period_end").drop_duplicates(
            "asset", keep="last"
        ).set_index("asset")
        for asset in prices.columns:
            if asset not in latest_by_asset.index:
                continue
            latest = latest_by_asset.loc[asset]
            shares = pd.to_numeric(latest["shares_outstanding"], errors="coerce")
            price = pd.to_numeric(market_prices.loc[date, asset], errors="coerce")
            if pd.notna(shares) and shares > 0 and pd.notna(price) and price > 0:
                market_cap.loc[date, asset] = float(shares * price)
            sic = latest.get("sic", np.nan)
            if pd.notna(sic):
                try:
                    code = str(int(float(sic))).zfill(4)
                    industry.loc[date, asset] = code[:2]
                except (TypeError, ValueError, OverflowError):
                    continue
    return market_cap, industry
