import numpy as np
import pandas as pd
import pytest

from qr_project.fundamentals import (
    build_pit_fundamental_characteristics,
    build_pit_neutralization_panels,
    generate_synthetic_filings,
)


def _filing(period_end, available, book_equity, assets=100.0):
    return {
        "asset": "A",
        "fiscal_period_end": pd.Timestamp(period_end),
        "available_date": pd.Timestamp(available),
        "revision": 0,
        "book_equity": book_equity,
        "total_assets": assets,
        "revenue": 50.0,
        "gross_profit": 20.0,
        "operating_income": 10.0,
        "total_debt": 30.0,
        "shares_outstanding": 10.0,
    }


def test_fundamentals_are_unavailable_before_publication():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    prices = pd.DataFrame({"A": [20.0, 20.0, 20.0, 20.0]}, index=dates)
    market_prices = pd.DataFrame({"A": [10.0, 10.0, 10.0, 10.0]}, index=dates)
    filings = pd.DataFrame([
        _filing("2019-12-31", "2020-02-15", 40.0),
    ])
    signals = build_pit_fundamental_characteristics(
        prices, filings, market_prices=market_prices
    )
    assert np.isnan(signals["book_to_market"].loc[dates[0], "A"])
    assert signals["book_to_market"].loc[dates[1], "A"] == pytest.approx(0.4)


def test_historical_signal_uses_vintage_available_on_that_date():
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    prices = pd.DataFrame({"A": [10.0] * len(dates)}, index=dates)
    original = _filing("2019-12-31", "2020-02-15", 40.0)
    revised = _filing("2019-12-31", "2020-05-15", 60.0)
    revised["revision"] = 1
    filings = pd.DataFrame([original, revised])

    signals = build_pit_fundamental_characteristics(prices, filings)
    assert signals["book_to_market"].loc[dates[2], "A"] == pytest.approx(0.4)
    assert signals["book_to_market"].loc[dates[4], "A"] == pytest.approx(0.6)


def test_asset_growth_uses_four_quarters_of_known_history():
    dates = pd.date_range("2021-05-31", periods=1, freq="ME")
    prices = pd.DataFrame({"A": [10.0]}, index=dates)
    periods = pd.date_range("2020-03-31", periods=5, freq="QE")
    rows = []
    for i, period in enumerate(periods):
        rows.append(_filing(
            period, period + pd.Timedelta(days=20), 40.0, assets=100.0 + 10.0 * i
        ))
    signals = build_pit_fundamental_characteristics(prices, pd.DataFrame(rows))
    expected = -(140.0 / 100.0 - 1.0)
    assert signals["asset_growth"].iloc[0, 0] == pytest.approx(expected)


def test_synthetic_filings_have_lags_and_later_vintages():
    dates = pd.date_range("2010-01-31", periods=36, freq="ME")
    prices = pd.DataFrame(
        {"A": np.linspace(10.0, 20.0, len(dates)),
         "B": np.linspace(20.0, 30.0, len(dates))},
        index=dates,
    )
    filings = generate_synthetic_filings(
        prices, seed=13, revision_probability=0.5
    )
    initial = filings.loc[filings["revision"] == 0]
    lag = (initial["available_date"] - initial["fiscal_period_end"]).dt.days
    assert lag.between(35, 75).all()
    assert (filings["revision"] == 1).any()
    assert (filings["available_date"] >= filings["fiscal_period_end"]).all()



def test_filing_schema_rejects_information_available_before_period_end():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    prices = pd.DataFrame({"A": [10.0, 11.0]}, index=dates)
    invalid = pd.DataFrame([
        _filing("2019-12-31", "2019-12-15", 40.0),
    ])
    with pytest.raises(ValueError, match="before its fiscal period end"):
        build_pit_fundamental_characteristics(prices, invalid)


def test_filing_schema_rejects_duplicate_vintage_timestamps():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    prices = pd.DataFrame({"A": [10.0, 11.0]}, index=dates)
    row = _filing("2019-12-31", "2020-02-15", 40.0)
    with pytest.raises(ValueError, match="duplicate filing vintage"):
        build_pit_fundamental_characteristics(prices, pd.DataFrame([row, row]))

def test_fundamental_builder_allows_universe_members_without_fundamental_rows():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    prices = pd.DataFrame(
        {"A": [10.0, 11.0, 12.0], "B": [20.0, 21.0, 22.0]},
        index=dates,
    )
    filings = pd.DataFrame([
        _filing("2019-12-31", "2020-02-15", 40.0),
    ])

    signals = build_pit_fundamental_characteristics(prices, filings)

    assert signals["book_to_market"]["A"].notna().any()
    assert signals["book_to_market"]["B"].isna().all()

def test_filing_validation_allows_missing_sector_specific_fields():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    prices = pd.DataFrame({"A": [10.0, 10.0]}, index=dates)
    filing = _filing("2019-12-31", "2020-02-15", 40.0)
    filing["gross_profit"] = float("nan")
    filing["operating_income"] = float("nan")
    filing["total_debt"] = float("nan")

    signals = build_pit_fundamental_characteristics(prices, pd.DataFrame([filing]))

    assert signals["book_to_market"].loc[dates[1], "A"] == pytest.approx(0.4)
    assert pd.isna(signals["gross_profitability"].loc[dates[1], "A"])
    assert pd.isna(signals["return_on_assets"].loc[dates[1], "A"])
    assert pd.isna(signals["leverage"].loc[dates[1], "A"])



def test_pit_market_cap_and_sic_industry_are_unavailable_until_filing_publication():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    prices = pd.DataFrame({"A": [20.0, 22.0, 24.0]}, index=dates)
    filing = _filing("2019-12-31", "2020-02-15", 40.0)
    filing["sic"] = 7372
    market_cap, industry = build_pit_neutralization_panels(
        prices, pd.DataFrame([filing]), market_prices=prices
    )

    assert pd.isna(market_cap.loc[dates[0], "A"])
    assert pd.isna(industry.loc[dates[0], "A"])
    assert market_cap.loc[dates[1], "A"] == pytest.approx(220.0)
    assert industry.loc[dates[1], "A"] == "73"
    assert industry.loc[dates[2], "A"] == "73"


def test_synthetic_filings_have_stable_industry_codes_per_asset():
    dates = pd.date_range("2020-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(55)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (36, 12)), axis=0),
        index=dates, columns=[f"A{i}" for i in range(12)],
    )
    filings = generate_synthetic_filings(prices, seed=55)
    assert "sic" in filings
    assert filings.groupby("asset")["sic"].nunique().max() == 1


def test_asset_growth_matches_fiscal_period_about_one_year_prior_not_row_offset():
    date = pd.Timestamp("2021-05-31")
    prices = pd.DataFrame({"A": [10.0]}, index=pd.DatetimeIndex([date]))
    # Deliberately omit one quarter; a positional -5 row would use an older
    # period than the intended prior-year comparison.
    periods = pd.to_datetime([
        "2019-03-31", "2019-06-30", "2019-12-31",
        "2020-03-31", "2020-06-30", "2020-09-30",
        "2020-12-31", "2021-03-31",
    ])
    rows = []
    for i, period in enumerate(periods):
        rows.append(_filing(
            period, period + pd.Timedelta(days=20), 50.0,
            assets=100.0 + 10.0 * i,
        ))
    signals = build_pit_fundamental_characteristics(prices, pd.DataFrame(rows))
    # 2021-03-31 is compared with 2020-03-31 (365 days), not row[-5].
    assert signals["asset_growth"].iloc[0, 0] == pytest.approx(-(170.0 / 130.0 - 1.0))
