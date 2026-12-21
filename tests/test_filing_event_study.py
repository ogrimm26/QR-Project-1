import numpy as np
import pandas as pd
import pytest

from qr_project.filing_event_study import filing_availability_event_study


def _fixture():
    dates = pd.date_range("2020-01-31", periods=8, freq="ME")
    prices = pd.DataFrame({
        "A": [100, 100, 105, 108, 111, 114, 117, 120],
        "B": [100, 101, 102, 103, 104, 105, 106, 107],
        "C": [100, 102, 104, 106, 108, 110, 112, 114],
    }, index=dates, dtype=float)
    forward = prices.shift(-1).div(prices).sub(1.0)
    filings = pd.DataFrame([
        {
            "asset": "A", "fiscal_period_end": pd.Timestamp("2019-12-31"),
            "available_date": pd.Timestamp("2020-02-15"), "revision": 0,
            "book_equity": 50.0, "total_assets": 100.0, "revenue": 30.0,
            "gross_profit": 12.0, "operating_income": 10.0, "total_debt": 20.0,
            "shares_outstanding": 10.0, "form": "10-Q", "accession": "initial",
        },
        {
            "asset": "A", "fiscal_period_end": pd.Timestamp("2020-03-31"),
            "available_date": pd.Timestamp("2020-02-20"), "revision": 0,
            "book_equity": 55.0, "total_assets": 110.0, "revenue": 32.0,
            "gross_profit": 13.0, "operating_income": 11.0, "total_debt": 21.0,
            "shares_outstanding": 10.0, "form": "10-Q", "accession": "initial-2",
        },
        {
            "asset": "A", "fiscal_period_end": pd.Timestamp("2019-12-31"),
            "available_date": pd.Timestamp("2020-04-15"), "revision": 1,
            "book_equity": 50.0, "total_assets": 100.0, "revenue": 30.0,
            "gross_profit": 12.0, "operating_income": 12.0, "total_debt": 20.0,
            "shares_outstanding": 10.0, "form": "10-Q/A", "accession": "amended",
        },
    ])
    return prices, forward, filings


def test_filing_events_are_mapped_to_first_strictly_later_month_end():
    prices, forward, filings = _fixture()

    summary, monthly, panel = filing_availability_event_study(
        prices, forward, filings
    )

    first = panel.loc[panel["event_type"] == "First publication"]
    amendment = panel.loc[panel["event_type"] == "Amendment"]
    assert first["formation_date"].nunique() == 1
    assert first["formation_date"].iloc[0] == pd.Timestamp("2020-02-29")
    assert first["event_count"].iloc[0] == 2
    assert amendment["formation_date"].iloc[0] == pd.Timestamp("2020-04-30")
    assert amendment["abnormal_return_1m"].iloc[0] == pytest.approx(
        forward.loc[pd.Timestamp("2020-04-30"), "A"]
        - forward.loc[pd.Timestamp("2020-04-30"), ["B", "C"]].mean()
    )
    assert "First publication" in summary.index
    assert ("2020-02-29", "First publication") not in monthly.index


def test_month_end_availability_is_not_assumed_available_at_that_close():
    prices, forward, filings = _fixture()
    filings = filings.iloc[[0]].copy()
    filings.loc[filings.index[0], "available_date"] = pd.Timestamp("2020-02-29")

    _, _, panel = filing_availability_event_study(prices, forward, filings)

    assert panel.loc[0, "formation_date"] == pd.Timestamp("2020-03-31")


def test_filing_event_outcome_uses_only_returns_after_publication_formation():
    prices, forward, filings = _fixture()
    altered = forward.copy()
    altered.loc[pd.Timestamp("2020-01-31"), "A"] = -0.95
    altered.loc[pd.Timestamp("2020-02-29"), "A"] = -0.90

    original = filing_availability_event_study(prices, forward, filings)[2]
    changed = filing_availability_event_study(prices, altered, filings)[2]

    pd.testing.assert_series_equal(
        original["abnormal_return_1m"], changed["abnormal_return_1m"]
    )


def test_events_after_available_price_history_are_excluded():
    prices, forward, filings = _fixture()
    filings = filings.iloc[[0]].copy()
    filings.loc[filings.index[0], "available_date"] = pd.Timestamp("2021-01-01")

    summary, monthly, panel = filing_availability_event_study(
        prices, forward, filings
    )

    assert summary.empty
    assert monthly.empty
    assert panel.empty


def test_event_study_rejects_nonmatching_price_and_return_axes():
    prices, forward, filings = _fixture()
    forward = forward.iloc[:, :-1]

    with pytest.raises(ValueError, match="identical axes"):
        filing_availability_event_study(prices, forward, filings)
