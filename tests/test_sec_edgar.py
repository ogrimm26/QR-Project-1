import pandas as pd
import pytest

from qr_project.sec_edgar import company_facts_to_filings
from qr_project.fundamental_revisions import revision_event_ledger


def _obs(val, accession="0001", start=None):
    row = {"accn": accession, "end": "2023-03-31", "filed": "2023-05-01",
           "form": "10-Q", "val": val, "fy": 2023, "fp": "Q1"}
    if start:
        row["start"] = start
    return row


def test_company_facts_preserves_filing_date_and_accession_vintage():
    concepts = {
        "StockholdersEquity": {"units": {"USD": [_obs(50)]}},
        "Assets": {"units": {"USD": [_obs(100)]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {
            "units": {"USD": [_obs(30, start="2023-01-01")]}
        },
        "GrossProfit": {"units": {"USD": [_obs(12, start="2023-01-01")]}},
        "OperatingIncomeLoss": {"units": {"USD": [_obs(5, start="2023-01-01")]}},
        "LongTermDebtCurrent": {"units": {"USD": [_obs(20)]}},
    }
    dei = {
        "EntityCommonStockSharesOutstanding": {"units": {"shares": [{
            **_obs(10), "end": "2023-04-28"
        }]}},
    }
    payload = {"sic": 7372, "facts": {"dei": dei, "us-gaap": concepts}}
    result = company_facts_to_filings(payload, "XYZ")
    assert result.loc[0, "available_date"] == pd.Timestamp("2023-05-02")
    assert result.loc[0, "fiscal_period_end"] == pd.Timestamp("2023-03-31")
    assert result.loc[0, "total_debt"] == pytest.approx(20.0)
    assert result.loc[0, "book_equity"] == pytest.approx(50.0)
    assert result.loc[0, "sic"] == 7372


def test_company_facts_rejects_incomplete_required_concepts():
    payload = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [_obs(100)]}}}}}
    with pytest.raises(ValueError, match="No usable supported"):
        company_facts_to_filings(payload, "XYZ")



def test_company_facts_carries_forward_unchanged_concepts_in_partial_amendment():
    original = {
        "StockholdersEquity": {"units": {"USD": [_obs(50, accession="0001")]}},
        "Assets": {"units": {"USD": [_obs(100, accession="0001")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {
            "units": {"USD": [_obs(30, accession="0001", start="2023-01-01")]}
        },
        "GrossProfit": {"units": {"USD": [
            _obs(12, accession="0001", start="2023-01-01")
        ]}},
        "OperatingIncomeLoss": {"units": {"USD": [
            _obs(5, accession="0001", start="2023-01-01")
        ]}},
        "LongTermDebtCurrent": {"units": {"USD": [_obs(20, accession="0001")]}},
    }
    amendment = {
        "OperatingIncomeLoss": {"units": {"USD": [{
            **_obs(7, accession="0002", start="2023-01-01"),
            "filed": "2023-06-15", "form": "10-Q/A",
        }]}},
    }
    dei = {
        "EntityCommonStockSharesOutstanding": {"units": {"shares": [{
            **_obs(10, accession="0001"), "end": "2023-04-28"
        }]}},
    }
    # The initial accession supplies the baseline; the amendment supplies only
    # the changed duration concept. Unreported concepts must retain their
    # previous as-reported values, not cause the amendment to disappear.
    payload = {
        "sic": 7372,
        "facts": {
            "dei": dei,
            "us-gaap": {
                **original,
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            *original["OperatingIncomeLoss"]["units"]["USD"],
                            *amendment["OperatingIncomeLoss"]["units"]["USD"],
                        ]
                    }
                },
            },
        },
    }

    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": ["0001", "0002"],
                "acceptanceDateTime": [
                    "2023-05-01T15:30:00.000Z",
                    "2023-06-15T17:15:00.000Z",
                ],
            }
        }
    }
    filings = company_facts_to_filings(
        payload, "XYZ", submissions=submissions
    )
    events = revision_event_ledger(filings)

    assert filings["revision"].tolist() == [0, 1]
    assert filings.loc[1, "form"] == "10-Q/A"
    assert filings.loc[1, "book_equity"] == pytest.approx(50.0)
    assert filings.loc[1, "total_assets"] == pytest.approx(100.0)
    assert filings.loc[1, "revenue"] == pytest.approx(30.0)
    assert filings.loc[1, "operating_income"] == pytest.approx(7.0)
    assert filings.loc[1, "accepted_at"] == pd.Timestamp(
        "2023-06-15T17:15:00Z"
    )
    assert filings.loc[1, "available_date"] == pd.Timestamp("2023-06-16")
    assert len(events) == 1
    assert events.loc[0, "accepted_at"] == pd.Timestamp(
        "2023-06-15T17:15:00Z"
    )
    assert events.loc[0, "roa_revision"] == pytest.approx(0.02)
    assert events.loc[0, "is_amendment_form"]



def test_company_facts_partial_vintage_never_backfills_from_future_accession():
    initial = {
        "Assets": {"units": {"USD": [_obs(100, accession="0001")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {
            "units": {"USD": [_obs(30, accession="0001", start="2023-01-01")]}
        },
        "GrossProfit": {"units": {"USD": [
            _obs(12, accession="0001", start="2023-01-01")
        ]}},
        "OperatingIncomeLoss": {"units": {"USD": [
            _obs(5, accession="0001", start="2023-01-01")
        ]}},
        "LongTermDebtCurrent": {"units": {"USD": [_obs(20, accession="0001")]}},
    }
    later_equity = {
        "StockholdersEquity": {"units": {"USD": [{
            **_obs(55, accession="0002"),
            "filed": "2023-06-15", "form": "10-Q/A",
        }]}},
    }
    dei = {
        "EntityCommonStockSharesOutstanding": {"units": {"shares": [{
            **_obs(10, accession="0001"), "end": "2023-04-28"
        }]}},
    }
    payload = {
        "facts": {
            "dei": dei,
            "us-gaap": {**initial, **later_equity},
        }
    }

    filings = company_facts_to_filings(payload, "XYZ")

    assert len(filings) == 2
    assert pd.isna(filings.loc[0, "book_equity"])
    assert filings.loc[1, "book_equity"] == pytest.approx(55.0)
    assert filings.loc[0, "available_date"] < filings.loc[1, "available_date"]
