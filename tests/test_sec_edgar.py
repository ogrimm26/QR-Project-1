import pandas as pd
import pytest

from qr_project.sec_edgar import company_facts_to_filings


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
    assert result.loc[0, "book_equity"] == pytest.approx(50.0)\n    assert result.loc[0, "sic"] == 7372


def test_company_facts_rejects_incomplete_required_concepts():
    payload = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [_obs(100)]}}}}}
    with pytest.raises(ValueError, match="No complete supported"):
        company_facts_to_filings(payload, "XYZ")
