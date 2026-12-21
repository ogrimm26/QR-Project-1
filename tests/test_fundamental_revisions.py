import numpy as np
import pandas as pd
import pytest

from qr_project.fundamental_revisions import (
    build_pit_revision_characteristics,
    revision_coverage_summary,
    revision_event_ledger,
    standardize_revision_characteristics,
)


def _filing(available, *, period_end="2019-12-31", roa_income=10.0,
            assets=100.0, book_equity=50.0, revision=0):
    return {
        "asset": "A",
        "fiscal_period_end": pd.Timestamp(period_end),
        "available_date": pd.Timestamp(available),
        "revision": revision,
        "book_equity": book_equity,
        "total_assets": assets,
        "revenue": 50.0,
        "gross_profit": 20.0,
        "operating_income": roa_income,
        "total_debt": 30.0,
        "shares_outstanding": 10.0,
    }


def _prices():
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    return pd.DataFrame({"A": np.full(len(dates), 10.0)}, index=dates)


def test_revision_features_only_become_available_on_revision_publication():
    prices = _prices()
    filings = pd.DataFrame([
        _filing("2020-02-15", roa_income=10.0, book_equity=50.0),
        _filing("2020-04-15", roa_income=20.0, book_equity=60.0, revision=1),
    ])

    features = build_pit_revision_characteristics(prices, filings)

    before_revision = prices.index[2]
    after_revision = prices.index[3]
    assert features["roa_revision_momentum"].loc[before_revision, "A"] == 0
    assert features["roa_revision_momentum"].loc[after_revision, "A"] == pytest.approx(0.1)
    assert features["book_equity_revision_momentum"].loc[after_revision, "A"] == pytest.approx(
        np.log(1.2)
    )
    assert features["revision_count_lookback"].loc[after_revision, "A"] == 1
    assert features["days_since_last_revision"].loc[after_revision, "A"] == 15


def test_revision_acceleration_uses_successive_vintage_changes():
    prices = _prices()
    filings = pd.DataFrame([
        _filing("2020-02-15", roa_income=10.0),
        _filing("2020-03-15", roa_income=15.0, revision=1),
        _filing("2020-04-15", roa_income=25.0, revision=2),
    ])

    features = build_pit_revision_characteristics(prices, filings)

    # ROA changes are +0.05 then +0.10; acceleration is +0.05.
    assert features["roa_revision_acceleration"].iloc[3, 0] == pytest.approx(0.05)
    assert features["roa_revision_momentum"].iloc[3, 0] == pytest.approx(0.15)


def test_same_day_revisions_do_not_create_order_dependent_acceleration():
    prices = _prices()
    filings = pd.DataFrame([
        _filing("2020-02-15", period_end="2019-12-31", roa_income=10.0),
        _filing("2020-03-15", period_end="2020-03-31", roa_income=20.0),
        _filing("2020-04-15", period_end="2019-12-31", roa_income=15.0, revision=1),
        _filing("2020-04-15", period_end="2020-03-31", roa_income=25.0, revision=1),
    ])

    features = build_pit_revision_characteristics(prices, filings)

    assert features["roa_revision_momentum"].iloc[3, 0] == pytest.approx(0.10)
    assert pd.isna(features["roa_revision_acceleration"].iloc[3, 0])


def test_first_publications_reset_filing_age_but_are_not_revision_events():
    prices = _prices()
    filings = pd.DataFrame([
        _filing("2020-02-15", period_end="2019-12-31"),
        _filing("2020-05-15", period_end="2020-03-31", revision=0),
    ])

    features = build_pit_revision_characteristics(prices, filings)

    assert features["filing_age_days"].iloc[4, 0] == 16
    assert pd.isna(features["days_since_last_revision"].iloc[4, 0])
    assert features["revision_count_lookback"].iloc[4, 0] == 0


def test_revision_count_respects_configured_availability_lookback():
    prices = _prices()
    filings = pd.DataFrame([
        _filing("2020-02-15"),
        _filing("2020-03-15", roa_income=12.0, revision=1),
    ])

    features = build_pit_revision_characteristics(
        prices, filings, lookback_days=30
    )

    assert features["revision_count_lookback"].iloc[2, 0] == 1
    assert features["revision_count_lookback"].iloc[3, 0] == 0


def test_missing_accounting_concepts_do_not_become_zero_revision_signals():
    prices = _prices()
    original = _filing("2020-02-15")
    revised = _filing("2020-04-15", roa_income=12.0, book_equity=np.nan, revision=1)
    original["operating_income"] = np.nan
    original["book_equity"] = np.nan
    filings = pd.DataFrame([original, revised])

    features = build_pit_revision_characteristics(prices, filings)

    assert pd.isna(features["roa_revision_momentum"].iloc[3, 0])
    assert pd.isna(features["book_equity_revision_momentum"].iloc[3, 0])
    # A later vintage is not a measurable revision when prior values are absent.
    assert pd.isna(features["revision_count_lookback"].iloc[3, 0])


def test_unmeasurable_book_equity_is_not_imputed_as_zero_revision():
    prices = _prices()
    original = _filing("2020-02-15", book_equity=np.nan)
    revised = _filing("2020-04-15", book_equity=55.0, revision=1)

    features = build_pit_revision_characteristics(
        prices, pd.DataFrame([original, revised])
    )

    assert features["roa_revision_momentum"].iloc[3, 0] == 0
    assert pd.isna(features["book_equity_revision_momentum"].iloc[3, 0])
    assert features["revision_count_lookback"].iloc[3, 0] == 0
    assert pd.isna(features["days_since_last_revision"].iloc[3, 0])


def test_invalid_lookback_and_momentum_windows_are_rejected():
    prices = _prices()
    filings = pd.DataFrame([_filing("2020-02-15")])

    with pytest.raises(ValueError, match="lookback_days"):
        build_pit_revision_characteristics(prices, filings, lookback_days=0)
    with pytest.raises(ValueError, match="momentum_events"):
        build_pit_revision_characteristics(prices, filings, momentum_events=0)


def test_price_formation_index_must_be_unique_and_ordered():
    prices = _prices().iloc[[1, 0]]
    filings = pd.DataFrame([_filing("2020-02-15")])

    with pytest.raises(ValueError, match="unique increasing"):
        build_pit_revision_characteristics(prices, filings)



def test_identical_comparative_republication_is_not_a_revision():
    prices = _prices()
    original = _filing("2020-02-15")
    repeated = _filing("2020-04-15", revision=1)

    features = build_pit_revision_characteristics(
        prices, pd.DataFrame([original, repeated])
    )

    assert features["filing_age_days"].iloc[3, 0] == 15
    assert features["revision_count_lookback"].iloc[3, 0] == 0
    assert pd.isna(features["days_since_last_revision"].iloc[3, 0])
    assert features["roa_revision_momentum"].iloc[3, 0] == 0
    assert features["book_equity_revision_momentum"].iloc[3, 0] == 0



def test_revision_activity_is_unknown_before_first_filing():
    prices = _prices()
    filings = pd.DataFrame([_filing("2020-02-15")])

    features = build_pit_revision_characteristics(prices, filings)

    assert pd.isna(features["roa_revision_momentum"].iloc[0, 0])
    assert pd.isna(features["book_equity_revision_momentum"].iloc[0, 0])
    assert pd.isna(features["revision_count_lookback"].iloc[0, 0])
    assert features["roa_revision_momentum"].iloc[1, 0] == 0



def test_revision_coverage_reports_vintage_depth_without_claiming_complete_restatements():
    filings = pd.DataFrame([
        _filing("2020-02-15"),
        _filing("2020-04-15", roa_income=12.0, revision=1),
        _filing("2020-03-15", period_end="2020-03-31"),
    ])
    filings["form"] = ["10-Q", "10-Q/A", "10-Q"]
    filings["accession"] = ["initial", "amended", "new-period"]

    summary, by_asset, by_form = revision_coverage_summary(filings)

    assert summary["assets"] == 1
    assert summary["asset_periods"] == 2
    assert summary["multi_vintage_periods"] == 1
    assert summary["followup_vintages"] == 1
    assert summary["observed_changed_events"] == 1
    assert by_asset.loc[0, "filing_records"] == 3
    assert by_form.loc["10-Q/A", "filing_records"] == 1
    assert by_form.loc["10-Q/A", "followup_vintages"] == 1
    assert by_form.loc["10-Q/A", "observed_changed_events"] == 1
    assert by_form.loc["10-Q/A", "amended_form_changed_events"] == 1
    ledger = revision_event_ledger(filings)
    assert len(ledger) == 1
    assert ledger.loc[0, "form"] == "10-Q/A"
    assert ledger.loc[0, "is_amendment_form"]
    assert ledger.loc[0, "previous_accession"] == "initial"
    assert ledger.loc[0, "accession"] == "amended"
    assert ledger.loc[0, "roa_revision"] == pytest.approx(0.02)
    assert summary["observed_change_rate_per_followup_vintage"] == 1.0



def test_revision_coverage_reports_unmeasurable_followup_vintages():
    original = _filing("2020-02-15", roa_income=np.nan, book_equity=np.nan)
    revised = _filing(
        "2020-04-15", roa_income=np.nan, book_equity=np.nan, revision=1
    )

    summary, by_asset, _ = revision_coverage_summary(
        pd.DataFrame([original, revised])
    )

    assert summary["followup_vintages"] == 1
    assert summary["measurable_followup_vintages"] == 0
    assert summary["unmeasurable_followup_vintages"] == 1
    assert summary["share_measurable_followup_vintages"] == 0
    assert pd.isna(
        summary["observed_change_rate_per_measurable_followup_vintage"]
    )
    assert by_asset.loc[0, "unmeasurable_followup_vintages"] == 1


def test_revision_standardization_keeps_flat_observed_cross_sections_as_zero():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    panel = pd.DataFrame(
        [[0.0, 0.0, 0.0], [1.0, np.nan, -1.0]],
        index=dates,
        columns=["A", "B", "C"],
    )

    standardized = standardize_revision_characteristics({"revision": panel})[
        "revision"
    ]

    assert standardized.iloc[0].tolist() == [0.0, 0.0, 0.0]
    assert pd.isna(standardized.iloc[1, 1])
    assert standardized.iloc[1, 0] == pytest.approx(1.0)
    assert standardized.iloc[1, 2] == pytest.approx(-1.0)
