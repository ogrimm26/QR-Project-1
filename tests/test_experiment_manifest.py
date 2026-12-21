import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from qr_project.experiment_manifest import (
    build_research_manifest,
    dataframe_fingerprint,
    manifest_to_json,
)


def _inputs():
    dates = pd.date_range("2021-01-31", periods=3, freq="ME")
    prices = pd.DataFrame(
        {"A": [10.0, 10.5, 11.0], "B": [20.0, 19.5, 20.5]},
        index=dates,
    )
    forward = prices.shift(-1).div(prices).sub(1.0)
    filings = pd.DataFrame([
        {
            "asset": "A", "fiscal_period_end": pd.Timestamp("2020-09-30"),
            "available_date": pd.Timestamp("2020-11-15"), "revision": 0,
        },
        {
            "asset": "A", "fiscal_period_end": pd.Timestamp("2020-09-30"),
            "available_date": pd.Timestamp("2021-01-15"), "revision": 1,
        },
    ])
    return prices, forward, filings


def test_dataframe_fingerprint_is_stable_and_sensitive_to_values():
    prices, _, _ = _inputs()

    assert dataframe_fingerprint(prices) == dataframe_fingerprint(prices.copy())
    changed = prices.copy()
    changed.iloc[0, 0] += 0.01
    assert dataframe_fingerprint(prices) != dataframe_fingerprint(changed)


def test_manifest_records_input_hashes_configuration_and_software():
    prices, forward, filings = _inputs()
    created = datetime(2026, 12, 21, 7, 0, tzinfo=timezone.utc)
    manifest = build_research_manifest(
        prices,
        forward,
        filings,
        data_source="SEC EDGAR",
        run_configuration={"universe": "explicit", "tickers": ["A", "B"]},
        model_configuration={"ridge_alpha": 10.0, "train_window": 60},
        code_revision="abc123",
        manifest_created_at=created,
    )

    assert manifest["input_snapshot"]["asset_count"] == 2
    assert manifest["input_snapshot"]["filing_record_count"] == 2
    assert manifest["input_snapshot"]["multi_vintage_asset_period_count"] == 1
    assert manifest["code_revision"] == "abc123"
    decoded = json.loads(manifest_to_json(manifest))
    assert decoded["data_source"] == "SEC EDGAR"
    assert decoded["software"]["pandas"] == pd.__version__


def test_manifest_redacts_credential_like_configuration_fields():
    prices, forward, filings = _inputs()
    manifest = build_research_manifest(
        prices,
        forward,
        filings,
        data_source="Sharadar",
        run_configuration={
            "universe": "explicit",
            "sharadar_api_key": "do-not-export",
            "nested": {"access_token": "also-secret"},
        },
        model_configuration={"ridge_alpha": 10.0},
    )

    serialized = manifest_to_json(manifest)
    assert "do-not-export" not in serialized
    assert "also-secret" not in serialized
    assert "[REDACTED]" in serialized


def test_manifest_rejects_naive_creation_timestamp_and_mismatched_axes():
    prices, forward, filings = _inputs()
    with pytest.raises(ValueError, match="timezone-aware"):
        build_research_manifest(
            prices,
            forward,
            filings,
            data_source="Synthetic",
            run_configuration={},
            model_configuration={},
            manifest_created_at=datetime(2026, 12, 21),
        )
    with pytest.raises(ValueError, match="identical axes"):
        build_research_manifest(
            prices,
            forward.iloc[:, :1],
            filings,
            data_source="Synthetic",
            run_configuration={},
            model_configuration={},
        )



def test_manifest_serialization_converts_nonfinite_results_to_json_null():
    prices, forward, filings = _inputs()
    manifest = build_research_manifest(
        prices,
        forward,
        filings,
        data_source="Synthetic",
        run_configuration={},
        model_configuration={},
        result_summary={"incremental_oos_r2": float("nan")},
    )

    decoded = json.loads(manifest_to_json(manifest))

    assert decoded["result_summary"]["incremental_oos_r2"] is None
    assert json.loads(manifest_to_json({"timestamp": pd.NaT}))["timestamp"] is None
