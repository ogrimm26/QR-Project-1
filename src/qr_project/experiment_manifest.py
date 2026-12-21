"""Reproducible experiment manifests and input-data fingerprints."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


def dataframe_fingerprint(frame: pd.DataFrame) -> str:
    """Return a stable SHA-256 fingerprint for a pandas input panel."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("fingerprint input must be a pandas DataFrame")
    metadata = {
        "columns": [str(column) for column in frame.columns],
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "index_names": [str(name) for name in frame.index.names],
        "index_type": type(frame.index).__name__,
        "shape": list(frame.shape),
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(metadata, sort_keys=True).encode("utf-8"))
    hashed_values = pd.util.hash_pandas_object(
        frame, index=True, categorize=True
    ).to_numpy(dtype="uint64")
    digest.update(hashed_values.tobytes())
    return digest.hexdigest()


def _redact_configuration(value: Any) -> Any:
    """Recursively redact credential-like configuration fields."""
    sensitive = ("api_key", "token", "secret", "password", "credential")
    if isinstance(value, dict):
        return {
            str(key): (
                "[REDACTED]"
                if any(term in str(key).lower() for term in sensitive)
                else _redact_configuration(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_configuration(item) for item in value]
    return value


def build_research_manifest(
    prices: pd.DataFrame,
    forward_returns: pd.DataFrame,
    filings: pd.DataFrame,
    *,
    data_source: str,
    run_configuration: dict[str, Any],
    model_configuration: dict[str, Any],
    result_summary: dict[str, Any] | None = None,
    code_revision: str | None = None,
    manifest_created_at: datetime | None = None,
) -> dict[str, Any]:
    """Create a JSON-serializable manifest without storing credentials or raw data."""
    if not prices.index.equals(forward_returns.index) or not prices.columns.equals(
        forward_returns.columns
    ):
        raise ValueError("prices and forward_returns must have identical axes")
    if not data_source.strip():
        raise ValueError("data_source must be non-empty")

    created = manifest_created_at or datetime.now(timezone.utc)
    if created.tzinfo is None:
        raise ValueError("manifest_created_at must be timezone-aware")

    asset_periods = (
        filings.groupby(["asset", "fiscal_period_end"]).size()
        if not filings.empty else pd.Series(dtype=int)
    )
    multiple_vintage_periods = int((asset_periods > 1).sum())
    snapshot = {
        "price_panel_sha256": dataframe_fingerprint(prices),
        "forward_return_panel_sha256": dataframe_fingerprint(forward_returns),
        "filing_panel_sha256": dataframe_fingerprint(filings),
        "formation_start": prices.index.min().isoformat() if len(prices) else None,
        "formation_end": prices.index.max().isoformat() if len(prices) else None,
        "asset_count": int(prices.shape[1]),
        "filing_record_count": int(len(filings)),
        "asset_period_count": int(len(asset_periods)),
        "multi_vintage_asset_period_count": multiple_vintage_periods,
    }
    return {
        "schema_version": "1.0",
        "experiment": "QR1 filing revision incremental-value study",
        "manifest_created_at_utc": created.astimezone(timezone.utc).isoformat(),
        "data_source": data_source,
        "data_availability_policy": (
            "Fiscal period end is valid time; SEC acceptance timestamps are retained "
            "when available, and available_date is the conservative public-time proxy. "
            "The SEC adapter applies a one-calendar-day lag after filingDate. "
            "Event study forms portfolios only at the first monthly formation date "
            "strictly after available_date."
        ),
        "input_snapshot": snapshot,
        "run_configuration": _redact_configuration(run_configuration),
        "model_configuration": _redact_configuration(model_configuration),
        "result_summary": _redact_configuration(result_summary or {}),
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "code_revision": code_revision or os.getenv("GITHUB_SHA", "unknown"),
        "limitations": [
            "Input hashes identify the exact panels but do not archive the source data.",
            "Provider vintage coverage may be incomplete; observed changes are not a complete restatement history.",
            "Synthetic filing vintages validate software mechanics, not empirical alpha.",
            "The filing event study is descriptive and not a causal announcement design.",
        ],
    }


def _json_safe(value: Any) -> Any:
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def manifest_to_json(manifest: dict[str, Any]) -> str:
    """Serialize a standards-compliant manifest deterministically."""
    return json.dumps(
        _json_safe(manifest), indent=2, sort_keys=True, allow_nan=False, default=str
    ) + "\n"
