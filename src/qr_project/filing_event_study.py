"""Conservative monthly event study around public filing availability."""
from __future__ import annotations

import numpy as np
import pandas as pd

from qr_project.fundamental_revisions import revision_event_ledger
from qr_project.fundamentals import validate_filings
from qr_project.research import hac_mean_test


EVENT_PANEL_COLUMNS = [
    "asset", "formation_date", "event_type", "event_count",
    "first_available_date", "last_available_date",
    "first_accepted_at", "last_accepted_at", "fiscal_periods",
    "mean_roa_revision", "mean_book_equity_revision",
    "abnormal_return_1m", "abnormal_return_3m", "abnormal_return_6m",
    "asset_return_1m", "peer_return_1m",
]


def _event_rows(filings: pd.DataFrame) -> pd.DataFrame:
    clean = validate_filings(filings)
    first = (
        clean.sort_values("available_date")
        .drop_duplicates(["asset", "fiscal_period_end"], keep="first")
        .copy()
    )
    first["event_type"] = "First observed vintage"
    first["roa_revision"] = np.nan
    first["book_equity_revision"] = np.nan
    first["is_amendment_form"] = False

    changed = revision_event_ledger(clean)
    if not changed.empty:
        changed = changed.copy()
        changed["event_type"] = np.where(
            changed["is_amendment_form"],
            "Amendment",
            np.where(
                changed["form"].notna(),
                "Other changed vintage",
                "Changed vintage (form unknown)",
            ),
        )
    columns = [
        "asset", "fiscal_period_end", "available_date", "event_type",
        "roa_revision", "book_equity_revision", "form", "accession",
        "accepted_at", "is_amendment_form",
    ]
    first = first.reindex(columns=columns)
    changed = changed.reindex(columns=columns)
    return pd.concat([first, changed], ignore_index=True)


def _bh_adjust(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return [float("nan")] * len(values)
    safe = np.where(valid, values, 1.0)
    order = np.argsort(safe)
    ranked = safe[order] * len(safe) / np.arange(1, len(safe) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.full(len(values), np.nan)
    result[order] = np.minimum(adjusted, 1.0)
    result[~valid] = np.nan
    return result.tolist()


def filing_availability_event_study(
    prices: pd.DataFrame,
    forward_returns: pd.DataFrame,
    filings: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 3, 6),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Measure peer-adjusted returns after the first month-end strictly after filing.

    The event date is the conservative public-availability date. The first
    formation date is strictly later than that date, avoiding any assumption
    that a filing available on a month-end was public before the close. Returns
    then run from that formation date forward. Peer returns are equal-weighted
    and exclude the event security itself.

    This is a descriptive event-timing study, not a causal announcement test:
    first observed vintages are not earnings surprises and may not be the
    issuer's first-ever filing when provider history is incomplete. Overlapping events may
    share subsequent return windows. Returns are aggregated to one observation
    per security, formation month and event type before inference.
    """
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must use a DatetimeIndex")
    if (
        prices.empty
        or not prices.index.is_monotonic_increasing
        or prices.index.has_duplicates
        or prices.index.to_period("M").has_duplicates
        or prices.columns.has_duplicates
    ):
        raise ValueError("prices must have non-empty, unique increasing monthly axes")
    if not prices.index.equals(forward_returns.index) or not prices.columns.equals(
        forward_returns.columns
    ):
        raise ValueError("prices and forward_returns must have identical axes")
    if not horizons or any(
        not isinstance(horizon, int) or horizon < 1 for horizon in horizons
    ):
        raise ValueError("horizons must be positive integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be unique")

    events = _event_rows(filings)
    if events.empty:
        empty = pd.DataFrame(columns=EVENT_PANEL_COLUMNS)
        return pd.DataFrame(), pd.DataFrame(), empty

    date_positions = {date: i for i, date in enumerate(prices.index)}
    rows = []
    for event in events.itertuples(index=False):
        if event.asset not in prices.columns:
            continue
        # Strictly greater: filing availability on a month-end is not assumed
        # to precede that day's closing price or portfolio formation.
        future_dates = prices.index[prices.index > event.available_date]
        if len(future_dates) == 0:
            continue
        formation_date = future_dates[0]
        start = date_positions[formation_date]
        row = {
            "asset": event.asset,
            "formation_date": formation_date,
            "event_type": event.event_type,
            "first_available_date": event.available_date,
            "last_available_date": event.available_date,
            "first_accepted_at": event.accepted_at,
            "last_accepted_at": event.accepted_at,
            "fiscal_periods": 1,
            "roa_revision": event.roa_revision,
            "book_equity_revision": event.book_equity_revision,
        }
        for horizon in horizons:
            end = start + horizon
            if end >= len(prices.index):
                row[f"asset_return_{horizon}m"] = np.nan
                row[f"peer_return_{horizon}m"] = np.nan
                row[f"abnormal_return_{horizon}m"] = np.nan
                continue
            asset_path = forward_returns.iloc[start:end][event.asset]
            if len(asset_path) != horizon or not np.isfinite(asset_path).all():
                asset_return = np.nan
            else:
                asset_return = float(np.prod(1.0 + asset_path.to_numpy()) - 1.0)

            peer_panel = forward_returns.iloc[start:end].drop(
                columns=[event.asset]
            )
            peer_monthly = peer_panel.mean(axis=1)
            peer_counts = peer_panel.count(axis=1)
            if (
                peer_panel.empty
                or (peer_counts < 2).any()
                or not np.isfinite(peer_monthly.to_numpy()).all()
            ):
                peer_return = np.nan
            else:
                peer_return = float(np.prod(1.0 + peer_monthly.to_numpy()) - 1.0)

            row[f"asset_return_{horizon}m"] = asset_return
            row[f"peer_return_{horizon}m"] = peer_return
            row[f"abnormal_return_{horizon}m"] = (
                asset_return - peer_return
                if np.isfinite(asset_return) and np.isfinite(peer_return)
                else np.nan
            )
        rows.append(row)

    raw_panel = pd.DataFrame(rows)
    if raw_panel.empty:
        empty = pd.DataFrame(columns=EVENT_PANEL_COLUMNS)
        return pd.DataFrame(), pd.DataFrame(), empty

    # Multiple filings for the same security in one formation month share the
    # same return outcome. Keep one asset-month outcome but retain event count
    # and mean revision magnitude as separate event-level descriptors.
    aggregation = {
        "first_available_date": "min",
        "last_available_date": "max",
        "first_accepted_at": "min",
        "last_accepted_at": "max",
        "fiscal_periods": "sum",
        "roa_revision": "mean",
        "book_equity_revision": "mean",
    }
    for horizon in horizons:
        aggregation[f"asset_return_{horizon}m"] = "first"
        aggregation[f"peer_return_{horizon}m"] = "first"
        aggregation[f"abnormal_return_{horizon}m"] = "first"
    panel = (
        raw_panel.groupby(["asset", "formation_date", "event_type"], as_index=False)
        .agg(aggregation)
        .rename(columns={
            "roa_revision": "mean_roa_revision",
            "book_equity_revision": "mean_book_equity_revision",
        })
    )
    counts = raw_panel.groupby(
        ["asset", "formation_date", "event_type"]
    ).size().rename("event_count").reset_index()
    panel = panel.merge(
        counts, on=["asset", "formation_date", "event_type"], validate="one_to_one"
    )

    monthly = (
        panel.groupby(["formation_date", "event_type"])
        .agg(
            **{
                f"mean_abnormal_{h}m": (f"abnormal_return_{h}m", "mean")
                for h in horizons
            },
            event_asset_months=("asset", "nunique"),
            events=("event_count", "sum"),
        )
        .sort_index()
    )

    summary_rows = []
    for event_type, group in panel.groupby("event_type"):
        monthly_type = monthly.xs(event_type, level="event_type")
        row = {
            "Event type": event_type,
            "Events": int(group["event_count"].sum()),
            "Asset-months": int(len(group)),
            "Event months": int(
                monthly_type[f"mean_abnormal_{horizons[0]}m"].notna().sum()
            ),
        }
        for horizon in horizons:
            monthly_column = f"mean_abnormal_{horizon}m"
            sample = monthly_type[monthly_column].dropna()
            row[f"Mean abnormal {horizon}m"] = (
                float(sample.mean()) if len(sample) else np.nan
            )
            row[f"HAC t-stat {horizon}m"] = np.nan
            row[f"HAC p-value {horizon}m"] = np.nan
            if len(sample) >= 5:
                periods = sample.index.to_period("M").asi8.astype(int)
                calendar_span = int(periods[-1] - periods[0] + 1)
                if calendar_span > 1:
                    automatic_lags = max(
                        1, int(4 * (calendar_span / 100) ** (2 / 9))
                    )
                    automatic_lags = min(automatic_lags, calendar_span - 1)
                    lags = max(automatic_lags, horizon - 1)
                    if lags < calendar_span:
                        test = hac_mean_test(sample, max_lags=lags)
                        row[f"HAC t-stat {horizon}m"] = float(test["t_stat"])
                        row[f"HAC p-value {horizon}m"] = float(test["p_value"])
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).set_index("Event type")
    p_columns = [f"HAC p-value {horizon}m" for horizon in horizons]
    p_values = [
        value
        for _, result in summary.iterrows()
        for value in result[p_columns].tolist()
    ]
    q_values = _bh_adjust(p_values)
    cursor = 0
    for column in p_columns:
        summary[f"BH q-value {column.removeprefix('HAC p-value ')}"] = np.nan
    for event_type in summary.index:
        for horizon in horizons:
            column = f"BH q-value {horizon}m"
            summary.loc[event_type, column] = q_values[cursor]
            cursor += 1
    return summary, monthly, panel
