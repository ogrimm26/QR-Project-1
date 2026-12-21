"""Point-in-time signals from successive accounting filing vintages.

Later filings for an existing fiscal period are revision events. First
publications establish a baseline and are not counted as revisions. All event
features are timestamped by public availability, never by fiscal period end.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qr_project.fundamentals import validate_filings


REVISION_FIELDS = (
    "roa_revision_momentum",
    "roa_revision_acceleration",
    "book_equity_revision_momentum",
    "revision_count_lookback",
    "days_since_last_revision",
    "filing_age_days",
)


def _revision_events(filings: pd.DataFrame) -> pd.DataFrame:
    """Return one event per non-initial vintage, with changes vs prior vintage."""
    clean = validate_filings(filings)
    events: list[dict] = []
    for (asset, period_end), group in clean.groupby(
        ["asset", "fiscal_period_end"], sort=False
    ):
        previous = None
        for row in group.sort_values("available_date").itertuples(index=False):
            if previous is not None:
                current_assets = float(row.total_assets)
                previous_assets = float(previous.total_assets)
                current_roa = (
                    float(row.operating_income) / current_assets
                    if pd.notna(row.operating_income) and current_assets > 0
                    else np.nan
                )
                previous_roa = (
                    float(previous.operating_income) / previous_assets
                    if pd.notna(previous.operating_income) and previous_assets > 0
                    else np.nan
                )
                roa_change = (
                    current_roa - previous_roa
                    if np.isfinite(current_roa) and np.isfinite(previous_roa)
                    else np.nan
                )
                current_book = row.book_equity
                previous_book = previous.book_equity
                book_change = np.nan
                if (
                    pd.notna(current_book)
                    and pd.notna(previous_book)
                    and float(previous_book) > 0
                    and float(current_book) > 0
                ):
                    book_change = float(current_book) / float(previous_book) - 1.0
                changed = any(
                    np.isfinite(value) and abs(value) > 1e-12
                    for value in (roa_change, book_change)
                )
                if changed:
                    current_form = getattr(row, "form", None)
                    events.append({
                        "asset": asset,
                        "fiscal_period_end": period_end,
                        "available_date": row.available_date,
                        "previous_available_date": previous.available_date,
                        "roa_before": previous_roa,
                        "roa_after": current_roa,
                        "book_equity_before": previous.book_equity,
                        "book_equity_after": current_book,
                        "roa_revision": roa_change,
                        "book_equity_revision": book_change,
                        "previous_form": getattr(previous, "form", None),
                        "form": current_form,
                        "previous_accession": getattr(previous, "accession", None),
                        "accession": getattr(row, "accession", None),
                        "is_amendment_form": (
                            str(current_form).upper().endswith("/A")
                            if pd.notna(current_form) else False
                        ),
                    })
            previous = row
    return pd.DataFrame(events, columns=[
        "asset", "fiscal_period_end", "previous_available_date",
        "available_date", "roa_before", "roa_after",
        "book_equity_before", "book_equity_after", "roa_revision",
        "book_equity_revision", "previous_form", "form",
        "previous_accession", "accession", "is_amendment_form",
    ])


def revision_event_ledger(filings: pd.DataFrame) -> pd.DataFrame:
    """Return an auditable ledger of observed changes between adjacent vintages."""
    return _revision_events(validate_filings(filings))


def _all_followups_measurable(known_filings: pd.DataFrame) -> bool:
    """Whether every observed follow-up vintage compares on a tracked concept."""
    saw_followup = False
    for _, group in known_filings.groupby("fiscal_period_end", sort=False):
        vintages = group.sort_values("available_date")
        previous = None
        for row in vintages.itertuples(index=False):
            if previous is not None:
                current_roa = (
                    float(row.operating_income) / float(row.total_assets)
                    if pd.notna(row.operating_income) and float(row.total_assets) > 0
                    else np.nan
                )
                previous_roa = (
                    float(previous.operating_income) / float(previous.total_assets)
                    if pd.notna(previous.operating_income) and float(previous.total_assets) > 0
                    else np.nan
                )
                roa_comparable = np.isfinite(current_roa) and np.isfinite(previous_roa)
                book_comparable = (
                    pd.notna(row.book_equity)
                    and pd.notna(previous.book_equity)
                    and float(row.book_equity) > 0
                    and float(previous.book_equity) > 0
                )
                saw_followup = True
                if not (roa_comparable or book_comparable):
                    return False
            previous = row
    return saw_followup


def build_pit_revision_characteristics(
    prices: pd.DataFrame,
    filings: pd.DataFrame,
    *,
    lookback_days: int = 365,
    momentum_events: int = 4,
) -> dict[str, pd.DataFrame]:
    """Build filing-revision and freshness panels at each formation date.

    ROA revision momentum sums the latest momentum_events vintage-to-vintage
    ROA changes. Acceleration is the latest change minus the preceding change.
    Book-equity revision momentum sums log changes, so percentage revisions
    compound. Initial filings are excluded from revision counts and momentum,
    but they reset filing age. Missing concepts remain missing, not zero.
    """
    if (
        prices.empty
        or not prices.index.is_monotonic_increasing
        or prices.index.has_duplicates
    ):
        raise ValueError("prices must have a non-empty, unique increasing date index")
    if lookback_days < 1:
        raise ValueError("lookback_days must be positive")
    if momentum_events < 1:
        raise ValueError("momentum_events must be positive")

    clean = validate_filings(filings)
    events = _revision_events(clean)
    output = {
        name: pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        for name in REVISION_FIELDS
    }
    filings_by_asset = {
        asset: group.sort_values("available_date")
        for asset, group in clean.groupby("asset")
    }
    events_by_asset = {
        asset: group.sort_values("available_date")
        for asset, group in events.groupby("asset")
    }

    for date in prices.index:
        for asset in prices.columns:
            known_filings = pd.DataFrame()
            asset_filings = filings_by_asset.get(asset)
            if asset_filings is not None:
                known_filings = asset_filings.loc[
                    asset_filings["available_date"] <= date
                ]
                if not known_filings.empty:
                    latest_filing_date = known_filings["available_date"].max()
                    output["filing_age_days"].loc[date, asset] = (
                        date - latest_filing_date
                    ).days
                    output["revision_count_lookback"].loc[date, asset] = 0

            asset_events = events_by_asset.get(asset)
            known_events = (
                asset_events.loc[asset_events["available_date"] <= date]
                if asset_events is not None else pd.DataFrame()
            )
            if known_events.empty:
                if known_filings.empty:
                    continue
                # Zero means an observed filing history with no measurable
                # change. If a follow-up vintage exists but tracked concepts
                # cannot be compared, preserve missingness instead.
                has_followup = (
                    known_filings.groupby("fiscal_period_end").size().gt(1).any()
                )
                if has_followup and not _all_followups_measurable(known_filings):
                    output["revision_count_lookback"].loc[date, asset] = np.nan
                    continue
                output["roa_revision_momentum"].loc[date, asset] = 0.0
                output["roa_revision_acceleration"].loc[date, asset] = 0.0
                output["book_equity_revision_momentum"].loc[date, asset] = 0.0
                continue

            latest_revision_date = known_events["available_date"].max()
            output["days_since_last_revision"].loc[date, asset] = (
                date - latest_revision_date
            ).days
            recent_events = known_events.loc[
                known_events["available_date"]
                >= date - pd.Timedelta(days=lookback_days)
            ]
            output["revision_count_lookback"].loc[date, asset] = len(recent_events)

            roa_changes = known_events["roa_revision"].dropna().tail(
                momentum_events
            )
            if not roa_changes.empty:
                output["roa_revision_momentum"].loc[date, asset] = float(
                    roa_changes.sum()
                )
            # Multiple fiscal-period amendments can be published on the
            # same date. Aggregate those changes before calculating acceleration
            # so an arbitrary row order cannot create a false acceleration.
            roa_by_publication = (
                known_events.groupby("available_date")["roa_revision"]
                .sum(min_count=1)
                .dropna()
            )
            if len(roa_by_publication) >= 2:
                output["roa_revision_acceleration"].loc[date, asset] = float(
                    roa_by_publication.iloc[-1] - roa_by_publication.iloc[-2]
                )

            book_changes = known_events["book_equity_revision"].dropna().tail(
                momentum_events
            )
            if not book_changes.empty and (book_changes > -1.0).all():
                output["book_equity_revision_momentum"].loc[date, asset] = float(
                    np.log1p(book_changes).sum()
                )

    return output



def revision_coverage_summary(
    filings: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Summarise observed vintage depth without assuming provider completeness.

    The event rate uses all follow-up vintages as its denominator, including
    vintages whose tracked accounting concepts cannot be compared. It is
    therefore a conservative observed-change rate, not a true restatement rate.
    Optional filing-form counts describe supplied rows only.
    """
    clean = validate_filings(filings)
    period_counts = clean.groupby(["asset", "fiscal_period_end"]).size()
    asset_periods = period_counts.groupby(level="asset").agg(
        fiscal_periods="size",
        multi_vintage_periods=lambda values: int((values > 1).sum()),
        followup_vintages=lambda values: int((values - 1).clip(lower=0).sum()),
    )
    events = _revision_events(clean)
    event_counts = (
        events.groupby("asset").size()
        if not events.empty else pd.Series(dtype=int)
    )
    asset_summary = asset_periods.join(
        event_counts.rename("observed_changed_events"), how="left"
    ).fillna({"observed_changed_events": 0})
    asset_summary["filing_records"] = clean.groupby("asset").size()
    asset_summary["observed_change_rate"] = asset_summary[
        "observed_changed_events"
    ].div(asset_summary["followup_vintages"].replace(0, np.nan))
    asset_summary = asset_summary.reset_index()

    followups = int((period_counts - 1).clip(lower=0).sum())
    changed_events = int(len(events))
    summary = pd.Series({
        "assets": int(clean["asset"].nunique()),
        "filing_records": int(len(clean)),
        "asset_periods": int(len(period_counts)),
        "multi_vintage_periods": int((period_counts > 1).sum()),
        "share_multi_vintage_periods": float((period_counts > 1).mean()),
        "followup_vintages": followups,
        "observed_changed_events": changed_events,
        "observed_change_rate_per_followup_vintage": (
            changed_events / followups if followups else np.nan
        ),
    }, name="value")

    if "form" in clean.columns:
        followups_by_form: dict[str, int] = {}
        for _, group in clean.groupby(
            ["asset", "fiscal_period_end"], sort=False
        ):
            ordered = group.sort_values("available_date")
            for row in ordered.iloc[1:].itertuples(index=False):
                form = getattr(row, "form", None)
                form = str(form) if pd.notna(form) else "Unknown"
                followups_by_form[form] = followups_by_form.get(form, 0) + 1

        filing_counts = clean["form"].fillna("Unknown").astype(str).value_counts()
        event_forms = events["form"].fillna("Unknown").astype(str)
        changed_by_form = event_forms.value_counts()
        amended_by_form = event_forms.loc[
            event_forms.str.upper().str.endswith("/A")
        ].value_counts()
        form_index = sorted(
            set(filing_counts.index)
            | set(followups_by_form)
            | set(changed_by_form.index)
        )
        form_summary = pd.DataFrame(index=pd.Index(form_index, name="form"))
        form_summary["filing_records"] = filing_counts.reindex(form_index).fillna(0)
        form_summary["followup_vintages"] = pd.Series(
            followups_by_form
        ).reindex(form_index).fillna(0)
        form_summary["observed_changed_events"] = changed_by_form.reindex(
            form_index
        ).fillna(0)
        form_summary["amended_form_changed_events"] = amended_by_form.reindex(
            form_index
        ).fillna(0)
        form_summary["non_amended_form_changed_events"] = (
            form_summary["observed_changed_events"]
            - form_summary["amended_form_changed_events"]
        )
        form_summary["observed_change_rate"] = form_summary[
            "observed_changed_events"
        ].div(form_summary["followup_vintages"].replace(0, np.nan))
    else:
        form_summary = pd.DataFrame(
            columns=[
                "filing_records", "followup_vintages",
                "observed_changed_events", "amended_form_changed_events",
                "non_amended_form_changed_events", "observed_change_rate",
            ],
            index=pd.Index([], name="form"),
        )
    return summary, asset_summary, form_summary



def standardize_revision_characteristics(
    characteristics: dict[str, pd.DataFrame],
    *,
    clip: float = 3.0,
) -> dict[str, pd.DataFrame]:
    """Cross-sectionally z-score revision panels, mapping flat observed rows to 0.

    A flat cross-section has no ranking information, but its observed values
    are not missing. Keeping those observations at zero avoids silently
    shrinking the matched sample merely because no issuer revised in a month.
    """
    if not characteristics:
        raise ValueError("at least one revision characteristic is required")
    if clip <= 0:
        raise ValueError("clip must be positive")
    first = next(iter(characteristics.values()))
    output = {}
    for name, frame in characteristics.items():
        if not frame.index.equals(first.index) or not frame.columns.equals(
            first.columns
        ):
            raise ValueError("all revision characteristics must have identical axes")
        mean = frame.mean(axis=1)
        std = frame.std(axis=1, ddof=0).replace(0.0, 1.0)
        output[name] = frame.sub(mean, axis=0).div(std, axis=0).clip(
            -clip, clip
        ).where(frame.notna())
    return output
