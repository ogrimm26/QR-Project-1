"""SEC EDGAR company-facts adapter with filing-date-aware vintages.

This adapter uses the public data.sec.gov APIs. It is intentionally explicit
about the limitations of the Company Facts feed: it exposes reported facts and
their filing dates/accession numbers, but is not a complete restatement archive.
"""
from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

# Standard US-GAAP tags, ordered by preferred specificity/availability.
CONCEPTS = {
    "book_equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "total_assets": ("Assets",),
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "total_debt": ("LongTermDebtAndFinanceLeaseObligationsCurrent", "LongTermDebtCurrent"),
    "long_term_debt_noncurrent": ("LongTermDebtAndFinanceLeaseObligationsNoncurrent", "LongTermDebtNoncurrent", "LongTermDebt"),
    "shares_outstanding": ("EntityCommonStockSharesOutstanding",),
}
DURATION_FIELDS = {"revenue", "gross_profit", "operating_income"}


def _get_json(url: str, user_agent: str, timeout: int = 30) -> dict:
    if not user_agent or "@" not in user_agent:
        raise ValueError("Provide a descriptive SEC User-Agent containing a contact email.")
    request = Request(
        url,
        headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(f"SEC request failed with HTTP {exc.code}: {url}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach SEC EDGAR: {exc.reason}") from exc


def resolve_tickers(tickers: list[str], user_agent: str) -> dict[str, str]:
    """Resolve ticker symbols to zero-padded 10-digit CIKs."""
    directory = _get_json(SEC_TICKERS_URL, user_agent)
    lookup = {
        str(item["ticker"]).upper(): str(item["cik_str"]).zfill(10)
        for item in directory.values()
    }
    requested = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
    missing = sorted(set(requested).difference(lookup))
    if missing:
        raise ValueError(f"Ticker(s) not found in SEC company directory: {', '.join(missing)}")
    return {ticker: lookup[ticker] for ticker in requested}


def _unit_for(units: dict, tag: str, field: str) -> list[dict]:
    if tag not in units:
        return []
    choices = units[tag]
    preferred = "shares" if field == "shares_outstanding" else "USD"
    return choices.get(preferred, next(iter(choices.values()), []))


def _period_value(
    facts: dict, tags: tuple[str, ...], field: str, accession: str, end: str,
    filed: str | None = None,
):
    """Find a fact for one accession/period; avoid silently mixing filings."""
    for tag in tags:
        for unit, observations in facts.get(tag, {}).get("units", {}).items():
            if field == "shares_outstanding":
                candidates = [
                    obs for obs in observations
                    if obs.get("accn") == accession and "start" not in obs
                    and (filed is None or obs.get("end", "") <= filed)
                ]
                candidates.sort(key=lambda obs: obs.get("end", ""))
            else:
                candidates = [
                    obs for obs in observations
                    if obs.get("accn") == accession and obs.get("end") == end
                ]
            if field in DURATION_FIELDS:
                candidates = [
                    obs for obs in candidates
                    if "start" in obs
                    and 70 <= (pd.Timestamp(obs["end"]) - pd.Timestamp(obs["start"])).days <= 110
                ]
                if not candidates:
                    candidates = [
                        obs for obs in observations
                        if obs.get("accn") == accession and obs.get("end") == end
                        and "start" in obs
                        and 330 <= (pd.Timestamp(obs["end"]) - pd.Timestamp(obs["start"])).days <= 400
                    ]
            else:
                candidates = [obs for obs in candidates if "start" not in obs]
            if candidates:
                candidates.sort(key=lambda obs: (obs.get("filed", ""), obs.get("fy", 0)))
                return float(candidates[-1]["val"])
    return None


def company_facts_to_filings(
    companyfacts: dict,
    ticker: str,
    *,
    submissions: dict | None = None,
    include_forms: tuple[str, ...] = ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"),
) -> pd.DataFrame:
    """Convert SEC Company Facts into the project's filing-vintage schema.

    Facts are joined only within the same accession number and fiscal end date.
    Quarterly duration facts are preferred; annual duration facts are retained
    when no quarterly fact exists for an accession.
    """
    namespaces = companyfacts.get("facts", {})
    facts_root = {
        **namespaces.get("dei", {}),
        **namespaces.get("us-gaap", {}),
    }
    if not facts_root:
        raise ValueError(f"No standard US-GAAP company facts found for {ticker}")

    accepted_by_accession = {}
    if submissions is not None:
        recent = submissions.get("filings", {}).get("recent", {})
        accession_numbers = recent.get("accessionNumber", [])
        acceptance_times = recent.get("acceptanceDateTime", [])
        for accession, accepted_at in zip(
            accession_numbers, acceptance_times, strict=False
        ):
            accepted_by_accession[accession] = pd.to_datetime(
                accepted_at, utc=True, errors="coerce"
            )

    # Gather accession/end pairs from all mapped concepts.
    filings = {}
    for field, tags in CONCEPTS.items():
        for tag in tags:
            for unit_values in facts_root.get(tag, {}).get("units", {}).values():
                for obs in unit_values:
                    form = obs.get("form")
                    accession, end, filed = obs.get("accn"), obs.get("end"), obs.get("filed")
                    if form in include_forms and accession and end and filed:
                        key = (accession, end, filed)
                        filings.setdefault(key, {"form": form})

    rows = []
    for (accession, end, filed), metadata in sorted(filings.items(), key=lambda x: (x[0][2], x[0][1])):
        values = {}
        for field, tags in CONCEPTS.items():
            values[field] = _period_value(facts_root, tags, field, accession, end, filed)
        current_debt = values.pop("total_debt")
        noncurrent_debt = values.pop("long_term_debt_noncurrent")
        values["_debt_current"] = current_debt
        values["_debt_noncurrent"] = noncurrent_debt
        if all(value is None for value in values.values()):
            continue
        rows.append({
            "asset": ticker.upper(),
            "fiscal_period_end": pd.Timestamp(end),
            "filing_date": pd.Timestamp(filed),
            # Filing date has no intraday timestamp; use the next calendar day
            # to avoid assuming a filing was public before that day's close.
            "available_date": pd.Timestamp(filed) + pd.Timedelta(days=1),
            "accepted_at": accepted_by_accession.get(accession, pd.NaT),
            "revision": 0,  # assigned chronologically below per fiscal period
            "accession": accession,
            "form": metadata["form"],
            "sic": companyfacts.get("sic"),
            **values,
        })

    if not rows:
        raise ValueError(
            f"No supported XBRL filing observations found for {ticker}. "
            "The issuer may use non-standard tags or omit mapped concepts."
        )
    frame = pd.DataFrame(rows).sort_values(
        ["asset", "fiscal_period_end", "available_date", "accession"]
    ).drop_duplicates(["asset", "fiscal_period_end", "available_date"], keep="last")
    carried_fields = [
        "book_equity", "total_assets", "revenue", "gross_profit",
        "operating_income", "shares_outstanding",
        "_debt_current", "_debt_noncurrent",
    ]
    for field in carried_fields:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    # Amendments often contain only the concepts they change. Carry each
    # concept forward within its own fiscal-period vintage history, never
    # backward from a later filing. This preserves partial amendments without
    # pretending an omitted concept was restated.
    frame[carried_fields] = frame.groupby(
        ["asset", "fiscal_period_end"], sort=False
    )[carried_fields].ffill()
    frame["total_debt"] = frame[
        ["_debt_current", "_debt_noncurrent"]
    ].sum(axis=1, min_count=1)
    frame = frame.dropna(subset=["total_assets", "shares_outstanding"])
    frame = frame.loc[
        (frame["total_assets"] > 0) & (frame["shares_outstanding"] > 0)
    ].copy()
    frame = frame.drop(columns=["_debt_current", "_debt_noncurrent"])
    if frame.empty:
        raise ValueError(
            f"No usable supported XBRL filing observations found for {ticker}. "
            "The issuer may omit required denominator concepts."
        )
    frame["revision"] = frame.groupby(["asset", "fiscal_period_end"]).cumcount()
    return frame.reset_index(drop=True)


def fetch_sec_filings(
    tickers: list[str], *, user_agent: str | None = None, pause_seconds: float = 0.12
) -> pd.DataFrame:
    """Fetch point-in-time filing facts for a small ticker universe."""
    agent = user_agent or os.getenv("SEC_USER_AGENT", "")
    cik_map = resolve_tickers(tickers, agent)
    time.sleep(max(0.0, pause_seconds))
    frames = []
    for ticker, cik in cik_map.items():
        payload = _get_json(SEC_FACTS_URL.format(cik=cik), agent)
        time.sleep(max(0.0, pause_seconds))
        submissions = _get_json(SEC_SUBMISSIONS_URL.format(cik=cik), agent)
        frames.append(
            company_facts_to_filings(payload, ticker, submissions=submissions)
        )
        time.sleep(max(0.0, pause_seconds))
    return pd.concat(frames, ignore_index=True)


def fetch_monthly_price_panels(
    tickers: list[str], start: str, end: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return dividend-adjusted return prices and unadjusted market-cap prices."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies with pip install -e .") from exc

    symbols = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
    if not symbols:
        raise ValueError("Enter at least one ticker symbol.")
    downloaded = yf.download(
        symbols, start=start, end=end, auto_adjust=False, progress=False,
        group_by="column", threads=False,
    )
    if downloaded.empty:
        raise ValueError("No market prices returned. Check the tickers and date range.")
    if isinstance(downloaded.columns, pd.MultiIndex):
        adjusted = downloaded["Adj Close"]
        close = downloaded["Close"]
        if isinstance(adjusted, pd.Series):
            adjusted = adjusted.to_frame(name=symbols[0])
            close = close.to_frame(name=symbols[0])
    else:
        adjusted = downloaded[["Adj Close"]].rename(columns={"Adj Close": symbols[0]})
        close = downloaded[["Close"]].rename(columns={"Close": symbols[0]})

    def month_end(frame):
        return frame.dropna(how="all").sort_index().resample("ME").last().dropna(how="all")

    adjusted_monthly = month_end(adjusted)
    close_monthly = month_end(close)
    missing = sorted(set(symbols).difference(adjusted_monthly.columns))
    if missing:
        raise ValueError(f"Missing adjusted price history for: {', '.join(missing)}")
    adjusted_monthly = adjusted_monthly[symbols].dropna(how="any")
    close_monthly = close_monthly.reindex(adjusted_monthly.index)[symbols]
    return adjusted_monthly, close_monthly


def fetch_daily_dollar_volume(
    tickers: list[str], start: str, end: str
) -> pd.DataFrame:
    """Fetch daily unadjusted dollar volume (close × reported share volume)."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies with pip install -e .") from exc
    symbols = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    if not symbols:
        raise ValueError("At least one ticker is required.")
    downloaded = yf.download(
        symbols, start=start, end=end, auto_adjust=False, progress=False,
        group_by="column", threads=False,
    )
    if downloaded.empty:
        raise ValueError("No daily OHLCV observations returned for liquidity analysis.")
    if isinstance(downloaded.columns, pd.MultiIndex):
        close = downloaded["Close"]
        volume = downloaded["Volume"]
        if isinstance(close, pd.Series):
            close = close.to_frame(name=symbols[0])
            volume = volume.to_frame(name=symbols[0])
    else:
        close = downloaded[["Close"]].rename(columns={"Close": symbols[0]})
        volume = downloaded[["Volume"]].rename(columns={"Volume": symbols[0]})
    dollar_volume = close.mul(volume).replace([np.inf, -np.inf], np.nan)
    dollar_volume.index = pd.to_datetime(dollar_volume.index)
    return dollar_volume.sort_index().dropna(how="all")
