"""Sharadar data adapter for survivorship-aware US equity research.

The adapter keeps provider-specific fields at the boundary and returns the
project's provider-neutral filing schema. API keys are read from the caller or
SHARADAR_API_KEY; the public test key is deliberately not assumed.
"""
from __future__ import annotations

import os
from io import StringIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

API_BASE = "https://api.sharadar.com/v1.0/data"
SAMPLE_API_KEY = "test-api-key"
PAGE_SIZE = 10_000
TICKER_BATCH_SIZE = 50
TERMINAL_ACTIONS = {
    "delisted", "regulatorydelisting", "voluntarydelisting",
    "bankruptcyliquidation", "acquisitionby", "acquisitioncash",
    "acquisitionstock", "acquisitionelectcash", "acquisitionelectstock",
    "mergerto",
}


def _ticker_batches(tickers: list[str], size: int = TICKER_BATCH_SIZE):
    for offset in range(0, len(tickers), size):
        yield tickers[offset:offset + size]

FUNDAMENTAL_FIELDS = (
    "ticker,date,reportperiod,dimension,equity,assets,revenue,gp,opinc,"
    "debtc,debtnc,sharesbas"
)
PRICE_FIELDS = "ticker,date,closeadj,closeunadj"
TICKER_FIELDS = (
    "table,permaticker,ticker,name,exchange,isdelisted,category,"
    "firstpricedate,lastpricedate,firstquarter,lastquarter"
)


def _api_key(api_key: str | None) -> str:
    key = (api_key or os.getenv("SHARADAR_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "Set SHARADAR_API_KEY or pass api_key. The public test key is "
            "available for a limited sample only."
        )
    return key


def _fetch_table(
    table: str,
    *,
    api_key: str | None,
    params: dict | None = None,
    timeout: int = 60,
    page_size: int = PAGE_SIZE,
) -> pd.DataFrame:
    """Fetch a complete filtered table, following Sharadar's limit/skip paging."""
    key = _api_key(api_key)
    query = dict(params or {})
    query.update({"api_key": key, "format": "csv", "limit": page_size})
    frames = []
    skip = 0
    while True:
        query["skip"] = skip
        url = f"{API_BASE}/{table}?{urlencode(query)}"
        request = Request(url, headers={"User-Agent": "QR-Project-1 research client"})
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = response.read().decode("utf-8-sig")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"Sharadar {table} request failed (HTTP {exc.code}): {detail}"
            ) from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach Sharadar: {exc.reason}") from exc

        if not payload.strip():
            break
        frame = pd.read_csv(StringIO(payload))
        if frame.empty:
            break
        frames.append(frame)
        if len(frame) < page_size:
            break
        skip += len(frame)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)


def fetch_ticker_master(
    *, api_key: str | None = None, table: str = "stocks"
) -> pd.DataFrame:
    """Return Sharadar's securities master for active and delisted securities.

    The tickers table is a current reference snapshot, not a historical
    point-in-time security master. firstpricedate/lastpricedate describe data
    coverage, not necessarily IPO/listing and delisting dates.
    """
    if table not in {"stocks", "fundamentals", "funds"}:
        raise ValueError("table must be stocks, fundamentals, or funds")
    return _fetch_table(
        "tickers",
        api_key=api_key,
        params={"table": table, "fields": TICKER_FIELDS, "sort": "ticker.asc"},
    )


def _permaticker_key(value) -> str:
    """Return a stable, namespaced security identifier."""
    if pd.isna(value):
        raise ValueError("Sharadar permaticker cannot be missing.")
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    token = str(int(numeric)) if pd.notna(numeric) and float(numeric).is_integer() else str(value).strip()
    return f"PT:{token}"


def _ticker_identity_map(ticker_master: pd.DataFrame) -> dict[str, str]:
    required = {"ticker", "permaticker"}
    missing = required.difference(ticker_master.columns)
    if missing:
        raise ValueError(f"ticker_master missing columns: {sorted(missing)}")
    master = ticker_master.copy()
    if "table" in master:
        master = master.loc[master["table"].astype(str).str.upper().eq("STOCKS")]
    master["ticker"] = master["ticker"].astype(str).str.upper().str.strip()
    master["asset_id"] = master["permaticker"].map(_permaticker_key)
    pairs = master[["ticker", "asset_id"]].drop_duplicates()
    conflicts = pairs.groupby("ticker")["asset_id"].nunique()
    if (conflicts > 1).any():
        bad = conflicts[conflicts > 1].index.tolist()[:5]
        raise ValueError(f"Ticker master maps symbols to multiple permatickers: {bad}")
    return pairs.drop_duplicates("ticker").set_index("ticker")["asset_id"].to_dict()


def map_tickers_to_permatickers(
    tickers: list[str], ticker_master: pd.DataFrame
) -> dict[str, str]:
    """Map current Sharadar ticker labels to stable security identifiers."""
    mapping = _ticker_identity_map(ticker_master)
    symbols = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    missing = sorted(set(symbols).difference(mapping))
    if missing:
        raise ValueError(f"Tickers missing from Sharadar SEP securities master: {missing[:10]}")
    return {symbol: mapping[symbol] for symbol in symbols}


def common_stock_universe(
    ticker_master: pd.DataFrame,
    *,
    include_adrs: bool = True,
    include_canadian: bool = True,
) -> pd.DataFrame:
    """Select active and delisted primary common-stock securities from SEP metadata."""
    required = {"ticker", "permaticker", "category"}
    missing = required.difference(ticker_master.columns)
    if missing:
        raise ValueError(f"ticker_master missing columns: {sorted(missing)}")
    frame = ticker_master.copy()
    if "table" in frame:
        frame = frame.loc[frame["table"].astype(str).str.upper().eq("STOCKS")]
    category = frame["category"].astype(str).str.lower()
    keep = category.str.contains("common stock", regex=False)
    keep &= ~category.str.contains("secondary class", regex=False)
    if not include_adrs:
        keep &= ~category.str.startswith("adr ")
    if not include_canadian:
        keep &= ~category.str.startswith("canadian ")
    frame = frame.loc[keep].copy()
    frame["ticker"] = frame["ticker"].astype(str).str.upper().str.strip()
    frame["asset_id"] = frame["permaticker"].map(_permaticker_key)
    return frame.drop_duplicates("asset_id").sort_values("ticker").reset_index(drop=True)


def _mapped_asset_column(
    frame: pd.DataFrame, ticker_master: pd.DataFrame, source: str, target: str
) -> pd.DataFrame:
    output = frame.copy()
    mapping = _ticker_identity_map(ticker_master)
    symbols = output[source].astype(str).str.upper().str.strip()
    output[target] = symbols.map(mapping)
    missing = output.loc[output[target].isna(), source].dropna().astype(str).unique()
    if len(missing):
        raise ValueError(
            f"Sharadar securities master has no permaticker for {source}: {missing[:10].tolist()}"
        )
    return output


def fetch_sharadar_filings(
    tickers: list[str],
    *,
    api_key: str | None = None,
    dimension: str = "ARQ",
    start: str | None = None,
    end: str | None = None,
    ticker_master: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fetch as-reported quarterly or annual filing vintages.

    Sharadar's AR dimensions are indexed by filing date and exclude subsequent
    restatements. A one-calendar-day conservative lag is applied because the
    API exposes a filing date, not an intraday public-availability timestamp.
    """
    dimension = dimension.upper()
    if dimension not in {"ARQ", "ARY", "ART"}:
        raise ValueError("dimension must be one of ARQ, ARY, ART")
    symbols = list(dict.fromkeys(
        str(t).strip().upper() for t in tickers if str(t).strip()
    ))
    if not symbols:
        raise ValueError("Enter at least one ticker symbol.")

    batches = []
    for batch in _ticker_batches(symbols):
        raw_batch = _fetch_table(
            "fundamentals",
            api_key=api_key,
            params={
                "ticker": ",".join(batch),
                "dimension": dimension,
                "fields": FUNDAMENTAL_FIELDS,
                **({"from": start} if start else {}),
                **({"to": end} if end else {}),
                "sort": "date.asc",
            },
        )
        if not raw_batch.empty:
            batches.append(raw_batch)
    if not batches:
        raise ValueError("Sharadar returned no fundamental observations.")
    raw = pd.concat(batches, ignore_index=True).drop_duplicates()

    required = {
        "ticker", "date", "reportperiod", "equity", "assets", "revenue",
        "gp", "opinc", "debtc", "debtnc", "sharesbas",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Sharadar fundamentals response missing: {sorted(missing)}")

    frame = raw.rename(columns={
        "ticker": "asset",
        "reportperiod": "fiscal_period_end",
        "equity": "book_equity",
        "assets": "total_assets",
        "gp": "gross_profit",
        "opinc": "operating_income",
        "sharesbas": "shares_outstanding",
    }).copy()
    frame["filing_date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["fiscal_period_end"] = pd.to_datetime(
        frame["fiscal_period_end"], errors="coerce"
    )
    frame["available_date"] = frame["filing_date"] + pd.Timedelta(days=1)
    debt_components = frame[["debtc", "debtnc"]].apply(
        pd.to_numeric, errors="coerce"
    )
    frame["total_debt"] = debt_components.sum(axis=1, min_count=1)
    numeric = [
        "book_equity", "total_assets", "revenue", "gross_profit",
        "operating_income", "total_debt", "shares_outstanding",
    ]
    for field in numeric:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    # Missing statement concepts are normal (e.g. gross profit for some
    # financial firms). Retain the filing when core denominators are present;
    # unavailable characteristics remain NaN downstream.
    frame = frame.dropna(subset=[
        "asset", "filing_date", "fiscal_period_end",
        "total_assets", "shares_outstanding",
    ])
    frame = frame.loc[frame["available_date"] >= frame["fiscal_period_end"]]
    frame["asset"] = frame["asset"].astype(str).str.upper()
    if ticker_master is not None:
        frame = _mapped_asset_column(frame, ticker_master, "asset", "asset")
    frame = frame.sort_values(
        ["asset", "fiscal_period_end", "available_date"]
    ).drop_duplicates(
        ["asset", "fiscal_period_end", "available_date"], keep="last"
    )
    frame["revision"] = frame.groupby(["asset", "fiscal_period_end"]).cumcount()
    if frame.empty:
        raise ValueError(
            "Sharadar returned no complete filing rows after schema/date validation."
        )
    return frame[[
        "asset", "fiscal_period_end", "filing_date", "available_date",
        "revision", "book_equity", "total_assets", "revenue", "gross_profit",
        "operating_income", "total_debt", "shares_outstanding",
    ]].reset_index(drop=True)


def fetch_sharadar_monthly_price_panels(
    tickers: list[str],
    start: str,
    end: str,
    *,
    api_key: str | None = None,
    ticker_master: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return dividend-adjusted return prices and unadjusted market prices."""
    symbols = list(dict.fromkeys(
        str(t).strip().upper() for t in tickers if str(t).strip()
    ))
    if not symbols:
        raise ValueError("Enter at least one ticker symbol.")
    batches = []
    for batch in _ticker_batches(symbols):
        raw_batch = _fetch_table(
            "stocks",
            api_key=api_key,
            params={
                "ticker": ",".join(batch),
                "from": start,
                "to": end,
                "fields": PRICE_FIELDS,
                "sort": "date.asc",
            },
        )
        if not raw_batch.empty:
            batches.append(raw_batch)
    if not batches:
        raise ValueError("Sharadar returned no stock-price observations.")
    raw = pd.concat(batches, ignore_index=True).drop_duplicates()
    required = {"ticker", "date", "closeadj", "closeunadj"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Sharadar prices response missing: {sorted(missing)}")
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw["closeadj"] = pd.to_numeric(raw["closeadj"], errors="coerce")
    raw["closeunadj"] = pd.to_numeric(raw["closeunadj"], errors="coerce")
    raw = raw.dropna(subset=["date", "ticker"])
    raw["ticker"] = raw["ticker"].astype(str).str.upper()
    panel_tickers = symbols
    panel_column = "ticker"
    if ticker_master is not None:
        raw = _mapped_asset_column(raw, ticker_master, "ticker", "asset_id")
        panel_tickers = list(map_tickers_to_permatickers(symbols, ticker_master).values())
        panel_column = "asset_id"
    adjusted = raw.pivot_table(
        index="date", columns=panel_column, values="closeadj", aggfunc="last"
    ).sort_index()
    unadjusted = raw.pivot_table(
        index="date", columns=panel_column, values="closeunadj", aggfunc="last"
    ).sort_index()

    def month_end(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.resample("ME").last().dropna(how="all")

    adjusted_monthly = month_end(adjusted)
    unadjusted_monthly = month_end(unadjusted)
    if adjusted_monthly.empty:
        raise ValueError("Sharadar returned no monthly adjusted prices.")
    month_ends = pd.date_range(
        pd.Timestamp(start).to_period("M").to_timestamp("M"),
        pd.Timestamp(end).to_period("M").to_timestamp("M"),
        freq="ME",
    )
    adjusted_monthly = adjusted_monthly.reindex(index=month_ends, columns=panel_tickers)
    unadjusted_monthly = unadjusted_monthly.reindex(index=month_ends, columns=panel_tickers)
    if adjusted_monthly.notna().sum().sum() == 0:
        raise ValueError("No adjusted prices fall within the requested date range.")
    # Preserve IPO and delisting gaps; do not invent returns by forward-filling.
    return adjusted_monthly, unadjusted_monthly




def fetch_sharadar_daily_unadjusted_closes(
    tickers: list[str],
    start: str,
    end: str,
    *,
    api_key: str | None = None,
    ticker_master: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fetch daily unadjusted closes needed to value acquisition consideration."""
    symbols = list(dict.fromkeys(
        str(t).strip().upper() for t in tickers if str(t).strip()
    ))
    if not symbols:
        return pd.DataFrame()
    frames = []
    for batch in _ticker_batches(symbols):
        raw = _fetch_table(
            "stocks",
            api_key=api_key,
            params={
                "ticker": ",".join(batch),
                "from": start,
                "to": end,
                "fields": "ticker,date,closeunadj",
                "sort": "date.asc",
            },
        )
        if not raw.empty:
            frames.append(raw)
    if not frames:
        return pd.DataFrame()
    prices = pd.concat(frames, ignore_index=True).drop_duplicates()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices["ticker"] = prices["ticker"].astype(str).str.upper()
    prices["closeunadj"] = pd.to_numeric(prices["closeunadj"], errors="coerce")
    prices = prices.dropna(subset=["date", "ticker", "closeunadj"])
    panel_column = "ticker"
    if ticker_master is not None:
        prices = _mapped_asset_column(prices, ticker_master, "ticker", "asset_id")
        panel_column = "asset_id"
    return prices.pivot_table(
        index="date", columns=panel_column, values="closeunadj", aggfunc="last"
    ).sort_index()


def apply_acquisition_consideration(
    returns: pd.DataFrame,
    corporate_actions: pd.DataFrame,
    daily_closes: pd.DataFrame,
) -> pd.DataFrame:
    """Replace target's last-trade close with documented cash/stock consideration.

    Cash is USD per target share. Stock consideration is a ratio of acquirer
    shares per target share, valued at the acquirer's unadjusted close on the
    target's last trade date. When both are supplied, the components are added.
    """
    required = {"date", "ticker", "action", "value", "contraticker"}
    if corporate_actions.empty:
        return returns.copy()
    missing = required.difference(corporate_actions.columns)
    if missing:
        raise ValueError(f"corporate_actions missing columns: {sorted(missing)}")
    output = returns.copy()
    actions = corporate_actions.copy()
    actions["date"] = pd.to_datetime(actions["date"], errors="coerce")
    actions["ticker"] = actions["ticker"].astype(str).str.upper()
    actions["action"] = actions["action"].astype(str).str.lower()
    actions["value"] = pd.to_numeric(actions["value"], errors="coerce")
    final_terms = actions.loc[
        actions["action"].isin(["acquisitioncash", "acquisitionstock"])
    ]
    security_column = "asset_id" if "asset_id" in actions.columns else "ticker"
    contra_column = "contra_asset_id" if "contra_asset_id" in actions.columns else "contraticker"
    if final_terms.empty:
        return output
    if daily_closes is None or daily_closes.empty:
        raise ValueError("daily unadjusted closes are required for acquisition consideration")
    for (ticker, event_date), group in final_terms.groupby([security_column, "date"]):
        if pd.isna(event_date) or pd.isna(ticker) or ticker not in returns.columns:
            continue
        target_price = (
            daily_closes.at[event_date, ticker]
            if event_date in daily_closes.index and ticker in daily_closes.columns
            else float("nan")
        )
        if pd.isna(target_price) or target_price <= 0:
            raise ValueError(
                f"missing target unadjusted close for {ticker} on acquisition date {event_date.date()}"
            )
        cash_rows = group.loc[group["action"] == "acquisitioncash", "value"]
        if cash_rows.notna().sum() != len(cash_rows):
            raise ValueError(
                f"missing final cash consideration for acquired security {ticker}"
            )
        cash = float(cash_rows.sum()) if not cash_rows.empty else 0.0
        stock_proceeds = 0.0
        stock_rows = group.loc[group["action"] == "acquisitionstock"]
        for row in stock_rows.itertuples(index=False):
            acquirer_value = getattr(row, contra_column)
            acquirer = str(acquirer_value) if pd.notna(acquirer_value) else str(row.contraticker).upper()
            if (
                pd.isna(row.value)
                or event_date not in daily_closes.index
                or acquirer not in daily_closes.columns
            ):
                raise ValueError(
                    f"missing acquisition-stock ratio or acquirer price for {ticker} -> {acquirer}"
                )
            acquirer_price = daily_closes.at[event_date, acquirer]
            if pd.isna(acquirer_price) or acquirer_price <= 0:
                raise ValueError(
                    f"missing acquirer unadjusted close for {acquirer} on {event_date.date()}"
                )
            stock_proceeds += float(row.value) * float(acquirer_price)
        proceeds = cash + stock_proceeds
        month_end = event_date.to_period("M").to_timestamp("M")
        if month_end not in output.index or pd.isna(output.at[month_end, ticker]):
            raise ValueError(
                f"missing last-trade monthly return for acquired security {ticker} in {month_end.date()}"
            )
        output.loc[month_end, ticker] = (
            (1.0 + output.loc[month_end, ticker]) * proceeds / target_price - 1.0
        )
    return output



def fetch_sharadar_corporate_actions(
    start: str,
    end: str,
    *,
    api_key: str | None = None,
    tickers: list[str] | None = None,
    ticker_master: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fetch delistings, ticker changes, splits, dividends and merger events."""
    start_date = pd.Timestamp(start).normalize()
    end_date = pd.Timestamp(end).normalize()
    if start_date > end_date:
        raise ValueError("start must not be after end")
    symbols = list(dict.fromkeys(
        str(t).strip().upper() for t in (tickers or []) if str(t).strip()
    ))
    batches = _ticker_batches(symbols) if symbols else [[]]
    frames = []
    for batch in batches:
        params = {
            "from": start_date.date().isoformat(),
            "to": end_date.date().isoformat(),
            "fields": "date,ticker,action,value,contraticker",
            "sort": "date.asc",
        }
        if batch:
            params["ticker"] = ",".join(batch)
        result = _fetch_table("actions", api_key=api_key, params=params)
        if not result.empty:
            frames.append(result)
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "action", "value", "contraticker"])
    actions = pd.concat(frames, ignore_index=True).drop_duplicates()
    actions["date"] = pd.to_datetime(actions["date"], errors="coerce")
    actions["ticker"] = actions["ticker"].astype(str).str.upper()
    actions["action"] = actions["action"].astype(str).str.lower()
    if ticker_master is not None:
        mapping = _ticker_identity_map(ticker_master)
        actions["asset_id"] = actions["ticker"].map(mapping)
        missing_targets = actions.loc[actions["asset_id"].isna(), "ticker"].dropna().unique()
        if len(missing_targets):
            raise ValueError(
                f"Corporate-action tickers missing from Sharadar securities master: {missing_targets[:10].tolist()}"
            )
        actions["contra_asset_id"] = (
            actions["contraticker"].astype(str).str.upper().map(mapping)
            if "contraticker" in actions else pd.NA
        )
        stock_terms = actions.loc[actions["action"].eq("acquisitionstock")]
        missing_acquirers = stock_terms.loc[
            stock_terms["contraticker"].notna() & stock_terms["contra_asset_id"].isna(),
            "contraticker",
        ].dropna().unique()
        if len(missing_acquirers):
            raise ValueError(
                f"Acquirer tickers missing from Sharadar securities master: {missing_acquirers[:10].tolist()}"
            )
    return actions.sort_values(["date", "ticker", "action"]).reset_index(drop=True)



def apply_last_trade_liquidation(
    returns: pd.DataFrame, corporate_actions: pd.DataFrame
) -> pd.DataFrame:
    """Treat a terminal security event as cash after its last-trade month.

    The observable return through the last monthly close is retained; subsequent
    missing returns become zero (cash). For acquisitions, call
    apply_acquisition_consideration first to replace the last-trade close with
    final cash/stock terms when available.
    """
    required = {"date", "ticker", "action"}
    if corporate_actions.empty:
        return returns.copy()
    missing = required.difference(corporate_actions.columns)
    if missing:
        raise ValueError(f"corporate_actions missing columns: {sorted(missing)}")
    output = returns.copy()
    events = corporate_actions.copy()
    events["date"] = pd.to_datetime(events["date"], errors="coerce")
    events["ticker"] = events["ticker"].astype(str).str.upper()
    events["action"] = events["action"].astype(str).str.lower()
    identity_column = "asset_id" if "asset_id" in events.columns else "ticker"
    for event in events.loc[events["action"].isin(TERMINAL_ACTIONS)].itertuples():
        asset = getattr(event, identity_column)
        if pd.isna(asset) or asset not in output.columns or pd.isna(event.date):
            continue
        last_trade_month = event.date.to_period("M").to_timestamp("M")
        after_last_trade = output.index > last_trade_month
        output.loc[after_last_trade, asset] = (
            output.loc[after_last_trade, asset].fillna(0.0)
        )
    return output



def apply_terminal_event_mask(
    eligible: pd.DataFrame, corporate_actions: pd.DataFrame
) -> pd.DataFrame:
    """Prevent new formation-date positions on/after a security's last trade month."""
    if corporate_actions.empty:
        return eligible.copy()
    required = {"date", "ticker", "action"}
    missing = required.difference(corporate_actions.columns)
    if missing:
        raise ValueError(f"corporate_actions missing columns: {sorted(missing)}")
    output = eligible.copy().astype(bool)
    events = corporate_actions.copy()
    events["date"] = pd.to_datetime(events["date"], errors="coerce")
    events["ticker"] = events["ticker"].astype(str).str.upper()
    events["action"] = events["action"].astype(str).str.lower()
    identity_column = "asset_id" if "asset_id" in events.columns else "ticker"
    for event in events.loc[events["action"].isin(TERMINAL_ACTIONS)].itertuples():
        asset = getattr(event, identity_column)
        if pd.isna(asset) or asset not in output.columns or pd.isna(event.date):
            continue
        last_trade_month = event.date.to_period("M").to_timestamp("M")
        output.loc[output.index >= last_trade_month, asset] = False
    return output


def fetch_sp500_membership_events(
    start: str,
    end: str,
    *,
    api_key: str | None = None,
    ticker_master: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fetch S&P 500 membership events and quarterly historical snapshots."""
    start_date = pd.Timestamp(start).normalize()
    end_date = pd.Timestamp(end).normalize()
    if start_date > end_date:
        raise ValueError("start must not be after end")
    # Include the prior quarter-end snapshot needed to anchor event replay.
    anchor_start = start_date - pd.Timedelta(days=100)
    events = _fetch_table(
        "sp500",
        api_key=api_key,
        params={
            "from": anchor_start.date().isoformat(),
            "to": end_date.date().isoformat(),
            "fields": "date,ticker,action,contraticker",
            "sort": "date.asc",
        },
    )
    required = {"date", "ticker", "action"}
    missing = required.difference(events.columns)
    if missing or events.empty:
        raise ValueError(
            "Sharadar returned no usable S&P 500 membership history."
            if events.empty else
            f"S&P 500 membership response missing columns: {sorted(missing)}"
        )
    if ticker_master is not None:
        mapping = _ticker_identity_map(ticker_master)
        events["asset_id"] = events["ticker"].astype(str).str.upper().map(mapping)
        unmapped = events.loc[events["asset_id"].isna(), "ticker"].dropna().unique()
        if len(unmapped):
            raise ValueError(
                f"S&P 500 membership tickers missing from Sharadar securities master: {unmapped[:10].tolist()}"
            )
        if not events["action"].astype(str).str.lower().eq("historical").any():
            raise ValueError("S&P 500 history could not be mapped to Sharadar permatickers.")
    return events


def sp500_members_as_of(
    events: pd.DataFrame, as_of: str | pd.Timestamp
) -> set[str]:
    """Reconstruct index membership at a date from snapshots plus effective events.

    Sharadar marks added/removed dates as effective membership dates. Quarterly
    historical rows are full snapshots and provide a stable replay anchor.
    """
    required = {"date", "ticker", "action"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"membership events missing columns: {sorted(missing)}")
    frame = events.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["action"] = frame["action"].astype(str).str.lower()
    identity_column = "asset_id" if "asset_id" in frame.columns else "ticker"
    frame[identity_column] = frame[identity_column].astype(str).str.upper()
    target = pd.Timestamp(as_of).normalize()
    snapshots = frame.loc[
        (frame["action"] == "historical") & (frame["date"] <= target)
    ]
    if snapshots.empty:
        raise ValueError(
            "No historical S&P 500 snapshot at or before the requested date."
        )
    anchor_date = snapshots["date"].max()
    members = set(snapshots.loc[
        snapshots["date"] == anchor_date, identity_column
    ])
    changes = frame.loc[
        (frame["date"] > anchor_date)
        & (frame["date"] <= target)
        & frame["action"].isin(["added", "removed"])
    ].sort_values(["date", "action", identity_column])
    for row in changes.itertuples(index=False):
        identity = getattr(row, identity_column)
        if row.action == "added":
            members.add(identity)
        elif row.action == "removed":
            members.discard(identity)
    return members



def sp500_membership_mask(
    formation_dates: pd.DatetimeIndex | list,
    tickers: list[str] | pd.Index,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Boolean eligibility panel: membership effective at each formation date."""
    dates = pd.DatetimeIndex(pd.to_datetime(formation_dates)).normalize()
    symbols = pd.Index([str(t).upper() for t in tickers])
    mask = pd.DataFrame(False, index=dates, columns=symbols)
    history = events.copy()
    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    snapshots = history.loc[
        history["action"].astype(str).str.lower().eq("historical"), "date"
    ].dropna()
    if snapshots.empty:
        raise ValueError("No historical S&P 500 snapshots were returned.")
    first_snapshot = snapshots.min()
    for date in dates:
        # A sample-key window may begin after the requested backtest start.
        # Do not invent membership before the first available full snapshot.
        if date < first_snapshot:
            continue
        members = sp500_members_as_of(history, date)
        mask.loc[date, symbols.intersection(list(members))] = True
    return mask


def fetch_sp500_universe_history(
    formation_dates: pd.DatetimeIndex | list,
    *,
    api_key: str | None = None,
    ticker_master: pd.DataFrame | None = None,
) -> dict[pd.Timestamp, set[str]]:
    """Return S&P 500 constituent sets keyed by each formation date."""
    dates = pd.DatetimeIndex(pd.to_datetime(formation_dates)).normalize().unique()
    if dates.empty:
        return {}
    events = fetch_sp500_membership_events(
        dates.min().date().isoformat(),
        dates.max().date().isoformat(),
        api_key=api_key,
        ticker_master=ticker_master,
    )
    identity_column = "asset_id" if "asset_id" in events.columns else "ticker"
    tickers = events[identity_column].dropna().astype(str).str.upper().unique()
    mask = sp500_membership_mask(dates, tickers, events)
    return {
        date: set(mask.columns[mask.loc[date]])
        for date in dates
    }


def fetch_sharadar_daily_dollar_volume(
    tickers: list[str],
    start: str,
    end: str,
    *,
    api_key: str | None = None,
    ticker_master: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fetch daily unadjusted dollar volume for point-in-time ADV estimates."""
    symbols = list(dict.fromkeys(
        str(t).strip().upper() for t in tickers if str(t).strip()
    ))
    if not symbols:
        raise ValueError("At least one ticker is required.")
    frames = []
    for batch in _ticker_batches(symbols):
        raw = _fetch_table(
            "stocks", api_key=api_key,
            params={
                "ticker": ",".join(batch), "from": start, "to": end,
                "fields": "ticker,date,closeunadj,volume", "sort": "date.asc",
            },
        )
        if not raw.empty:
            frames.append(raw)
    if not frames:
        raise ValueError("Sharadar returned no daily volume observations.")
    frame = pd.concat(frames, ignore_index=True).drop_duplicates()
    required = {"ticker", "date", "closeunadj", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Sharadar price response lacks required volume fields: {sorted(missing)}"
        )
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["closeunadj"] = pd.to_numeric(frame["closeunadj"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    frame["dollar_volume"] = frame["closeunadj"] * frame["volume"]
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["date", "ticker", "dollar_volume"]
    )
    frame = frame.loc[frame["dollar_volume"] >= 0]
    panel_column = "ticker"
    if ticker_master is not None:
        frame = _mapped_asset_column(frame, ticker_master, "ticker", "asset_id")
        panel_column = "asset_id"
    return frame.pivot_table(
        index="date", columns=panel_column, values="dollar_volume", aggfunc="sum"
    ).sort_index()
