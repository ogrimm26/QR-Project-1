import pandas as pd
import pytest

from qr_project import sharadar
from qr_project.backtest import equal_weight_benchmark, top_quantile_weights


def test_sharadar_filings_map_as_reported_vintages(monkeypatch):
    raw = pd.DataFrame([
        {
            "ticker": "ABC", "date": "2022-05-02", "reportperiod": "2022-03-31",
            "dimension": "ARQ", "equity": 50, "assets": 100, "revenue": 30,
            "gp": 12, "opinc": 5, "debtc": 10, "debtnc": 20, "sharesbas": 8,
        },
        {
            "ticker": "ABC", "date": "2022-06-01", "reportperiod": "2022-03-31",
            "dimension": "ARQ", "equity": 55, "assets": 105, "revenue": 32,
            "gp": 13, "opinc": 6, "debtc": 11, "debtnc": 19, "sharesbas": 8,
        },
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    result = sharadar.fetch_sharadar_filings(["abc"], api_key="sample")

    assert result["available_date"].tolist() == [
        pd.Timestamp("2022-05-03"), pd.Timestamp("2022-06-02")
    ]
    assert result["revision"].tolist() == [0, 1]
    assert result.loc[1, "total_debt"] == pytest.approx(30.0)
    assert result.loc[1, "book_equity"] == pytest.approx(55.0)
    assert result.loc[0, "fiscal_period_end"] == pd.Timestamp("2022-03-31")


def test_sharadar_filings_reject_invalid_dimension():
    with pytest.raises(ValueError, match="dimension"):
        sharadar.fetch_sharadar_filings(["ABC"], dimension="MRQ", api_key="sample")


def test_sharadar_prices_keep_adjusted_and_unadjusted_series_separate(monkeypatch):
    raw = pd.DataFrame([
        {"ticker": "ABC", "date": "2020-01-30", "closeadj": 9.0, "closeunadj": 10.0},
        {"ticker": "ABC", "date": "2020-01-31", "closeadj": 9.5, "closeunadj": 11.0},
        {"ticker": "ABC", "date": "2020-02-28", "closeadj": 10.0, "closeunadj": 12.0},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    returns_prices, market_prices = sharadar.fetch_sharadar_monthly_price_panels(
        ["ABC"], "2020-01-01", "2020-02-29", api_key="sample"
    )

    assert returns_prices.iloc[0, 0] == pytest.approx(9.5)
    assert market_prices.iloc[0, 0] == pytest.approx(11.0)
    assert returns_prices.iloc[1, 0] == pytest.approx(10.0)
    assert market_prices.iloc[1, 0] == pytest.approx(12.0)


def test_sp500_membership_replays_effective_additions_and_removals():
    events = pd.DataFrame([
        {"date": "2020-03-31", "ticker": "AAA", "action": "historical"},
        {"date": "2020-03-31", "ticker": "BBB", "action": "historical"},
        {"date": "2020-05-01", "ticker": "CCC", "action": "added"},
        {"date": "2020-06-15", "ticker": "AAA", "action": "removed"},
        {"date": "2020-06-30", "ticker": "BBB", "action": "historical"},
        {"date": "2020-06-30", "ticker": "CCC", "action": "historical"},
    ])

    assert sharadar.sp500_members_as_of(events, "2020-06-01") == {"AAA", "BBB", "CCC"}
    assert sharadar.sp500_members_as_of(events, "2020-06-20") == {"BBB", "CCC"}
    assert sharadar.sp500_members_as_of(events, "2020-06-30") == {"BBB", "CCC"}


def test_sp500_membership_requires_a_historical_anchor():
    events = pd.DataFrame([
        {"date": "2020-05-01", "ticker": "CCC", "action": "added"}
    ])
    with pytest.raises(ValueError, match="No historical S&P 500 snapshot"):
        sharadar.sp500_members_as_of(events, "2020-06-01")


def test_api_key_is_required_unless_passed_or_configured(monkeypatch):
    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SHARADAR_API_KEY"):
        sharadar._api_key(None)
    assert sharadar._api_key("local-test") == "local-test"

def test_corporate_actions_normalise_delisting_records(monkeypatch):
    raw = pd.DataFrame([
        {"date": "2020-06-15", "ticker": "OLD", "action": "delisted",
         "value": 12.5, "contraticker": "NEW"},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    result = sharadar.fetch_sharadar_corporate_actions(
        "2020-01-01", "2020-12-31", api_key="sample"
    )

    assert result.loc[0, "date"] == pd.Timestamp("2020-06-15")
    assert result.loc[0, "action"] == "delisted"
    assert result.loc[0, "ticker"] == "OLD"

def test_sp500_membership_mask_is_point_in_time():
    events = pd.DataFrame([
        {"date": "2020-03-31", "ticker": "AAA", "action": "historical"},
        {"date": "2020-03-31", "ticker": "BBB", "action": "historical"},
        {"date": "2020-05-01", "ticker": "CCC", "action": "added"},
        {"date": "2020-06-15", "ticker": "AAA", "action": "removed"},
    ])
    dates = pd.to_datetime(["2020-04-30", "2020-05-31", "2020-06-30"])
    mask = sharadar.sp500_membership_mask(dates, ["AAA", "BBB", "CCC"], events)

    assert mask.loc[dates[0]].to_dict() == {"AAA": True, "BBB": True, "CCC": False}
    assert mask.loc[dates[1]].to_dict() == {"AAA": True, "BBB": True, "CCC": True}
    assert mask.loc[dates[2]].to_dict() == {"AAA": False, "BBB": True, "CCC": True}


def test_top_quantile_weights_excludes_non_members_at_formation():
    dates = pd.to_datetime(["2020-01-31"])
    signal = pd.DataFrame([[100.0, 2.0, 1.0]], index=dates, columns=["OUT", "A", "B"])
    eligible = pd.DataFrame([[False, True, True]], index=dates, columns=signal.columns)

    weights = top_quantile_weights(signal, quantile=1.0, eligible=eligible)

    assert weights.loc[dates[0], "OUT"] == 0.0
    assert weights.loc[dates[0], "A"] == pytest.approx(0.5)
    assert weights.loc[dates[0], "B"] == pytest.approx(0.5)


def test_equal_weight_benchmark_respects_historical_universe():
    dates = pd.to_datetime(["2020-01-31"])
    returns = pd.DataFrame([[0.1, 0.2]], index=dates, columns=["MEMBER", "NONMEMBER"])
    eligible = pd.DataFrame([[True, False]], index=dates, columns=returns.columns)

    weights = equal_weight_benchmark(returns, eligible=eligible)

    assert weights.loc[dates[0], "MEMBER"] == pytest.approx(1.0)
    assert weights.loc[dates[0], "NONMEMBER"] == 0.0

def test_last_trade_liquidation_only_fills_returns_after_delisting_month():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    returns = pd.DataFrame(
        {"OLD": [float("nan"), -0.8, float("nan"), float("nan")]},
        index=dates,
    )
    actions = pd.DataFrame([
        {"date": "2020-02-14", "ticker": "OLD", "action": "delisted"}
    ])

    result = sharadar.apply_last_trade_liquidation(returns, actions)

    assert result.loc[dates[1], "OLD"] == pytest.approx(-0.8)
    assert result.loc[dates[2], "OLD"] == pytest.approx(0.0)
    assert result.loc[dates[3], "OLD"] == pytest.approx(0.0)


def test_last_trade_liquidation_does_not_hide_pre_delisting_gaps():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    returns = pd.DataFrame({"OLD": [float("nan"), float("nan"), float("nan")]}, index=dates)
    actions = pd.DataFrame([
        {"date": "2020-03-15", "ticker": "OLD", "action": "delisted"}
    ])

    result = sharadar.apply_last_trade_liquidation(returns, actions)

    assert pd.isna(result.loc[dates[1], "OLD"])

def test_price_panels_preserve_missing_history_for_ipo_and_delisted_names(monkeypatch):
    raw = pd.DataFrame([
        {"ticker": "ABC", "date": "2020-01-31", "closeadj": 10.0, "closeunadj": 10.0},
        {"ticker": "ABC", "date": "2020-02-28", "closeadj": 11.0, "closeunadj": 11.0},
        {"ticker": "ABC", "date": "2020-03-31", "closeadj": 12.0, "closeunadj": 12.0},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    adjusted, unadjusted = sharadar.fetch_sharadar_monthly_price_panels(
        ["ABC", "XYZ"], "2020-01-01", "2020-03-31", api_key="sample"
    )

    assert list(adjusted.columns) == ["ABC", "XYZ"]
    assert adjusted["ABC"].notna().all()
    assert adjusted["XYZ"].isna().all()
    assert unadjusted["XYZ"].isna().all()

def test_membership_mask_leaves_dates_before_first_snapshot_ineligible():
    events = pd.DataFrame([
        {"date": "2022-03-31", "ticker": "AAA", "action": "historical"},
        {"date": "2022-04-15", "ticker": "BBB", "action": "added"},
    ])
    dates = pd.to_datetime(["2022-02-28", "2022-03-31", "2022-04-30"])

    mask = sharadar.sp500_membership_mask(dates, ["AAA", "BBB"], events)

    assert not mask.loc[dates[0]].any()
    assert mask.loc[dates[1], "AAA"]
    assert not mask.loc[dates[1], "BBB"]
    assert mask.loc[dates[2], "AAA"]
    assert mask.loc[dates[2], "BBB"]

def test_terminal_event_mask_excludes_delisted_asset_from_last_trade_month_onward():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    eligible = pd.DataFrame({"OLD": [True, True, True, True]}, index=dates)
    actions = pd.DataFrame([
        {"date": "2020-02-14", "ticker": "OLD", "action": "delisted"}
    ])

    result = sharadar.apply_terminal_event_mask(eligible, actions)

    assert result["OLD"].tolist() == [True, False, False, False]

def test_sharadar_filings_keep_rows_with_missing_sector_specific_fields(monkeypatch):
    raw = pd.DataFrame([{
        "ticker": "BANK", "date": "2022-05-02", "reportperiod": "2022-03-31",
        "dimension": "ARQ", "equity": 50, "assets": 100, "revenue": 30,
        "gp": None, "opinc": None, "debtc": None, "debtnc": None, "sharesbas": 8,
    }])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    result = sharadar.fetch_sharadar_filings(["BANK"], api_key="sample")

    assert len(result) == 1
    assert pd.isna(result.loc[0, "gross_profit"])
    assert pd.isna(result.loc[0, "operating_income"])
    assert pd.isna(result.loc[0, "total_debt"])

def test_acquisition_cash_and_stock_consideration_are_included_in_terminal_return():
    event_date = pd.Timestamp("2020-06-15")
    month_end = pd.Timestamp("2020-06-30")
    returns = pd.DataFrame(
        {"OLD": [-0.2]},
        index=pd.DatetimeIndex([month_end]),
    )
    actions = pd.DataFrame([
        {"date": event_date, "ticker": "OLD", "action": "acquisitioncash",
         "value": 3.0, "contraticker": "NEW"},
        {"date": event_date, "ticker": "OLD", "action": "acquisitionstock",
         "value": 0.5, "contraticker": "NEW"},
    ])
    daily_closes = pd.DataFrame(
        {"OLD": [10.0], "NEW": [20.0]},
        index=pd.DatetimeIndex([event_date]),
    )

    result = sharadar.apply_acquisition_consideration(
        returns, actions, daily_closes
    )

    # (1 - 20%) * ((3 + 0.5 * 20) / 10) - 1 = 4%
    assert result.loc[month_end, "OLD"] == pytest.approx(0.04)
    assert returns.loc[month_end, "OLD"] == pytest.approx(-0.2)


def test_acquisition_stock_requires_acquirer_close_on_last_trade_date():
    event_date = pd.Timestamp("2020-06-15")
    month_end = pd.Timestamp("2020-06-30")
    returns = pd.DataFrame({"OLD": [-0.2]}, index=[month_end])
    actions = pd.DataFrame([
        {"date": event_date, "ticker": "OLD", "action": "acquisitionstock",
         "value": 0.5, "contraticker": "NEW"},
    ])
    daily_closes = pd.DataFrame(
        {"OLD": [10.0]}, index=pd.DatetimeIndex([event_date])
    )

    with pytest.raises(ValueError, match="missing acquisition-stock ratio or acquirer price"):
        sharadar.apply_acquisition_consideration(returns, actions, daily_closes)


def test_acquisition_events_exclude_security_from_subsequent_formations():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    eligible = pd.DataFrame({"OLD": [True, True, True]}, index=dates)
    actions = pd.DataFrame([
        {"date": "2020-02-14", "ticker": "OLD", "action": "acquisitionby"}
    ])

    result = sharadar.apply_terminal_event_mask(eligible, actions)

    assert result["OLD"].tolist() == [True, False, False]

def test_fetch_daily_unadjusted_closes_for_acquisition_valuation(monkeypatch):
    raw = pd.DataFrame([
        {"ticker": "OLD", "date": "2020-06-15", "closeunadj": 10.0},
        {"ticker": "NEW", "date": "2020-06-15", "closeunadj": 20.0},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    closes = sharadar.fetch_sharadar_daily_unadjusted_closes(
        ["OLD", "NEW"], "2020-01-01", "2020-12-31", api_key="sample"
    )

    assert closes.loc[pd.Timestamp("2020-06-15"), "OLD"] == pytest.approx(10.0)
    assert closes.loc[pd.Timestamp("2020-06-15"), "NEW"] == pytest.approx(20.0)


def test_permaticker_mapping_is_stable_and_filters_to_sep():
    master = pd.DataFrame([
        {"table": "stocks", "ticker": "ABC", "permaticker": 101, "category": "Domestic Common Stock"},
        {"table": "stocks", "ticker": "XYZ", "permaticker": 102, "category": "Domestic Common Stock Secondary Class"},
        {"table": "stocks", "ticker": "ADR", "permaticker": 103, "category": "ADR Common Stock Primary Class"},
        {"table": "SFP", "ticker": "ETF", "permaticker": 104, "category": "ETF"},
    ])

    mapping = sharadar.map_tickers_to_permatickers(["abc", "ADR"], master)
    universe = sharadar.common_stock_universe(master)

    assert mapping == {"ABC": "PT:101", "ADR": "PT:103"}
    assert universe["ticker"].tolist() == ["ABC", "ADR"]
    assert universe["asset_id"].tolist() == ["PT:101", "PT:103"]


def test_sharadar_price_panels_use_permaticker_columns(monkeypatch):
    raw = pd.DataFrame([
        {"ticker": "ABC", "date": "2020-01-31", "closeadj": 9.0, "closeunadj": 10.0},
        {"ticker": "ABC", "date": "2020-02-28", "closeadj": 10.0, "closeunadj": 11.0},
    ])
    master = pd.DataFrame([
        {"table": "stocks", "ticker": "ABC", "permaticker": 101},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    adjusted, unadjusted = sharadar.fetch_sharadar_monthly_price_panels(
        ["ABC"], "2020-01-01", "2020-02-29", api_key="sample",
        ticker_master=master,
    )

    assert adjusted.columns.tolist() == ["PT:101"]
    assert adjusted.iloc[-1, 0] == pytest.approx(10.0)
    assert unadjusted.columns.tolist() == ["PT:101"]


def test_sharadar_filings_use_permaticker_assets(monkeypatch):
    raw = pd.DataFrame([{
        "ticker": "ABC", "date": "2022-05-02", "reportperiod": "2022-03-31",
        "dimension": "ARQ", "equity": 50, "assets": 100, "revenue": 30,
        "gp": 12, "opinc": 5, "debtc": 10, "debtnc": 20, "sharesbas": 8,
    }])
    master = pd.DataFrame([
        {"table": "stocks", "ticker": "ABC", "permaticker": 101},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    filings = sharadar.fetch_sharadar_filings(
        ["ABC"], api_key="sample", ticker_master=master,
    )

    assert filings.loc[0, "asset"] == "PT:101"


def test_terminal_events_and_membership_replay_use_permatickers():
    master = pd.DataFrame([
        {"table": "stocks", "ticker": "OLD", "permaticker": 201},
        {"table": "stocks", "ticker": "NEW", "permaticker": 202},
    ])
    raw_events = pd.DataFrame([
        {"date": "2020-03-31", "ticker": "OLD", "action": "historical"},
        {"date": "2020-03-31", "ticker": "NEW", "action": "historical"},
        {"date": "2020-06-15", "ticker": "OLD", "action": "removed"},
    ])
    events = raw_events.copy()
    mapping = sharadar.map_tickers_to_permatickers(["OLD", "NEW"], master)
    events["asset_id"] = events["ticker"].map(mapping)
    dates = pd.to_datetime(["2020-04-30", "2020-06-30"])
    mask = sharadar.sp500_membership_mask(dates, ["PT:201", "PT:202"], events)

    assert mask.loc[dates[0], "PT:201"]
    assert not mask.loc[dates[1], "PT:201"]
    assert mask.loc[dates[1], "PT:202"]

    eligible = pd.DataFrame({"PT:201": [True, True]}, index=dates)
    actions = pd.DataFrame([{
        "date": "2020-05-15", "ticker": "OLD", "asset_id": "PT:201",
        "action": "delisted",
    }])
    terminal = sharadar.apply_terminal_event_mask(eligible, actions)
    assert terminal["PT:201"].tolist() == [True, False]


def test_acquisition_consideration_uses_stable_target_and_acquirer_ids():
    event_date = pd.Timestamp("2020-06-15")
    month_end = pd.Timestamp("2020-06-30")
    returns = pd.DataFrame({"PT:301": [-0.2]}, index=[month_end])
    actions = pd.DataFrame([
        {"date": event_date, "ticker": "OLD", "asset_id": "PT:301",
         "action": "acquisitioncash", "value": 3.0, "contraticker": "NEW",
         "contra_asset_id": "PT:302"},
        {"date": event_date, "ticker": "OLD", "asset_id": "PT:301",
         "action": "acquisitionstock", "value": 0.5, "contraticker": "NEW",
         "contra_asset_id": "PT:302"},
    ])
    daily_closes = pd.DataFrame(
        {"PT:301": [10.0], "PT:302": [20.0]},
        index=pd.DatetimeIndex([event_date]),
    )

    result = sharadar.apply_acquisition_consideration(returns, actions, daily_closes)

    assert result.loc[month_end, "PT:301"] == pytest.approx(0.04)


def test_corporate_action_fetch_maps_target_and_contra_tickers(monkeypatch):
    raw = pd.DataFrame([{
        "date": "2020-06-15", "ticker": "OLD", "action": "acquisitionstock",
        "value": 0.5, "contraticker": "NEW",
    }])
    master = pd.DataFrame([
        {"table": "stocks", "ticker": "OLD", "permaticker": 401},
        {"table": "stocks", "ticker": "NEW", "permaticker": 402},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    actions = sharadar.fetch_sharadar_corporate_actions(
        "2020-01-01", "2020-12-31", api_key="sample",
        tickers=["OLD"], ticker_master=master,
    )

    assert actions.loc[0, "asset_id"] == "PT:401"
    assert actions.loc[0, "contra_asset_id"] == "PT:402"


def test_sp500_membership_mapping_rejects_unmapped_constituents(monkeypatch):
    raw = pd.DataFrame([
        {"date": "2020-03-31", "ticker": "AAA", "action": "historical"},
        {"date": "2020-03-31", "ticker": "MISSING", "action": "historical"},
    ])
    master = pd.DataFrame([
        {"table": "stocks", "ticker": "AAA", "permaticker": 501},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    with pytest.raises(ValueError, match="membership tickers missing"):
        sharadar.fetch_sp500_membership_events(
            "2020-01-01", "2020-12-31", api_key="sample",
            ticker_master=master,
        )


def test_acquisition_mapping_rejects_unmapped_acquirer(monkeypatch):
    raw = pd.DataFrame([{
        "date": "2020-06-15", "ticker": "OLD", "action": "acquisitionstock",
        "value": 0.5, "contraticker": "NEW",
    }])
    master = pd.DataFrame([
        {"table": "stocks", "ticker": "OLD", "permaticker": 601},
    ])
    monkeypatch.setattr(sharadar, "_fetch_table", lambda *a, **k: raw.copy())

    with pytest.raises(ValueError, match="Acquirer tickers missing"):
        sharadar.fetch_sharadar_corporate_actions(
            "2020-01-01", "2020-12-31", api_key="sample",
            tickers=["OLD"], ticker_master=master,
        )
