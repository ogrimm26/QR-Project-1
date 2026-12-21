import numpy as np
import pandas as pd
import pytest

from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.fundamentals import (
    build_pit_fundamental_characteristics, generate_synthetic_filings,
)
from qr_project.multifactor import build_characteristics, standardize_characteristics
from qr_project.network import build_network_characteristics
from qr_project.research import forward_returns
from qr_project.hypotheses import (
    SIGNAL_SPECS,
    build_hypothesis_features,
    evaluate_hypothesis_suite,
    run_hypothesis_suite,
    _hac_mean_irregular,
    _bh_adjust,
)


def _standardized(dates, assets, seed=11):
    rng = np.random.default_rng(seed)
    names = [
        "momentum_12_1", "reversal_1m", "low_volatility",
        "book_to_market", "gross_profitability", "asset_growth",
        "peer_momentum", "network_in_strength",
    ]
    return {
        name: pd.DataFrame(
            rng.normal(size=(len(dates), len(assets))),
            index=dates, columns=assets,
        )
        for name in names
    }


def _filings(assets, dates):
    rows = []
    periods = pd.date_range("2020-03-31", periods=8, freq="QE")
    for j, asset in enumerate(assets):
        for i, period in enumerate(periods):
            roa = 0.04 + 0.002 * i + 0.001 * j
            available = period + pd.Timedelta(days=35 + j)
            rows.append({
                "asset": asset,
                "fiscal_period_end": period,
                "available_date": available,
                "revision": 0,
                "operating_income": roa * 100.0,
                "total_assets": 100.0,
                "book_equity": 50.0,
                "shares_outstanding": 10.0,
            })
            if asset == assets[0] and i == 6:
                rows.append({
                    "asset": asset,
                    "fiscal_period_end": period,
                    "available_date": available + pd.Timedelta(days=90),
                    "revision": 1,
                    "operating_income": (roa + 0.02) * 100.0,
                    "total_assets": 100.0,
                    "book_equity": 50.0,
                    "shares_outstanding": 10.0,
                })
    return pd.DataFrame(rows)


def test_suite_contains_fifteen_predeclared_hypotheses():
    assert len(SIGNAL_SPECS) == 14
    assert [x[0] for x in SIGNAL_SPECS] == [f"H{i:02d}" for i in range(1, 15)]


def test_h01_uses_raw_unclipped_momentum_for_rank_ic():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(10)]
    rng = np.random.default_rng(19)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (36, 10)), axis=0),
        index=dates, columns=assets,
    )
    returns = prices.pct_change(fill_method=None)
    standardized = _standardized(dates, assets)
    standardized["momentum_12_1"] = pd.DataFrame(
        3.0, index=dates, columns=assets
    )
    signals, _, _ = build_hypothesis_features(
        prices, returns, standardized, _filings(assets, dates),
    )
    expected = prices.shift(1).div(prices.shift(13)).sub(1.0)
    pd.testing.assert_frame_equal(signals["momentum_12_1"], expected)



def test_h05_uses_raw_point_in_time_gross_profitability_for_rank_ic():
    dates = pd.date_range("2020-01-31", periods=12, freq="ME")
    assets = ["A", "B", "C", "D", "E", "F"]
    prices = pd.DataFrame(
        np.tile(np.linspace(10.0, 15.0, len(dates))[:, None], (1, len(assets))),
        index=dates, columns=assets,
    )
    returns = prices.pct_change().fillna(0.0)
    filings = _filings(assets, dates)
    filings["gross_profit"] = filings["operating_income"] * 2.0
    filings["revenue"] = 80.0
    filings["total_debt"] = 20.0
    filings["shares_outstanding"] = 10.0
    filings["sic"] = 7372
    standardized = _standardized(dates, assets)
    signals, _, _ = build_hypothesis_features(prices, returns, standardized, filings)
    expected = build_pit_fundamental_characteristics(prices, filings)["gross_profitability"]
    pd.testing.assert_frame_equal(signals["gross_profitability"], expected)


def test_h06_uses_raw_point_in_time_asset_growth_for_rank_ic():
    dates = pd.date_range("2020-01-31", periods=12, freq="ME")
    assets = ["A", "B", "C", "D", "E", "F"]
    prices = pd.DataFrame(
        np.tile(np.linspace(10.0, 15.0, len(dates))[:, None], (1, len(assets))),
        index=dates, columns=assets,
    )
    returns = prices.pct_change().fillna(0.0)
    filings = _filings(assets, dates)
    # Add the fields needed by the validated PIT fundamentals builder.
    filings["gross_profit"] = 20.0
    filings["revenue"] = 50.0
    filings["total_debt"] = 30.0
    filings["sic"] = 7372
    standardized = _standardized(dates, assets)
    signals, _, _ = build_hypothesis_features(prices, returns, standardized, filings)
    expected = build_pit_fundamental_characteristics(prices, filings)["asset_growth"]
    pd.testing.assert_frame_equal(signals["asset_growth"], expected)


def test_h03_uses_raw_unclipped_lagged_total_volatility_for_rank_ic():
    dates = pd.date_range("2021-01-31", periods=40, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    rng = np.random.default_rng(303)
    prices = pd.DataFrame(100*np.cumprod(1+rng.normal(0,0.04,(40,12)),axis=0),index=dates,columns=assets)
    returns = prices.pct_change(fill_method=None)
    standardized = _standardized(dates,assets)
    standardized["low_volatility"] = pd.DataFrame(3.0,index=dates,columns=assets)
    signals,_,_ = build_hypothesis_features(prices,returns,standardized,_filings(assets,dates))
    expected = -returns.shift(1).rolling(12,min_periods=12).std(ddof=1)
    pd.testing.assert_frame_equal(signals["low_volatility"],expected)


def test_h04_uses_raw_point_in_time_book_to_market_not_clipped_zscore():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(10)]
    rng = np.random.default_rng(404)
    prices = pd.DataFrame(100*np.cumprod(1+rng.normal(0,.02,(36,10)),axis=0),index=dates,columns=assets)
    returns = prices.pct_change(fill_method=None)
    standardized = _standardized(dates, assets)
    standardized["book_to_market"] = pd.DataFrame(3.0,index=dates,columns=assets)
    rows = []
    for j, asset in enumerate(assets):
        rows.append({"asset":asset,"fiscal_period_end":pd.Timestamp("2020-12-31"),
            "available_date":pd.Timestamp("2021-02-15"),"revision":0,
            "book_equity":50.0+10*j,"total_assets":100.0,"revenue":50.0,
            "gross_profit":20.0,"operating_income":10.0,"total_debt":30.0,
            "shares_outstanding":10.0})
    signals,_,_ = build_hypothesis_features(prices,returns,standardized,pd.DataFrame(rows))
    expected = pd.DataFrame(np.nan,index=dates,columns=assets)
    for date in dates[1:]:
        for j, asset in enumerate(assets):
            expected.loc[date,asset]=(50.0+10*j)/(prices.loc[date,asset]*10.0)
    pd.testing.assert_frame_equal(signals["book_to_market"],expected)

def test_hypothesis_features_preserve_point_in_time_filing_revisions():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(10)]
    rng = np.random.default_rng(9)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.03, (36, 10)), axis=0),
        index=dates, columns=assets,
    )
    returns = prices.pct_change(fill_method=None)
    standardized = _standardized(dates, assets)
    filings = _filings(assets, dates)

    _, _, panels = build_hypothesis_features(
        prices, returns, standardized, filings
    )

    before_revision = dates[11]
    after_revision = dates[14]
    assert panels["filing_revision_surprise"].loc[
        before_revision, assets[0]
    ] == 0
    assert panels["filing_revision_surprise"].loc[
        after_revision, assets[0]
    ] == pytest.approx(0.02)
    assert panels["roa_revision_momentum"].loc[
        after_revision, assets[0]
    ] == pytest.approx(0.02)
    assert "roa_revision_acceleration" in panels
    assert "book_equity_revision_momentum" in panels
    assert panels["roa_trend"].loc[after_revision, assets[0]] > 0
    assert panels["filing_freshness"].loc[after_revision, assets[0]] < 0
    assert panels["filing_timeliness"].loc[after_revision, assets[0]] < 0


def test_hypothesis_revision_signals_keep_observed_flat_rows_at_zero():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(10)]
    rng = np.random.default_rng(13)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (36, 10)), axis=0),
        index=dates, columns=assets,
    )
    returns = prices.pct_change(fill_method=None)
    signals, _, _ = build_hypothesis_features(
        prices, returns, _standardized(dates, assets), _filings(assets, dates)
    )

    flat_date = dates[11]
    for name in ("roa_revision_momentum", "filing_revision_surprise"):
        observed = signals[name].loc[flat_date]
        assert observed.notna().all()
        assert observed.eq(0.0).all()


def test_future_filing_revision_cannot_change_earlier_features():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(10)]
    rng = np.random.default_rng(3)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (36, 10)), axis=0),
        index=dates, columns=assets,
    )
    returns = prices.pct_change(fill_method=None)
    standardized = _standardized(dates, assets)
    filings = _filings(assets, dates)
    _, _, base = build_hypothesis_features(prices, returns, standardized, filings)

    altered = filings.copy()
    altered.loc[
        altered["asset"].eq(assets[0]) & altered["revision"].eq(1),
        "operating_income",
    ] *= 5.0
    _, _, changed = build_hypothesis_features(
        prices, returns, standardized, altered
    )

    pd.testing.assert_series_equal(
        base["filing_revision_surprise"].loc[dates[11]],
        changed["filing_revision_surprise"].loc[dates[11]],
    )
    assert changed["filing_revision_surprise"].loc[
        dates[16], assets[0]
    ] != base["filing_revision_surprise"].loc[dates[16], assets[0]]


def test_hypothesis_evaluator_applies_hac_and_familywise_fdr():
    rng = np.random.default_rng(22)
    dates = pd.date_range("2010-01-31", periods=120, freq="ME")
    assets = [f"A{i}" for i in range(40)]
    realised = pd.DataFrame(
        rng.normal(0, 0.05, (120, 40)), index=dates, columns=assets
    )
    signals = {}
    for _, _, key, _, _ in SIGNAL_SPECS:
        signals[key] = pd.DataFrame(
            rng.normal(size=(120, 40)), index=dates, columns=assets
        )
    # Plant a strong cross-sectional momentum relation.
    signals["momentum_12_1"] = (
        realised * 15.0
        + pd.DataFrame(rng.normal(size=(120, 40)), index=dates, columns=assets)
    )
    high_vol = pd.Series(
        np.tile([False, True], 60), index=dates, dtype=bool
    )

    summary, monthly_ic, regimes = evaluate_hypothesis_suite(
        signals, realised, high_vol, min_months=24, fdr_q=0.10
    )

    assert len(summary) == 15
    assert summary.loc["H01", "Status"] == "Supported"
    assert summary.loc["H01", "q-value"] < 0.10
    assert (summary["q-value"].dropna() >= summary["p-value"].dropna() - 1e-12).all()
    assert monthly_ic.shape == (120, 14)
    assert {"high_volatility", "momentum_rank_ic", "factor_crowding"} == set(regimes)
    assert summary.loc["H15", "Test"] == "High-volatility IC interaction"


def test_h02_uses_raw_unclipped_latest_month_reversal_for_rank_ic():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(10)]
    rng = np.random.default_rng(29)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (36, 10)), axis=0),
        index=dates, columns=assets,
    )
    returns = prices.pct_change(fill_method=None)
    standardized = _standardized(dates, assets)
    standardized["reversal_1m"] = pd.DataFrame(
        -3.0, index=dates, columns=assets
    )
    signals, _, _ = build_hypothesis_features(
        prices, returns, standardized, _filings(assets, dates),
    )
    expected = -(prices.div(prices.shift(1)).sub(1.0))
    pd.testing.assert_frame_equal(signals["reversal_1m"], expected)


def test_insufficient_history_is_not_mislabelled_as_a_negative_result():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2020-01-31", periods=18, freq="ME")
    assets = [f"A{i}" for i in range(20)]
    signals = {
        key: pd.DataFrame(rng.normal(size=(18, 20)), index=dates, columns=assets)
        for _, _, key, _, _ in SIGNAL_SPECS
    }
    realised = pd.DataFrame(
        rng.normal(size=(18, 20)), index=dates, columns=assets
    )
    high_vol = pd.Series(False, index=dates)

    summary, _, _ = evaluate_hypothesis_suite(
        signals, realised, high_vol, min_months=24
    )

    assert set(summary["Status"]) == {"Insufficient evidence"}


def test_hac_inference_preserves_missing_calendar_months():
    dates = pd.date_range("2015-01-31", periods=60, freq="ME")
    values = pd.Series(
        np.sin(np.arange(60) / 5.0) + 0.2,
        index=dates,
    )
    sparse = values.drop(index=dates[[4, 5, 18, 19, 20, 41]])

    result = _hac_mean_irregular(sparse)

    assert result["observations"] == len(sparse)
    assert result["hac_lags"] >= 1
    assert np.isfinite(result["t_stat"])
    assert np.isfinite(result["p_value"])


def test_high_volatility_regime_uses_only_past_market_returns():
    dates = pd.date_range("2015-01-31", periods=60, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    rng = np.random.default_rng(101)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.03, (60, 12)), axis=0),
        index=dates, columns=assets,
    )
    returns = prices.pct_change(fill_method=None)
    standardized = _standardized(dates, assets)
    filings = _filings(assets, dates)
    _, base_regime, _ = build_hypothesis_features(
        prices, returns, standardized, filings
    )

    changed_returns = returns.copy()
    changed_returns.loc[dates[35]:] = rng.normal(
        0, 0.25, changed_returns.loc[dates[35]:].shape
    )
    _, changed_regime, _ = build_hypothesis_features(
        prices, changed_returns, standardized, filings
    )

    pd.testing.assert_series_equal(
        base_regime.loc[:dates[35]],
        changed_regime.loc[:dates[35]],
    )


def test_full_hypothesis_suite_runs_on_synthetic_research_pipeline():
    daily = generate_daily_returns(n_assets=30, n_days=252 * 5, seed=73)
    prices = to_monthly_prices(daily)
    returns = prices.pct_change(fill_method=None)
    filings = generate_synthetic_filings(
        prices, seed=73, revision_probability=0.20
    )
    raw = build_characteristics(prices)
    raw.update(build_pit_fundamental_characteristics(prices, filings))
    network = build_network_characteristics(
        returns,
        raw["momentum_12_1"],
        window=36,
        n_neighbors=5,
        min_observations=24,
        min_correlation=0.05,
    )
    raw.update(network)
    standardized = standardize_characteristics(raw)

    summary, monthly_ic, regimes, signals = run_hypothesis_suite(
        prices, returns, forward_returns(prices), standardized, filings,
        min_months=24, fdr_q=0.10,
    )

    assert len(summary) == 15
    assert monthly_ic.shape[1] == 14
    assert len(regimes) == len(prices)
    assert "filing_revision_surprise" in signals
    assert set(summary["Status"]).issubset({
        "Supported", "Not supported", "Insufficient evidence",
    })


def test_fdr_adjustment_keeps_predeclared_family_size_when_a_test_is_missing():
    adjusted = _bh_adjust([0.01, np.nan, 0.03])

    assert adjusted[0] == pytest.approx(0.03)
    assert np.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(0.045)
