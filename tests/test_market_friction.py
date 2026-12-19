import numpy as np
import pandas as pd
import pytest

from qr_project.market_friction import (
    build_monthly_adv,
    cap_dollar_neutral_weights,
    run_market_friction_hypotheses,
)


def test_monthly_adv_uses_only_observations_on_or_before_formation_date():
    dates = pd.bdate_range("2020-01-01", periods=100)
    assets = pd.Index(["A", "B"])
    daily = pd.DataFrame({"A": 100.0, "B": 200.0}, index=dates)
    formation = pd.DatetimeIndex([dates[69], dates[99]])
    adv = build_monthly_adv(daily, formation, assets, window=20, min_observations=15)
    assert adv.loc[formation[0], "A"] == pytest.approx(100.0)
    assert adv.loc[formation[1], "B"] == pytest.approx(200.0)
    assert adv.loc[formation[0], "A"] == adv.loc[formation[1], "A"]


def test_monthly_adv_requires_minimum_history_and_rejects_future_data():
    dates = pd.bdate_range("2021-01-01", periods=30)
    assets = pd.Index(["A"])
    daily = pd.DataFrame({"A": np.arange(30, dtype=float)}, index=dates)
    adv = build_monthly_adv(
        daily, pd.DatetimeIndex([dates[9], dates[29]]), assets,
        window=20, min_observations=15,
    )
    assert np.isnan(adv.iloc[0, 0])
    assert adv.iloc[1, 0] == pytest.approx(np.mean(np.arange(10, 30)))


def test_capacity_cap_preserves_neutrality_and_respects_adv_limits():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    assets = pd.Index(["A", "B", "C", "D"])
    weights = pd.DataFrame(
        [[0.5, 0.5, -0.5, -0.5]] * 2, index=dates, columns=assets
    )
    adv = pd.DataFrame(100_000.0, index=dates, columns=assets)
    capped = cap_dollar_neutral_weights(
        weights, adv, capital=1_000_000, participation_rate=0.1,
        trading_days=20,
    )
    assert np.allclose(capped.sum(axis=1), 0.0)
    assert (capped.abs() <= 0.2 + 1e-12).all().all()
    assert (capped.abs() < weights.abs()).all().all()


def test_capacity_cap_drops_assets_without_adv():
    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    assets = pd.Index(["A", "B", "C", "D"])
    weights = pd.DataFrame([[0.5, 0.5, -0.5, -0.5]], index=dates, columns=assets)
    adv = pd.DataFrame([[100_000.0, np.nan, 100_000.0, 100_000.0]], index=dates, columns=assets)
    capped = cap_dollar_neutral_weights(weights, adv, capital=1_000_000)
    assert capped.loc[dates[0], "B"] == 0.0
    assert capped.sum(axis=1).iloc[0] == pytest.approx(0.0)


def test_market_friction_suite_reports_unavailable_data_as_insufficient():
    rng = np.random.default_rng(4)
    dates = pd.date_range("2010-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(18)]
    signal = pd.DataFrame(rng.normal(size=(36, 18)), index=dates, columns=assets)
    returns = pd.DataFrame(rng.normal(0, 0.03, size=(36, 18)), index=dates, columns=assets)
    signals = {"momentum_12_1": signal}
    summary, _, _ = run_market_friction_hypotheses(
        signals, returns, returns, returns, adv=None,
        corporate_actions=pd.DataFrame(), min_months=24,
    )
    assert summary.loc["H16", "Status"] == "Insufficient evidence"
    assert summary.loc["H17", "Status"] == "Insufficient evidence"
    assert summary.loc["H18", "Status"] == "Insufficient evidence"


def test_terminal_event_sensitivity_uses_adjusted_forward_returns():
    rng = np.random.default_rng(13)
    dates = pd.date_range("2010-01-31", periods=60, freq="ME")
    assets = [f"A{i}" for i in range(30)]
    signal = pd.DataFrame(rng.normal(size=(60, 30)), index=dates, columns=assets)
    raw = pd.DataFrame(rng.normal(0, 0.03, size=(60, 30)), index=dates, columns=assets)
    adjusted = raw.copy()
    adjusted.iloc[10:15, 0] = np.nan
    adjusted.iloc[10:15, 0] = 0.0
    actions = pd.DataFrame({
        "date": list(dates[10:15]), "ticker": [assets[0]] * 5,
        "action": ["delisted"] * 5,
    })
    summary, diagnostics, _ = run_market_friction_hypotheses(
        {"momentum_12_1": signal}, raw, adjusted, raw.shift(-1),
        adv=None, corporate_actions=actions, min_months=5,
    )
    assert diagnostics[("H18", "Affected formation month")].any()
    assert summary.loc["H18", "Months"] >= 1


def test_h16_and_h17_run_when_daily_liquidity_coverage_is_available():
    from qr_project.hypotheses import SIGNAL_SPECS

    rng = np.random.default_rng(29)
    dates = pd.date_range("2012-01-31", periods=48, freq="ME")
    assets = [f"A{i}" for i in range(36)]
    signals = {
        key: pd.DataFrame(
            rng.normal(size=(48, 36)), index=dates, columns=assets,
        )
        for _, _, key, _, _ in SIGNAL_SPECS
    }
    returns = pd.DataFrame(
        rng.normal(0.005, 0.04, size=(48, 36)), index=dates, columns=assets,
    )
    adv = pd.DataFrame(
        rng.lognormal(mean=15.0, sigma=1.0, size=(48, 36)),
        index=dates, columns=assets,
    )

    summary, _, diagnostics = run_market_friction_hypotheses(
        signals, returns, returns, returns.shift(-1), adv,
        corporate_actions=pd.DataFrame(), min_months=24,
    )

    assert summary.loc["H16", "Months"] >= 24
    assert np.isfinite(summary.loc["H16", "Effect"])
    assert summary.loc["H17", "Months"] >= 24
    assert len(diagnostics["H17"]) == len(SIGNAL_SPECS)
    assert summary.loc["H17", "Status"] in {"Ranking changed", "Ranking stable"}
