"""Interactive Streamlit dashboard for the momentum research experiment."""

import numpy as np
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from qr_project.backtest import (
    backtest, backtest_long_short, equal_weight_benchmark,
    long_short_weights, top_quantile_weights,
)
from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.factors import momentum_signal
from qr_project.metrics import performance_summary
from qr_project.research import (
    drawdown_series, forward_returns, hac_mean_test,
    information_coefficients, quantile_portfolio_returns, rolling_sharpe,
)
from qr_project.multifactor import (
    build_characteristics, composite_factor_scores, standardize_characteristics,
    walk_forward_model_comparison, cross_sectional_oos_r2,
)
from qr_project.network import build_network_characteristics
from qr_project.network_sensitivity import evaluate_network_parameter_sensitivity
from qr_project.momentum_risk import (
    build_momentum_risk_states,
    evaluate_momentum_risk_overlays,
)
from qr_project.network_ablation import walk_forward_network_ablation
from qr_project.market_friction import build_monthly_adv, run_market_friction_hypotheses
from qr_project.robustness import evaluate_robustness_hypotheses
from qr_project.robustness_temporal import evaluate_temporal_stability
from qr_project.hypotheses import SIGNAL_SPECS, run_hypothesis_suite
from qr_project.fundamentals import (
    build_pit_fundamental_characteristics, build_pit_neutralization_panels,
    generate_synthetic_filings,
)
from qr_project.fundamental_revisions import (
    build_pit_revision_characteristics,
    revision_coverage_summary,
    revision_event_ledger,
    standardize_revision_characteristics,
)
from qr_project.revision_study import evaluate_revision_incremental_value
from qr_project.filing_event_study import filing_availability_event_study
from qr_project.experiment_manifest import (
    build_research_manifest,
    manifest_to_json,
)
from qr_project.sec_edgar import fetch_monthly_price_panels, fetch_sec_filings, fetch_daily_dollar_volume
from qr_project.sharadar import (
    fetch_sharadar_filings, fetch_sharadar_monthly_price_panels,
    fetch_sharadar_daily_dollar_volume,
    fetch_ticker_master, common_stock_universe, fetch_sp500_membership_events, sp500_membership_mask,
    fetch_sharadar_corporate_actions, apply_last_trade_liquidation,
    apply_terminal_event_mask, fetch_sharadar_daily_unadjusted_closes,
    apply_acquisition_consideration,
)

st.set_page_config(
    page_title="QR Project 1 | Multi-factor Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {
  background: #111827; border: 1px solid #263244;
  padding: 14px 16px; border-radius: 10px;
}
[data-testid="stMetricLabel"] {color: #9ca3af;}
h1, h2, h3 {letter-spacing: -0.03em;}
</style>
""", unsafe_allow_html=True)

st.title("Multi-factor Research Lab")
st.caption("CROSS-SECTIONAL EQUITY FACTORS  /  POINT-IN-TIME RESEARCH  /  SYNTHETIC + SEC + SHARADAR DATA")

with st.sidebar:
    st.header("Experiment controls")
    data_source = st.selectbox("Data source", ["Synthetic", "SEC EDGAR + market prices", "Sharadar (point-in-time)"])
    use_sp500_universe = st.checkbox(
        "Use historical S&P 500 membership",
        value=False,
        disabled=data_source != "Sharadar (point-in-time)",
        help="Reconstruct eligible constituents at each monthly formation date. Requires Sharadar S&P 500 history.",
    )
    use_common_stock_sample = st.checkbox(
        "Sample the broader US common-stock universe",
        value=False,
        disabled=data_source != "Sharadar (point-in-time)" or use_sp500_universe,
        help="Draw a deterministic sample from active and delisted primary common stocks in Sharadar's SEP securities master. Requires a subscription for full price/fundamental coverage.",
    )
    broad_universe_size = st.slider(
        "Broad-universe sample size", 100, 2000, 500, 100,
        disabled=(data_source != "Sharadar (point-in-time)" or not use_common_stock_sample),
    )
    tickers_text = st.text_input(
        "US tickers (comma-separated)",
        "AAPL, MSFT, AMZN, JPM, JNJ, KO, PG, V, NVDA, WMT",
        disabled=(data_source == "Synthetic" or use_sp500_universe or use_common_stock_sample),
    )
    sharadar_api_key = st.text_input(
        "Sharadar API key", os.getenv("SHARADAR_API_KEY", "test-api-key"),
        type="password", disabled=data_source != "Sharadar (point-in-time)",
        help="The public test key is limited to 30 Dow constituents and five years. Set SHARADAR_API_KEY for subscribed coverage.",
    )
    sec_user_agent = st.text_input("SEC User-Agent (include contact email)", os.getenv("SEC_USER_AGENT", ""), disabled=data_source != "SEC EDGAR + market prices", help="Example: QRResearch your.name@example.com")
    n_assets = st.slider("Universe size", 10, 100, 30, 5)
    years = st.slider(
        "History (years)", 5, 20,
        5 if data_source == "Sharadar (point-in-time)" else 10,
    )
    lookback = st.slider("Momentum lookback (months)", 3, 18, 12)
    skip = st.slider("Skip recent months", 0, 3, 1)
    quantile = st.slider("Long portfolio fraction", 0.05, 0.50, 0.20, 0.05)
    cost_bps = st.slider("One-way trading cost (bps)", 0, 50, 10)
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=7)
    st.divider()
    if data_source == "Synthetic":
        st.caption("Synthetic mode is reproducible and requires no external data access.")
    elif data_source == "SEC EDGAR + market prices":
        st.caption("SEC filings + adjusted market prices. US issuers only; set a descriptive SEC User-Agent with your contact email.")
    else:
        st.caption("Sharadar as-reported fundamentals and adjusted/unadjusted prices. The test key is limited to 30 Dow constituents and five years; the broad common-stock sample requires subscribed coverage. Security histories are keyed by permanent identifiers, not recycled ticker labels. Missing returns on held positions are rejected unless a terminal event supports the documented last-trade liquidation convention.")

@st.cache_data(show_spinner=False)
def run_research(n_assets, years, lookback, skip, quantile, cost_bps, seed, data_source, tickers_text, sec_user_agent, sharadar_api_key, use_sp500_universe, use_common_stock_sample, broad_universe_size):
    universe_mask = None
    corporate_actions = pd.DataFrame(columns=["date", "ticker", "action", "value", "contraticker"])
    if data_source == "Synthetic":
        daily = generate_daily_returns(n_assets=n_assets, n_days=252 * years, seed=int(seed))
        prices = to_monthly_prices(daily)
        market_prices = prices
        daily_prices = 100.0 * (1.0 + daily).cumprod()
        volume_rng = np.random.default_rng(int(seed) + 10_007)
        daily_volume = pd.DataFrame(
            volume_rng.lognormal(mean=np.log(1_000_000.0), sigma=0.45, size=daily.shape),
            index=daily.index, columns=daily.columns,
        )
        daily_dollar_volume = daily_prices * daily_volume
        filings = generate_synthetic_filings(prices, seed=int(seed))
    else:
        last_completed_month = (
            pd.Timestamp.today().normalize().replace(day=1) - pd.Timedelta(days=1)
        )
        end = last_completed_month.date().isoformat()
        start = (last_completed_month - pd.DateOffset(years=int(years))).date().isoformat()
        universe_mask = None
        if data_source == "Sharadar (point-in-time)":
            ticker_master = fetch_ticker_master(api_key=sharadar_api_key)
            if use_sp500_universe:
                membership_events = fetch_sp500_membership_events(
                    start, end, api_key=sharadar_api_key,
                    ticker_master=ticker_master,
                )
                relevant = membership_events.loc[
                    membership_events["action"].astype(str).str.lower().isin(
                        ["historical", "added", "removed"]
                    )
                ]
                tickers = sorted(relevant["ticker"].dropna().astype(str).str.upper().unique())
            elif use_common_stock_sample:
                candidates = common_stock_universe(ticker_master)
                if len(candidates) < 8:
                    raise ValueError("Sharadar ticker master returned fewer than eight common stocks.")
                sample_size = min(int(broad_universe_size), len(candidates))
                sampled = candidates.sample(n=sample_size, random_state=int(seed))
                tickers = sorted(sampled["ticker"].astype(str).str.upper().tolist())
            else:
                tickers = list(dict.fromkeys(
                    ticker.strip().upper()
                    for ticker in tickers_text.split(",") if ticker.strip()
                ))
            if len(tickers) < 8:
                raise ValueError(
                    "Sharadar returned fewer than eight securities for this universe. "
                    "Check the API key and its data coverage."
                )
            prices, market_prices = fetch_sharadar_monthly_price_panels(
                tickers, start, end, api_key=sharadar_api_key,
                ticker_master=ticker_master,
            )
            daily_dollar_volume = fetch_sharadar_daily_dollar_volume(
                tickers, start, end, api_key=sharadar_api_key,
                ticker_master=ticker_master,
            )
            covered_assets = int(prices.notna().any(axis=0).sum())
            if covered_assets < 8:
                raise ValueError(
                    "Sharadar returned fewer than eight securities with price coverage. "
                    "The public sample key only covers its 30 Dow constituents; "
                    "use a subscribed key for this selected universe."
                )
            corporate_actions = fetch_sharadar_corporate_actions(
                start, end, api_key=sharadar_api_key, tickers=tickers,
                ticker_master=ticker_master,
            )
            filings = fetch_sharadar_filings(
                tickers, api_key=sharadar_api_key, dimension="ARQ", start=start, end=end,
                ticker_master=ticker_master,
            )
            if use_sp500_universe:
                universe_mask = sp500_membership_mask(
                    prices.index, prices.columns, membership_events
                )
            # Restrict eligibility to securities with a contemporaneous price.
            # Delisted securities remain in earlier rows and leave after their
            # last-trade month; no future survivor list is imposed retrospectively.
            price_availability = prices.notna()
            universe_mask = (
                price_availability if universe_mask is None
                else universe_mask & price_availability
            )
            universe_mask = apply_terminal_event_mask(
                universe_mask, corporate_actions
            )
        else:
            tickers = list(dict.fromkeys(
                ticker.strip().upper()
                for ticker in tickers_text.split(",") if ticker.strip()
            ))
            if len(tickers) < 8:
                raise ValueError("Use at least eight distinct tickers for a useful cross-sectional model.")
            prices, market_prices = fetch_monthly_price_panels(tickers, start, end)
            daily_dollar_volume = fetch_daily_dollar_volume(tickers, start, end)
            filings = fetch_sec_filings(tickers, user_agent=sec_user_agent)
    returns = prices.pct_change(fill_method=None)
    raw_returns = returns.copy()
    adv = build_monthly_adv(
        daily_dollar_volume, prices.index, prices.columns,
        window=63, min_observations=20,
    )
    if data_source == "Sharadar (point-in-time)":
        returns = apply_last_trade_liquidation(returns, corporate_actions)
        acquisition_terms = corporate_actions.loc[
            corporate_actions["action"].astype(str).str.lower().isin(
                ["acquisitioncash", "acquisitionstock"]
            )
        ]
        if not acquisition_terms.empty:
            daily_tickers = set(
                acquisition_terms["ticker"].dropna().astype(str).str.upper()
            )
            stock_terms = acquisition_terms.loc[
                acquisition_terms["action"].astype(str).str.lower().eq("acquisitionstock")
            ]
            daily_tickers.update(
                stock_terms["contraticker"].dropna().astype(str).str.upper()
            )
            daily_closes = fetch_sharadar_daily_unadjusted_closes(
                sorted(daily_tickers), start, end, api_key=sharadar_api_key,
                ticker_master=ticker_master,
            )
            returns = apply_acquisition_consideration(
                returns, acquisition_terms, daily_closes
            )
    signal = momentum_signal(prices, lookback=lookback, skip=skip)
    realised = forward_returns(prices)
    if universe_mask is not None:
        signal = signal.where(universe_mask)
        realised = realised.where(universe_mask)
    weights = top_quantile_weights(
        signal, quantile=quantile, eligible=universe_mask
    )
    strategy = backtest(returns, weights, cost_bps=cost_bps)
    benchmark_weights = equal_weight_benchmark(returns, eligible=universe_mask)
    benchmark = backtest(returns, benchmark_weights, cost_bps=cost_bps)
    strategy_active = (
        (weights.shift(1).fillna(0.0).sum(axis=1) > 0)
        | (weights.sum(axis=1) > 0)
    )
    benchmark_active = (
        (benchmark_weights.shift(1).fillna(0.0).sum(axis=1) > 0)
        | (benchmark_weights.sum(axis=1) > 0)
    )
    strategy["net_return"] = strategy["net_return"].where(strategy_active)
    benchmark["net_return"] = benchmark["net_return"].where(benchmark_active)
    ic = information_coefficients(signal, realised)
    quantiles = quantile_portfolio_returns(signal, realised, n_quantiles=5)

    # Multi-factor extension: all characteristics are lagged and standardised
    # cross-sectionally; ridge is refit using only strictly prior formation dates.
    raw_characteristics = build_characteristics(prices)
    fundamental_characteristics = build_pit_fundamental_characteristics(
        prices, filings, market_prices=market_prices
    )
    raw_characteristics.update(fundamental_characteristics)
    market_cap_panel, industry_panel = build_pit_neutralization_panels(
        prices, filings, market_prices=market_prices
    )
    network_returns = (
        returns if universe_mask is None else returns.where(universe_mask)
    )
    (
        network_characteristics,
        network_structure_summary,
        network_asset_diagnostics,
    ) = build_network_characteristics(
        network_returns,
        raw_characteristics["momentum_12_1"],
        window=36,
        n_neighbors=5,
        min_observations=24,
        min_correlation=0.05,
        market_cap=market_cap_panel,
        industry_labels=industry_panel,
        placebo_repeats=8,
        random_state=int(seed),
        return_diagnostics=True,
    )
    raw_characteristics.update(network_characteristics)
    sensitivity_assets = list(network_returns.columns)
    if len(sensitivity_assets) > 100:
        rng = np.random.default_rng(int(seed) + 91_117)
        selected = np.sort(
            rng.choice(len(sensitivity_assets), size=100, replace=False)
        )
        sensitivity_assets = [sensitivity_assets[index] for index in selected]
    sensitivity_momentum = raw_characteristics["momentum_12_1"]
    if universe_mask is not None:
        sensitivity_momentum = sensitivity_momentum.where(universe_mask)
    network_sensitivity_summary = evaluate_network_parameter_sensitivity(
        network_returns[sensitivity_assets],
        sensitivity_momentum[sensitivity_assets],
        realised[sensitivity_assets],
        min_observations=24,
        fdr_q=0.10,
        quantile=quantile,
        cost_bps=cost_bps,
    )
    momentum_risk_states = build_momentum_risk_states(network_returns)
    (
        momentum_risk_summary,
        momentum_risk_regimes,
        momentum_risk_monthly,
    ) = evaluate_momentum_risk_overlays(
        signal,
        returns,
        momentum_risk_states,
        quantile=quantile,
        cost_bps=cost_bps,
        eligible=universe_mask,
    )
    if universe_mask is not None:
        raw_characteristics = {
            name: frame.where(universe_mask)
            for name, frame in raw_characteristics.items()
        }
    standardized = standardize_characteristics(raw_characteristics)
    hypothesis_returns = (
        returns if universe_mask is None else returns.where(universe_mask)
    )
    (
        hypothesis_summary, hypothesis_ic, hypothesis_regimes, hypothesis_signals,
    ) = run_hypothesis_suite(
        prices, hypothesis_returns, realised, standardized, filings,
        min_months=24, fdr_q=0.10,
    )
    market_friction_summary, market_friction_panel, market_friction_diagnostics = (
        run_market_friction_hypotheses(
            hypothesis_signals, raw_returns, returns, returns.shift(-1), adv,
            corporate_actions, eligible=universe_mask,
            min_months=24, fdr_q=0.10,
            capital=10_000_000.0, participation_rate=0.05,
            trading_days=21, cost_bps=cost_bps, quantile=quantile,
        )
    )
    robustness_summary, robustness_diagnostics = evaluate_robustness_hypotheses(
        hypothesis_signals, realised, market_cap_panel, industry_panel,
        min_months=24, min_assets=5, min_industry_assets=2, fdr_q=0.10,
    )
    temporal_summary, temporal_diagnostics = evaluate_temporal_stability(
        hypothesis_signals["momentum_12_1"], prices,
        horizons=(1, 3, 6), min_months=24, min_assets=5,
        rolling_window=36, fdr_q=0.10,
    )
    hypothesis_portfolios = {}
    for code, label, signal_key, expected_sign, _ in SIGNAL_SPECS:
        oriented_signal = hypothesis_signals[signal_key] * expected_sign
        portfolio_weights = long_short_weights(
            oriented_signal, quantile=quantile, eligible=universe_mask,
            gross_exposure=2.0,
        )
        portfolio = backtest_long_short(
            returns, portfolio_weights, cost_bps=cost_bps,
        )
        held_active = (
            portfolio_weights.shift(1).fillna(0.0).abs().sum(axis=1) > 0
        )
        portfolio["net_return"] = portfolio["net_return"].where(held_active)
        portfolio["gross_return"] = portfolio["gross_return"].where(held_active)
        hypothesis_portfolios[code] = portfolio

    composites = composite_factor_scores(standardized)
    model_predictions, model_coefficients = walk_forward_model_comparison(
        standardized, realised, train_window=60, min_train_months=24,
        ridge_alpha=10.0, elastic_alpha=0.0005, elastic_l1_ratio=0.5,
    )
    predictions = model_predictions["Ridge"]
    coefficients = model_coefficients["Ridge"]
    composite_ic = pd.DataFrame({
        name: information_coefficients(score, realised)["Rank IC"]
        for name, score in composites.items()
    })
    model_ics = {
        name: information_coefficients(score, realised)["Rank IC"]
        for name, score in model_predictions.items()
    }
    model_ic = model_ics["Ridge"]
    model_quantiles = quantile_portfolio_returns(
        predictions, realised, n_quantiles=5
    )
    model_backtests = {}
    for model_name, model_score in model_predictions.items():
        model_weights = top_quantile_weights(
            model_score, quantile=quantile, eligible=universe_mask
        )
        model_bt = backtest(returns, model_weights, cost_bps=cost_bps)
        model_active = (
            (model_weights.shift(1).fillna(0.0).sum(axis=1) > 0)
            | (model_weights.sum(axis=1) > 0)
        )
        model_bt["net_return"] = model_bt["net_return"].where(model_active)
        model_backtests[model_name] = model_bt
    model_backtest = model_backtests["Ridge"]
    model_oos_r2 = {
        name: cross_sectional_oos_r2(score, realised)
        for name, score in model_predictions.items()
    }

    combined = pd.DataFrame({
        "Momentum (net)": strategy["net_return"],
        "Equal weight": benchmark["net_return"],
    }).dropna()
    split = int(len(combined) * 0.70)
    rows = []
    for name in combined:
        samples = {
            "Full sample": combined[name],
            "In-sample": combined[name].iloc[:split],
            "Out-of-sample": combined[name].iloc[split:],
        }
        for sample_name, sample in samples.items():
            stats = performance_summary(sample).to_dict()
            rows.append({
                **stats,
                "Strategy": name,
                "Sample": sample_name,
            })
    summary = pd.DataFrame(rows).set_index(["Strategy", "Sample"])
    return (
        prices, returns, signal, strategy, combined, ic, quantiles, summary,
        standardized, composites, predictions, coefficients, composite_ic,
        model_ic, model_quantiles, model_backtest, filings,
        fundamental_characteristics, model_predictions, model_coefficients,
        model_ics, model_backtests, model_oos_r2,
        hypothesis_summary, hypothesis_ic, hypothesis_regimes, hypothesis_signals,
        hypothesis_portfolios, market_friction_summary,
        market_friction_panel, market_friction_diagnostics,
        robustness_summary, robustness_diagnostics,
        temporal_summary, temporal_diagnostics,
        network_structure_summary, network_asset_diagnostics,
        network_sensitivity_summary,
        momentum_risk_states, momentum_risk_summary,
        momentum_risk_regimes, momentum_risk_monthly,
        realised, market_cap_panel, industry_panel,
    )

@st.cache_data(show_spinner="Running filing-revision research...")
def _cached_revision_research(
    prices, filings, standardized, filing_freshness, realised
):
    revision_raw = build_pit_revision_characteristics(prices, filings)
    revision_eligibility = standardized["momentum_12_1"].notna()
    revision_diagnostic_raw = {
        "ROA revision momentum": revision_raw["roa_revision_momentum"],
        "ROA revision acceleration": revision_raw["roa_revision_acceleration"],
        "Book-equity revision momentum": revision_raw[
            "book_equity_revision_momentum"
        ],
        "Revision count (365d)": revision_raw["revision_count_lookback"],
        "Days since last revision": revision_raw["days_since_last_revision"],
    }
    revision_diagnostic_raw = {
        name: frame.where(revision_eligibility)
        for name, frame in revision_diagnostic_raw.items()
    }
    revision_diagnostic_features = standardize_revision_characteristics(
        revision_diagnostic_raw
    )
    revision_model_keys = (
        "ROA revision momentum",
        "Book-equity revision momentum",
        "Revision count (365d)",
    )
    revision_model_features = {
        name: revision_diagnostic_features[name] for name in revision_model_keys
    }
    revision_baseline_keys = (
        "momentum_12_1", "reversal_1m", "low_volatility",
        "book_to_market", "gross_profitability", "asset_growth",
    )
    revision_baseline_features = {
        name: standardized[name] for name in revision_baseline_keys
    }
    # Filing freshness is a baseline control, not credited to revision features.
    revision_baseline_features["filing_freshness"] = filing_freshness
    model_summary, feature_summary, monthly_diagnostics, predictions = (
        evaluate_revision_incremental_value(
            revision_baseline_features,
            revision_model_features,
            realised,
            diagnostic_features=revision_diagnostic_features,
            train_window=60,
            min_train_months=24,
            ridge_alpha=10.0,
        )
    )
    coverage, coverage_by_asset, coverage_by_form = revision_coverage_summary(
        filings
    )
    events = revision_event_ledger(filings)
    event_summary, event_monthly, event_panel = filing_availability_event_study(
        prices, realised, filings
    )
    return (
        model_summary, feature_summary, monthly_diagnostics, predictions,
        coverage, coverage_by_asset, coverage_by_form, events,
        event_summary, event_monthly, event_panel,
    )


(
    prices, returns, signal, strategy, combined, ic, quantiles, summary,
    standardized, composites, predictions, coefficients, composite_ic,
    model_ic, model_quantiles, model_backtest, filings,
    fundamental_characteristics, model_predictions, model_coefficients,
    model_ics, model_backtests, model_oos_r2,
    hypothesis_summary, hypothesis_ic, hypothesis_regimes, hypothesis_signals,
    hypothesis_portfolios, market_friction_summary,
    market_friction_panel, market_friction_diagnostics,
    robustness_summary, robustness_diagnostics,
    temporal_summary, temporal_diagnostics,
    network_structure_summary, network_asset_diagnostics,
    network_sensitivity_summary,
    momentum_risk_states, momentum_risk_summary,
    momentum_risk_regimes, momentum_risk_monthly,
    realised, market_cap_panel, industry_panel,
) = run_research(n_assets, years, lookback, skip, quantile, cost_bps, int(seed), data_source, tickers_text, sec_user_agent, sharadar_api_key, use_sp500_universe, use_common_stock_sample, broad_universe_size)

# The revision study is cached independently from the main factor pipeline
# so changing dashboard tabs or display controls does not rerun its nested models.
(
    revision_model_summary, revision_feature_summary,
    revision_monthly_diagnostics, revision_predictions,
    revision_coverage, revision_coverage_by_asset, revision_coverage_by_form,
    revision_events, filing_event_summary, filing_event_monthly,
    filing_event_panel,
) = _cached_revision_research(
    prices, filings, standardized, hypothesis_signals["filing_freshness"], realised
)
revision_manifest = build_research_manifest(
    prices,
    realised,
    filings,
    data_source=data_source,
    run_configuration={
        "universe_mode": (
            "synthetic" if data_source == "Synthetic"
            else "historical S&P 500" if use_sp500_universe
            else "common-stock sample" if use_common_stock_sample
            else "explicit ticker list"
        ),
        "requested_tickers": [
            ticker.strip().upper()
            for ticker in tickers_text.split(",") if ticker.strip()
        ],
        "asset_count": int(prices.shape[1]),
        "years": int(years),
        "lookback_months": int(lookback),
        "skip_months": int(skip),
        "portfolio_quantile": float(quantile),
        "transaction_cost_bps": float(cost_bps),
        "random_seed": int(seed),
        "use_sp500_universe": bool(use_sp500_universe),
        "use_common_stock_sample": bool(use_common_stock_sample),
        "broad_universe_size": int(broad_universe_size),
    },
    model_configuration={
        "baseline_features": [
            "momentum_12_1", "reversal_1m", "low_volatility",
            "book_to_market", "gross_profitability", "asset_growth",
            "filing_freshness",
        ],
        "revision_augmentation": [
            "ROA revision momentum", "Book-equity revision momentum",
            "Revision count (365d)",
        ],
        "exploratory_diagnostics": [
            "ROA revision acceleration", "Days since last revision",
        ],
        "model": "Ridge",
        "ridge_alpha": 10.0,
        "train_window_months": 60,
        "minimum_training_months": 24,
        "target": "one-month forward total return",
        "event_study_horizons_months": [1, 3, 6],
        "event_benchmark": "equal-weight peers excluding event security",
        "multiple_testing": "Benjamini-Hochberg for diagnostic and event-study families",
    },
    result_summary={
        "nested_model": revision_model_summary.to_dict(orient="index"),
        "revision_feature_diagnostics": revision_feature_summary.to_dict(
            orient="index"
        ),
        "incremental_rank_ic_hac": revision_monthly_diagnostics.attrs.get(
            "incremental_rank_ic_hac", {}
        ),
        "vintage_coverage": revision_coverage.to_dict(),
        "filing_event_study": filing_event_summary.to_dict(orient="index"),
    },
)

network_ablation_predictions, network_ablation_summary = walk_forward_network_ablation(
    standardized, realised, train_window=60, min_train_months=24,
    ridge_alpha=10.0, quantile=quantile, cost_bps=cost_bps,
)

momentum = combined["Momentum (net)"]
benchmark_returns = combined["Equal weight"]
metrics = performance_summary(momentum)
benchmark_metrics = performance_summary(benchmark_returns)
valid_ic = ic["Rank IC"].dropna()
try:
    ic_test = hac_mean_test(valid_ic)
except ValueError:
    ic_test = pd.Series(dtype=float)

st.markdown("### Strategy snapshot")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Strategy CAGR", f"{metrics['CAGR']:.1%}")
c2.metric("Sharpe ratio", f"{metrics['Sharpe Ratio']:.2f}")
c3.metric("Max drawdown", f"{metrics['Maximum Drawdown']:.1%}")
c4.metric("Avg. monthly turnover", f"{strategy.loc[strategy['net_return'].notna(), 'turnover'].mean():.1%}")
c5.metric("Benchmark CAGR", f"{benchmark_metrics['CAGR']:.1%}")
st.caption(
    f"{len(prices.columns)} assets · {len(combined)} monthly observations · "
    f"{lookback}–{skip} momentum · {cost_bps} bps one-way cost · seed {seed}"
)

tab_perf, tab_factor, tab_multi, tab_ablation, tab_hypothesis, tab_risk, tab_data = st.tabs(
    ["Performance", "Factor diagnostics", "Multi-factor lab", "Network ablation", "Hypothesis lab", "Risk & robustness", "Data"]
)

with tab_perf:
    left, right = st.columns([1.7, 1])
    with left:
        wealth = (1 + combined).cumprod()
        fig = px.line(
            wealth, x=wealth.index, y=wealth.columns,
            title="Growth of 1 unit of capital",
            labels={"value": "Portfolio value", "variable": "Portfolio"},
        )
        fig.update_layout(legend_title_text="", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        dd = pd.DataFrame({
            "Momentum": drawdown_series(momentum),
            "Equal weight": drawdown_series(benchmark_returns),
        })
        fig = px.area(dd, x=dd.index, y=dd.columns, title="Drawdown")
        fig.update_layout(yaxis_tickformat=".0%", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Performance by sample")
    st.dataframe(
        summary.reset_index().style.format({
            "CAGR": "{:.2%}", "Annualised Volatility": "{:.2%}",
            "Sharpe Ratio": "{:.2f}", "Maximum Drawdown": "{:.2%}",
            "Total Return": "{:.2%}",
        }),
        use_container_width=True, hide_index=True,
    )
    st.subheader("Monthly returns")
    st.line_chart(combined)

with tab_factor:
    a, b, c = st.columns(3)
    a.metric("Mean rank IC", f"{valid_ic.mean():.3f}" if not valid_ic.empty else "N/A")
    b.metric("Rank IC HAC t-stat", f"{ic_test['t_stat']:.2f}" if "t_stat" in ic_test else "N/A")
    c.metric("Rank IC p-value", f"{ic_test['p_value']:.3f}" if "p_value" in ic_test else "N/A")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ic.index, y=ic["IC"], name="Pearson IC"))
    fig.add_trace(go.Scatter(x=ic.index, y=ic["Rank IC"], name="Rank IC"))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(title="Monthly information coefficients", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    quantile_long = quantiles.melt(
        ignore_index=False, var_name="Portfolio", value_name="Forward return"
    ).reset_index()
    fig = px.box(
        quantile_long, x="Portfolio", y="Forward return", points="outliers",
        title="Forward-return distribution by signal quantile",
    )
    fig.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    means = quantiles.mean().rename("Mean monthly return").rename_axis("Portfolio").reset_index()
    fig = px.bar(means, x="Portfolio", y="Mean monthly return", title="Average forward return by quantile")
    fig.update_layout(yaxis_tickformat=".2%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "IC is the cross-sectional correlation between the signal at formation and "
        "the next month's asset returns. HAC inference adjusts for serial dependence."
    )

with tab_multi:
    st.subheader("Grouped characteristics + regularised cross-sectional prediction")
    st.caption(
        "Point-in-time accounting characteristics join Momentum, Reversal and "
        "Low-volatility price signals. Ridge, Elastic Net and Fama–MacBeth "
        "are trained only on earlier formation dates; their target is the "
        "following month’s cross-sectional return."
    )
    valid_model_ic = model_ic.dropna()
    model_returns = model_backtest["net_return"].dropna()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Ridge mean rank IC",
        f"{valid_model_ic.mean():.3f}" if not valid_model_ic.empty else "N/A",
    )
    m2.metric(
        "Ridge IC HAC t-stat",
        f"{hac_mean_test(valid_model_ic)['t_stat']:.2f}"
        if len(valid_model_ic) >= 5 else "N/A",
    )
    m3.metric(
        "Ridge OOS Sharpe",
        f"{performance_summary(model_returns)['Sharpe Ratio']:.2f}"
        if len(model_returns) >= 2 else "N/A",
    )
    m4.metric("Forecast months", f"{len(model_returns)}")

    left, right = st.columns(2)
    with left:
        ic_plot = composite_ic.copy()
        for model_name, model_series in model_ics.items():
            ic_plot[model_name] = model_series
        fig = px.line(
            ic_plot, x=ic_plot.index, y=ic_plot.columns,
            title="Monthly rank IC by characteristic group",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(legend_title_text="", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        wealth = pd.DataFrame({
            "Momentum baseline": combined["Momentum (net)"],
            **{
                f"{name} multi-factor": frame["net_return"]
                for name, frame in model_backtests.items()
            },
        }).dropna()
        if not wealth.empty:
            fig = px.line(
                (1.0 + wealth).cumprod(), title="Net wealth: baseline versus model comparison"
            )
            fig.update_layout(legend_title_text="", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Information-diffusion network")
    st.caption(
        "A directed graph links source stocks whose past returns historically "
        "lead another stock's returns. Its peer-momentum score is compared with "
        "a symmetric contemporaneous-correlation neighbour baseline. Both use "
        "only trailing observations; neither graph is a causal network."
    )
    network_feature_names = [
        "peer_momentum", "peer_momentum_symmetric", "network_in_strength",
        "peer_momentum_placebo", "peer_momentum_excess",
        "peer_momentum_neutralized",
    ]
    network_ic = pd.DataFrame({
        name: information_coefficients(standardized[name], realised)["Rank IC"]
        for name in network_feature_names
    })
    placebo_spread_ic = (
        network_ic["peer_momentum"] - network_ic["peer_momentum_placebo"]
    )
    industry_coverage = int(industry_panel.notna().any(axis=1).sum())
    size_coverage = int(market_cap_panel.notna().any(axis=1).sum())
    n1, n2, n3 = st.columns(3)
    peer_ic = network_ic["peer_momentum"].dropna()
    n1.metric(
        "Peer-momentum mean rank IC",
        f"{peer_ic.mean():.3f}" if not peer_ic.empty else "N/A",
    )
    n2.metric(
        "Peer-momentum HAC t-stat",
        f"{hac_mean_test(peer_ic)['t_stat']:.2f}" if len(peer_ic) >= 5 else "N/A",
    )
    n3.metric(
        "Network feature months",
        f"{int(network_ic.notna().any(axis=1).sum())}",
    )
    n4, n5 = st.columns(2)
    spread_valid = placebo_spread_ic.dropna()
    n4.metric(
        "Peer vs placebo IC spread",
        f"{spread_valid.mean():.3f}" if not spread_valid.empty else "N/A",
        help="Mean monthly rank-IC difference between observed peer momentum and the degree-matched placebo.",
    )
    n5.metric(
        "SIC industry coverage",
        f"{industry_coverage} / {len(industry_panel)} months",
        help="Industry fixed effects are included only when point-in-time SIC data are available. Sharadar currently supplies no SIC field in this adapter.",
    )
    st.caption(
        f"Point-in-time size coverage: {size_coverage} months. The neutralised signal "
        "is the observed-minus-placebo peer score residualised against own momentum, "
        "log market capitalisation and SIC industry fixed effects where available. "
        "Degree-matched placebos preserve every node's in-degree and out-degree."
    )
    fig = px.line(
        network_ic, x=network_ic.index, y=network_ic.columns,
        title="Information-diffusion network: monthly rank IC",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(legend_title_text="", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cross-sectional factor structure")
    corr = pd.concat(
        {name: frame.stack() for name, frame in standardized.items()}, axis=1
    ).corr()
    fig = px.imshow(
        corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
        title="Pooled correlation of standardised characteristics",
    )
    st.plotly_chart(fig, use_container_width=True)
    if not coefficients.dropna(how="all").empty:
        fig = px.line(
            coefficients, x=coefficients.index, y=coefficients.columns,
            title="Walk-forward ridge coefficients",
        )
        fig.update_layout(legend_title_text="", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Predicted-score portfolio diagnostics")
    qmeans = model_quantiles.mean().rename("Mean forward return").rename_axis(
        "Predicted-score bucket"
    ).reset_index()
    fig = px.bar(
        qmeans, x="Predicted-score bucket", y="Mean forward return",
        title="Average next-month return by predicted-score quintile",
    )
    fig.update_layout(yaxis_tickformat=".2%")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Walk-forward model comparison")
    comparison_rows = []
    for model_name, frame in model_backtests.items():
        sample = frame["net_return"].dropna()
        stats = performance_summary(sample) if len(sample) >= 2 else {}
        comparison_rows.append({
            "Model": model_name,
            "OOS R²": model_oos_r2[model_name],
            "Mean rank IC": model_ics[model_name].mean(),
            "CAGR": stats.get("CAGR", np.nan),
            "Volatility": stats.get("Annualised Volatility", np.nan),
            "Sharpe": stats.get("Sharpe Ratio", np.nan),
            "Max drawdown": stats.get("Maximum Drawdown", np.nan),
            "Months": len(sample),
        })
    comparison = pd.DataFrame(comparison_rows).set_index("Model")
    st.dataframe(
        comparison.style.format({
            "OOS R²": "{:.3f}", "Mean rank IC": "{:.3f}",
            "CAGR": "{:.2%}", "Volatility": "{:.2%}",
            "Sharpe": "{:.2f}", "Max drawdown": "{:.2%}",
        }),
        use_container_width=True,
    )

    st.subheader("Point-in-time fundamentals audit")
    initial_filings = filings.loc[filings["revision"] == 0].copy()
    publication_column = "filing_date" if "filing_date" in initial_filings else "available_date"
    initial_filings["reporting_lag_days"] = (
        initial_filings[publication_column] - initial_filings["fiscal_period_end"]
    ).dt.days
    revision_rate = float((filings["revision"] > 0).mean())
    f1, f2, f3 = st.columns(3)
    f1.metric("Median reporting lag", f"{initial_filings['reporting_lag_days'].median():.0f} days")
    f2.metric("Revised vintages", f"{revision_rate:.1%}")
    f3.metric("Filing records", f"{len(filings):,}")
    coverage = pd.DataFrame({
        name: frame.notna().mean(axis=1)
        for name, frame in fundamental_characteristics.items()
    })
    fig = px.line(
        coverage, x=coverage.index, y=coverage.columns,
        title="Cross-sectional availability of fundamental signals",
    )
    fig.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "At each formation date, each fiscal-period observation is selected from "
        "the latest vintage published on or before that date. SEC Company Facts "
        "retains filing dates/accessions, but is not a complete restatement archive."
        if data_source != "Synthetic" else
        "At each formation date, each fiscal-period observation is selected from "
        "the latest vintage published on or before that date. Later synthetic "
        "revisions cannot alter earlier historical signals."
    )
    st.divider()
    st.subheader("Filing revisions · matched-sample incremental test")
    st.caption(
        "The baseline uses 12–1 momentum, reversal, low volatility, value, "
        "profitability, conservative investment and filing freshness. The "
        "augmented model adds ROA revision momentum, book-equity revision "
        "momentum and 365-day changed-vintage count. Both Ridge models use the same 60-month "
        "rolling window, 24-month minimum history, alpha=10 and identical "
        "asset-date observations. Each forecast is trained only on strictly "
        "prior forward-return labels."
    )
    if data_source == "Synthetic":
        st.warning(
            "Synthetic filing vintages validate the mechanics only. Their "
            "revision process is not calibrated to actual restatement behaviour "
            "and cannot establish an equity-market premium."
        )
    delta_r2 = revision_model_summary.loc[
        "Increment", "OOS cross-sectional R2"
    ]
    delta_ic = revision_model_summary.loc["Increment", "Mean OOS rank IC"]
    delta_test = revision_monthly_diagnostics.attrs.get(
        "incremental_rank_ic_hac", {}
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric(
        "Incremental OOS R²",
        f"{delta_r2:.3f}" if np.isfinite(delta_r2) else "N/A",
    )
    r2.metric(
        "Incremental mean rank IC",
        f"{delta_ic:.3f}" if np.isfinite(delta_ic) else "N/A",
    )
    r3.metric(
        "HAC p-value · Δ rank IC",
        f"{delta_test.get('p_value', np.nan):.3f}"
        if np.isfinite(delta_test.get("p_value", np.nan)) else "N/A",
    )
    r4.metric(
        "Matched OOS asset-months",
        f"{int(revision_model_summary.loc['Baseline', 'Asset-date observations']):,}",
    )
    st.markdown("**Nested model comparison**")
    st.dataframe(
        revision_model_summary.style.format({
            "OOS cross-sectional R2": "{:.3f}",
            "Mean OOS rank IC": "{:.3f}",
            "OOS months": "{:.0f}",
            "Asset-date observations": "{:,.0f}",
        }),
        use_container_width=True,
    )
    revision_ic_plot = revision_monthly_diagnostics[
        ["baseline_rank_ic", "augmented_rank_ic", "incremental_rank_ic"]
    ]
    fig = px.line(
        revision_ic_plot,
        x=revision_ic_plot.index,
        y=revision_ic_plot.columns,
        title="Monthly OOS rank IC · baseline versus revision-augmented",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(yaxis_title="Spearman rank IC", legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        "**Exploratory single-feature diagnostics**  "
        "(each feature uses its own available sample; q-values correct the "
        "predeclared feature family)"
    )
    st.dataframe(
        revision_feature_summary.style.format({
            "Mean rank IC": "{:.3f}",
            "HAC t-stat": "{:.2f}",
            "p-value": "{:.3f}",
            "q-value": "{:.3f}",
            "Mean cross-section": "{:.1f}",
        }),
        use_container_width=True,
    )
    st.markdown("**Vintage coverage audit**")
    v1, v2, v3, v4, v5 = st.columns(5)
    v1.metric("Asset-periods with multiple vintages",
              f"{revision_coverage['share_multi_vintage_periods']:.1%}")
    v2.metric("Observed changed-vintage events",
              f"{int(revision_coverage['observed_changed_events']):,}")
    v3.metric("Follow-up vintages",
              f"{int(revision_coverage['followup_vintages']):,}")
    v4.metric(
        "Comparable follow-ups",
        f"{revision_coverage['share_measurable_followup_vintages']:.1%}"
        if np.isfinite(revision_coverage[
            "share_measurable_followup_vintages"
        ]) else "N/A",
    )
    v5.metric(
        "Changes / comparable follow-ups",
        f"{revision_coverage['observed_change_rate_per_measurable_followup_vintage']:.1%}"
        if np.isfinite(revision_coverage[
            "observed_change_rate_per_measurable_followup_vintage"
        ]) else "N/A",
    )
    st.caption(
        "Comparability requires at least one tracked concept (ROA or positive "
        "book equity) to be available in both adjacent vintages. The comparable "
        "follow-up share exposes missing concept coverage; the change rate is "
        "reported both per all follow-ups and per comparable follow-up. Neither "
        "is a true restatement rate: provider archives may omit amendments, and "
        "numeric changes are not classified as errors."
    )
    if not revision_coverage_by_form.empty:
        st.dataframe(revision_coverage_by_form, use_container_width=True)
    st.markdown("**Observed changed-vintage event ledger**")
    if revision_events.empty:
        st.info("No measurable changed-vintage events were observed in the supplied filing history.")
    else:
        st.dataframe(
            revision_events.sort_values("available_date", ascending=False).head(25),
            use_container_width=True,
        )
        st.download_button(
            "Download accession-linked revision event ledger",
            data=revision_events.to_csv(index=False).encode("utf-8"),
            file_name="filing_revision_event_ledger.csv",
            mime="text/csv",
        )
    st.markdown("**Post-publication event study**")
    st.caption(
        "Each filing is mapped to the first month-end strictly after its "
        "conservative public-availability date. The study measures subsequent "
        "1-, 3- and 6-month returns relative to an equal-weight peer benchmark "
        "that excludes the event security. This is descriptive event timing, "
        "not a causal announcement effect; first observed vintages are not "
        "consensus earnings surprises and may not be the issuer's first-ever "
        "filing when provider history is incomplete. The 3- and 6-month windows "
        "overlap, and the event-type × horizon p-value family receives BH correction."
    )
    if filing_event_summary.empty:
        st.info("No filing events have a complete post-availability return window in the selected sample.")
    else:
        st.dataframe(
            filing_event_summary.style.format({
                "Mean abnormal 1m": "{:.2%}",
                "Mean abnormal 3m": "{:.2%}",
                "Mean abnormal 6m": "{:.2%}",
                "HAC t-stat 1m": "{:.2f}",
                "HAC t-stat 3m": "{:.2f}",
                "HAC t-stat 6m": "{:.2f}",
                "HAC p-value 1m": "{:.3f}",
                "HAC p-value 3m": "{:.3f}",
                "HAC p-value 6m": "{:.3f}",
                "BH q-value 1m": "{:.3f}",
                "BH q-value 3m": "{:.3f}",
                "BH q-value 6m": "{:.3f}",
            }),
            use_container_width=True,
        )
        event_plot = filing_event_monthly.reset_index()
        fig = px.line(
            event_plot,
            x="formation_date",
            y="mean_abnormal_1m",
            color="event_type",
            title="Post-filing one-month peer-adjusted returns",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(yaxis_tickformat=".1%", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            "Download filing event-study panel",
            data=filing_event_panel.to_csv(index=False).encode("utf-8"),
            file_name="filing_availability_event_study.csv",
            mime="text/csv",
        )

    revision_download = pd.concat(
        {
            "model_summary": revision_model_summary,
            "feature_summary": revision_feature_summary,
            "monthly_diagnostics": revision_monthly_diagnostics,
            "baseline_predictions": revision_predictions["Baseline"],
            "augmented_predictions": revision_predictions["Baseline + revisions"],
            "forward_returns": revision_predictions["Realised forward returns"],
            "coverage_by_asset": revision_coverage_by_asset.set_index("asset"),
        },
        axis=1,
    )
    st.download_button(
        "Download filing-revision study",
        data=revision_download.to_csv().encode("utf-8"),
        file_name="filing_revision_incremental_study.csv",
        mime="text/csv",
    )
    st.caption(
        "Input snapshot fingerprints · prices "
        + revision_manifest["input_snapshot"]["price_panel_sha256"][:12]
        + " · filings "
        + revision_manifest["input_snapshot"]["filing_panel_sha256"][:12]
    )
    st.download_button(
        "Download reproducibility manifest",
        data=manifest_to_json(revision_manifest),
        file_name="qr1_filing_revision_experiment_manifest.json",
        mime="application/json",
    )

    st.download_button(
        "Download multi-factor research outputs",
        data=pd.concat(
            [
                pd.concat(
                    {name: frame.add_prefix("prediction_") for name, frame in model_predictions.items()},
                    axis=1,
                ),
                composite_ic.add_prefix("rank_ic_"),
                pd.concat(
                    {name: frame.add_prefix("beta_") for name, frame in model_coefficients.items()},
                    axis=1,
                ),
                pd.DataFrame(model_ics),
            ],
            axis=1,
        ).to_csv().encode("utf-8"),
        file_name="multi_factor_research.csv",
        mime="text/csv",
    )
    st.caption(
        "The model is a research baseline, not a production forecasting system. "
        "All models use a 60-month rolling window and at least 24 prior usable "
        "months. Ridge alpha=10; Elastic Net alpha=0.0005 and L1 ratio=0.5; "
        "Fama–MacBeth averages prior monthly OLS slopes."
    )


with tab_ablation:
    st.subheader("Network structure and stability")
    st.caption(
        "These diagnostics describe the directed lead–lag graph estimated from "
        "trailing returns available before each formation date. Edge Jaccard is "
        "the overlap with the preceding graph; effective neighbours is the "
        "inverse concentration of incoming weights. The placebo dispersion column "
        "shows cross-seed standard deviation across the eight degree-preserving rewires."
    )
    left, right = st.columns([1.5, 1])
    with left:
        fig = px.line(
            network_structure_summary,
            x=network_structure_summary.index,
            y=["edge_density", "edge_jaccard"],
            title="Graph density and month-to-month edge persistence",
            labels={"value": "Share / Jaccard", "variable": "Diagnostic"},
        )
        fig.update_layout(hovermode="x unified", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        latest_network_date = network_asset_diagnostics.index.get_level_values(
            "date"
        ).max()
        latest_network_assets = (
            network_asset_diagnostics.xs(latest_network_date, level="date")
            .sort_values("in_strength", ascending=False)
            .head(12)
        )
        st.caption(f"Latest estimated graph: {latest_network_date:%Y-%m}")
        st.dataframe(
            latest_network_assets.style.format({
                "in_strength": "{:.3f}",
                "effective_neighbours": "{:.2f}",
                "incoming_edge_jaccard": "{:.2f}",
                "placebo_peer_momentum_sd": "{:.3f}",
            }),
            use_container_width=True,
        )
    st.download_button(
        "Download network structure diagnostics",
        data=network_asset_diagnostics.to_csv().encode("utf-8"),
        file_name="network_structure_by_asset.csv",
        mime="text/csv",
    )

    st.subheader("Graph-parameter sensitivity")
    st.caption(
        "One parameter changes at a time around the 36-month / five-neighbour / "
        "0.05 correlation-floor specification. When the selected universe exceeds "
        "100 assets, this diagnostic uses a deterministic 100-asset subsample. "
        "The table is descriptive: it does not select or optimise a setting."
    )
    st.dataframe(
        network_sensitivity_summary.style.format({
            "Correlation floor": "{:.2f}",
            "Mean rank IC": "{:.3f}",
            "Net CAGR": "{:.2%}",
            "Net Sharpe": "{:.2f}",
            "Max drawdown": "{:.2%}",
            "Mean one-way turnover": "{:.1%}",
            "Sample assets": "{:,.0f}",
            "Common target observations": "{:,.0f}",
        }),
        use_container_width=True,
    )
    st.download_button(
        "Download graph sensitivity results",
        data=network_sensitivity_summary.to_csv().encode("utf-8"),
        file_name="network_parameter_sensitivity.csv",
        mime="text/csv",
    )

    st.subheader("Does network information add out-of-sample value?")
    st.caption(
        "Seven Ridge specifications are refit at every formation date using only "
        "strictly prior labels. They isolate directed peer momentum, network in-strength, "
        "their combination, a symmetric correlation baseline, neutralised peer momentum, "
        "and a degree-matched placebo against one non-network baseline. Portfolios are "
        "dollar-neutral (100% long / 100% short) and use the selected one-way trading cost. "
        "This is an ablation, not a causal identification design."
    )
    st.info(
        "Common-sample rule: an asset-date is retained only when every baseline feature, "
        "all five candidate network features, and the next-period target are observed. This makes "
        "the variants directly comparable, at the cost of reducing coverage."
    )
    st.dataframe(
        network_ablation_summary.style.format({
            "Mean rank IC": "{:.3f}", "IC HAC t-stat": "{:.2f}",
            "IC HAC p-value": "{:.3f}", "OOS R²": "{:.3f}",
            "Incremental mean rank IC": "{:+.3f}",
            "Incremental IC HAC t-stat": "{:.2f}",
            "Incremental IC HAC p-value": "{:.3f}",
            "Incremental IC q-value": "{:.3f}",
            "Incremental OOS R²": "{:+.3f}",
            "Net CAGR": "{:.2%}", "Net Sharpe": "{:.2f}",
            "Max drawdown": "{:.2%}", "Mean one-way turnover": "{:.1%}",
            "Common target observations": "{:,.0f}",
        }),
        use_container_width=True,
    )
    ablation_ic = pd.DataFrame({
        name: information_coefficients(score, realised)["Rank IC"]
        for name, score in network_ablation_predictions.items()
    })
    left, right = st.columns([1.5, 1])
    with left:
        fig = px.line(
            ablation_ic, x=ablation_ic.index, y=ablation_ic.columns,
            title="Monthly out-of-sample rank IC by specification",
            labels={"value": "Spearman rank IC", "variable": "Specification"},
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#8b95a5")
        fig.update_layout(hovermode="x unified", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        mean_ic = ablation_ic.mean().rename("Mean OOS rank IC").rename_axis(
            "Specification"
        ).reset_index()
        fig = px.bar(
            mean_ic, x="Specification", y="Mean OOS rank IC",
            title="Mean OOS rank IC",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#8b95a5")
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download network ablation outputs",
        data=pd.concat(
            {
                "summary": network_ablation_summary,
                "monthly_rank_ic": ablation_ic,
                "prediction_baseline": network_ablation_predictions["Baseline"],
                "prediction_directed_peer": network_ablation_predictions["Directed lead-lag peer momentum"],
                "prediction_network_in_strength": network_ablation_predictions["Network in-strength"],
                "prediction_directed_plus_strength": network_ablation_predictions["Directed peer momentum + in-strength"],
                "prediction_symmetric_peer": network_ablation_predictions["Symmetric correlation peer momentum"],
                "prediction_neutralised": network_ablation_predictions["Neutralised peer momentum"],
                "prediction_placebo": network_ablation_predictions["Degree-matched placebo"],
            },
            axis=1,
        ).to_csv().encode("utf-8"),
        file_name="network_walk_forward_ablation.csv",
        mime="text/csv",
    )
    st.caption(
        "HAC inference is reported for mean monthly rank IC. Net portfolio metrics "
        "charge turnover costs but do not include borrow fees, financing, market impact, "
        "liquidity constraints or capacity. Missingness is controlled across variants; "
        "the training window and target timing are identical."
    )

with tab_hypothesis:
    st.subheader("Predeclared empirical hypothesis suite")
    if data_source == "Synthetic":
        st.warning(
            "Synthetic data is used to validate the research pipeline. "
            "Its hypothesis results are not empirical evidence about equity markets."
        )
    st.caption(
        "The 15 core hypotheses cover factor effects, accounting information, "
        "network diffusion, and conditional market states. H16–H18 extend the suite "
        "to liquidity, capacity, and terminal-event sensitivity. Mean rank-IC tests use "
        "Newey–West HAC inference; p-values are adjusted together using "
        "Benjamini–Hochberg at a 10% false-discovery-rate threshold. "
        "Supported means evidence consistent with the predeclared sign, not causality."
    )
    supported_count = int((hypothesis_summary["Status"] == "Supported").sum())
    rejected_count = int((hypothesis_summary["Status"] == "Not supported").sum())
    insufficient_count = int(
        (hypothesis_summary["Status"] == "Insufficient evidence").sum()
    )
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Hypotheses", len(hypothesis_summary))
    h2.metric("Supported", supported_count)
    h3.metric("Not supported", rejected_count)
    h4.metric("Insufficient evidence", insufficient_count)

    st.dataframe(
        hypothesis_summary.style.format({
            "Effect": "{:.3f}", "HAC t-stat": "{:.2f}",
            "p-value": "{:.3f}", "q-value": "{:.3f}",
        }),
        use_container_width=True,
    )
    st.caption(
        "The expected sign is specified before evaluation. H01–H14 test mean "
        "monthly cross-sectional rank IC. H15 estimates the change in momentum "
        "rank IC in high-volatility months. A result is labelled insufficient "
        "when fewer than 24 usable months are available."
    )

    st.subheader("Hypothesis time series")
    hypothesis_labels = {
        row["Hypothesis"]: code
        for code, row in hypothesis_summary.iterrows()
    }
    selected_hypothesis = st.selectbox(
        "Select a hypothesis",
        list(hypothesis_labels),
        index=0,
    )
    selected_code = hypothesis_labels[selected_hypothesis]
    if selected_code in hypothesis_ic:
        selected_ic = hypothesis_ic[selected_code].rename("Monthly rank IC")
        fig = px.line(
            x=selected_ic.index, y=selected_ic.values,
            title=f"{selected_code}: {selected_hypothesis}",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(yaxis_title="Spearman rank IC", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "This is a conditional hypothesis. Its estimated effect and HAC "
            "inference are shown in the hypothesis table."
        )

    st.subheader("Cost-aware long–short portfolios")
    st.caption(
        "Each cross-sectional hypothesis is translated into a dollar-neutral "
        "portfolio: long the top signal quantile and short the bottom quantile. "
        "The expected sign is applied before sorting. Gross exposure is 200% "
        "(100% long, 100% short); weights formed at t earn returns from t+1. "
        "Turnover costs use half the L1 change in signed weights. Short borrow, "
        "market impact, financing, and capacity are not yet modelled."
    )
    portfolio_rows = []
    for code, label, _, _, _ in SIGNAL_SPECS:
        frame = hypothesis_portfolios[code]
        sample = frame["net_return"].dropna()
        stats = performance_summary(sample) if len(sample) >= 2 else {}
        portfolio_rows.append({
            "Hypothesis": f"{code} · {label}",
            "CAGR": stats.get("CAGR", np.nan),
            "Sharpe": stats.get("Sharpe Ratio", np.nan),
            "Max drawdown": stats.get("Maximum Drawdown", np.nan),
            "Mean monthly net return": sample.mean() if len(sample) else np.nan,
            "Mean one-way turnover": frame.loc[frame["net_return"].notna(), "turnover"].mean(),
            "Months": len(sample),
        })
    portfolio_table = pd.DataFrame(portfolio_rows).set_index("Hypothesis")
    st.dataframe(
        portfolio_table.style.format({
            "CAGR": "{:.2%}", "Sharpe": "{:.2f}",
            "Max drawdown": "{:.2%}", "Mean monthly net return": "{:.2%}",
            "Mean one-way turnover": "{:.1%}",
        }),
        use_container_width=True,
    )
    if selected_code in hypothesis_portfolios:
        selected_portfolio = hypothesis_portfolios[selected_code]["net_return"].dropna()
        if len(selected_portfolio):
            fig = px.line(
                (1.0 + selected_portfolio).cumprod(),
                title=f"{selected_code}: net long–short wealth (100% long / 100% short)",
            )
            fig.update_layout(yaxis_title="Growth of 1 unit of NAV")
            st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download hypothesis portfolio returns",
        data=pd.concat({
            code: frame[["gross_return", "net_return", "turnover", "cost",
                         "long_exposure", "short_exposure", "net_exposure",
                         "gross_exposure"]]
            for code, frame in hypothesis_portfolios.items()
        }, axis=1).to_csv().encode("utf-8"),
        file_name="hypothesis_long_short_portfolios.csv",
        mime="text/csv",
    )

    st.subheader("Market state and factor crowding")
    regime_left, regime_right = st.columns(2)
    with regime_left:
        fig = px.line(
            hypothesis_regimes,
            x=hypothesis_regimes.index,
            y="factor_crowding",
            title="Cross-sectional factor crowding",
        )
        fig.update_layout(yaxis_title="Mean absolute factor correlation")
        st.plotly_chart(fig, use_container_width=True)
    with regime_right:
        regime_display = hypothesis_regimes.copy()
        regime_display["Regime"] = np.select(
            [
                regime_display["high_volatility"].eq(True),
                regime_display["high_volatility"].eq(False),
            ],
            ["High volatility", "Normal volatility"],
            default="Insufficient history",
        )
        regime_counts = regime_display.groupby("Regime").size().reset_index(name="Months")
        fig = px.bar(
            regime_counts, x="Regime", y="Months",
            title="Lagged market-volatility regime coverage",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download hypothesis results",
        data=hypothesis_summary.to_csv().encode("utf-8"),
        file_name="hypothesis_results.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download monthly hypothesis diagnostics",
        data=hypothesis_ic.join(hypothesis_regimes).to_csv().encode("utf-8"),
        file_name="hypothesis_monthly_diagnostics.csv",
        mime="text/csv",
    )

    st.subheader("Research connections")
    st.markdown(
        "- **Supply-chain information diffusion:** [Duan & Larkin (2025)](https://doi.org/10.1016/j.jempfin.2025.101581) and [Yu, Hu & Zhong (2024)](https://doi.org/10.1016/j.irfa.2024.103223).\
"
        "- **Text-derived firm relationships:** [Zhang et al. (2026)](https://doi.org/10.1016/j.bar.2024.101446) and [Jin (2024)](https://doi.org/10.1016/j.jcorpfin.2023.102525).\
"
        "- **Disclosure timing and information quality:** [Brooks et al. (2024)](https://doi.org/10.1002/jcaf.22665) and [Siano (2025)](https://doi.org/10.1287/mnsc.2024.05417).\
"
        "- **Factor timing after costs:** [Schwarz (2025)](https://doi.org/10.1016/j.jempfin.2024.101560)."
    )
    st.caption(
        "These papers motivate the tests; the dashboard does not reproduce their "
        "data or reported results. Textual-network and LLM-disclosure hypotheses "
        "are research extensions because the current data pipeline does not yet "
        "ingest historical 10-K/10-Q text."
    )


    st.divider()
    st.subheader("Market frictions and implementability · H16–H18")
    st.caption(
        "H16 compares momentum rank IC in the least- and most-liquid thirds using "
        "trailing 63-trading-day average daily dollar volume. H17 compares factor "
        "rankings before and after a 5% ADV participation cap at USD 10 million NAV. "
        "H18 measures the change in momentum IC in months where event-aware returns "
        "differ from raw price returns. Missing volume or event coverage is reported "
        "as insufficient evidence, not imputed."
    )
    st.dataframe(
        market_friction_summary.style.format({
            "Effect": "{:.3f}", "HAC t-stat": "{:.2f}",
            "p-value": "{:.3f}", "q-value": "{:.3f}",
        }),
        use_container_width=True,
    )
    h16_series = market_friction_diagnostics["H16"]["low_minus_high"]
    if h16_series.notna().any():
        fig = px.line(
            h16_series, title="H16 · Low-liquidity minus high-liquidity momentum rank IC"
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(yaxis_title="Rank IC difference")
        st.plotly_chart(fig, use_container_width=True)
    h17_frame = market_friction_diagnostics["H17"]
    if not h17_frame.empty:
        st.markdown("**H17 · Factor Sharpe ranking before and after ADV capacity caps**")
        st.dataframe(h17_frame.style.format("{:.2f}"), use_container_width=True)
    h18_frame = market_friction_diagnostics["H18"]
    if h18_frame["Affected formation month"].any():
        fig = px.line(
            h18_frame[["Raw momentum rank IC", "Event-adjusted momentum rank IC"]],
            title="H18 · Momentum IC sensitivity to terminal-event treatment",
        )
        fig.update_layout(yaxis_title="Spearman rank IC")
        st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download H16–H18 diagnostics",
        data=market_friction_panel.to_csv().encode("utf-8"),
        file_name="market_friction_hypotheses_H16_H18.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Signal robustness · H19–H21")
    st.caption(
        "H19 tests whether prior-month factor crowding predicts current momentum IC. "
        "H20 compares industry-median-relative and absolute momentum on a common sample. "
        "H21 reports momentum IC in point-in-time market-cap terciles. All five "
        "inferential rows share one Benjamini–Hochberg correction. Missing industry "
        "or market-cap metadata is not imputed."
    )
    st.dataframe(
        robustness_summary.style.format({
            "Effect": "{:.3f}", "HAC t-stat": "{:.2f}",
            "p-value": "{:.3f}", "q-value": "{:.3f}",
        }),
        use_container_width=True,
    )
    robustness_left, robustness_right = st.columns(2)
    with robustness_left:
        fig = px.line(
            robustness_diagnostics[
                ["factor_crowding", "lagged_factor_crowding"]
            ],
            title="H19 · Factor crowding and its one-month lag",
        )
        st.plotly_chart(fig, use_container_width=True)
    with robustness_right:
        fig = px.line(
            robustness_diagnostics[
                ["absolute_momentum_rank_ic", "industry_relative_momentum_rank_ic"]
            ],
            title="H20 · Absolute versus industry-relative momentum IC",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
    size_columns = [
        "small_size_momentum_rank_ic",
        "mid_size_momentum_rank_ic",
        "large_size_momentum_rank_ic",
    ]
    fig = px.line(
        robustness_diagnostics[size_columns],
        title="H21 · Momentum rank IC by market-cap tercile",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(yaxis_title="Spearman rank IC")
    st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download H19–H21 robustness diagnostics",
        data=robustness_summary.join(robustness_diagnostics).to_csv().encode("utf-8"),
        file_name="signal_robustness_hypotheses_H19_H21.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Temporal stability · H22–H24")
    st.caption(
        "H22 tests the time trend in monthly 12–1 momentum rank IC. H23 tests "
        "for a level shift at the predeclared sample midpoint. H24 evaluates "
        "1-, 3-, and 6-month cumulative forward-return rank IC; multi-month "
        "targets overlap and use HAC lags of at least horizon minus one. "
        "All five tests share one Benjamini–Hochberg correction."
    )
    st.dataframe(
        temporal_summary.style.format({
            "Effect": "{:.3f}", "HAC t-stat": "{:.2f}",
            "p-value": "{:.3f}", "q-value": "{:.3f}",
        }),
        use_container_width=True,
    )
    temporal_left, temporal_right = st.columns(2)
    with temporal_left:
        fig = px.line(
            temporal_diagnostics[
                ["momentum_rank_ic_1m", "rolling_36m_rank_ic"]
            ],
            title="H22 · Monthly and rolling 36-month momentum rank IC",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
    with temporal_right:
        horizon_columns = [
            "momentum_rank_ic_1m", "momentum_rank_ic_3m",
            "momentum_rank_ic_6m",
        ]
        fig = px.line(
            temporal_diagnostics[horizon_columns],
            title="H24 · Momentum rank IC across forward horizons",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download H22–H24 temporal diagnostics",
        data=temporal_summary.join(temporal_diagnostics).to_csv().encode("utf-8"),
        file_name="temporal_stability_hypotheses_H22_H24.csv",
        mime="text/csv",
    )

with tab_risk:
    st.subheader("Lagged market risk states")
    st.caption(
        "Each state at month t uses only returns through t-1. The market proxy "
        "is the equal-weighted return of the point-in-time eligible universe."
    )
    state_left, state_right = st.columns(2)
    with state_left:
        fig = px.line(
            momentum_risk_states["market_volatility"],
            title="Trailing 12-month annualised market volatility",
        )
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
        fig = px.line(
            momentum_risk_states["market_drawdown"],
            title="Trailing 12-month market drawdown",
        )
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with state_right:
        fig = px.line(
            momentum_risk_states["cross_sectional_dispersion"],
            title="Trailing cross-sectional return dispersion",
        )
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
        fig = px.line(
            momentum_risk_states["market_skewness"],
            title="Trailing 36-month market-return skewness",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Momentum exposure overlays")
    st.caption(
        "Static momentum is compared with market-proxy inverse-volatility, "
        "drawdown/volatility, and negative-skew/volatility de-risking. The "
        "inverse-volatility scaler targets the equal-weighted market proxy, not "
        "the strategy's realised volatility. Scalers are capped at 1.0, so "
        "these overlays reduce exposure but never lever up. Paired net-return "
        "differences use HAC inference; q-values adjust the four overlay tests."
    )
    risk_left, risk_right = st.columns([1.4, 1])
    with risk_left:
        fig = px.bar(
            momentum_risk_summary.reset_index(),
            x="Strategy",
            y="Net Sharpe",
            title="Net Sharpe by momentum risk overlay",
        )
        st.plotly_chart(fig, use_container_width=True)
    with risk_right:
        st.dataframe(
            momentum_risk_regimes.style.format({
                "Mean monthly net return": "{:.2%}",
                "Monthly volatility": "{:.2%}",
                "Worst month": "{:.2%}", "CVaR 5%": "{:.2%}",
                "Mean prior dispersion": "{:.2%}",
            }),
            use_container_width=True,
        )
    st.dataframe(
        momentum_risk_summary.style.format({
            "Net CAGR": "{:.2%}", "Net Sharpe": "{:.2f}",
            "Max drawdown": "{:.2%}", "Worst month": "{:.2%}",
            "CVaR 5%": "{:.2%}", "Mean one-way turnover": "{:.1%}",
            "Mean gross exposure": "{:.2f}",
            "Incremental mean net return": "{:+.3%}",
            "Incremental HAC t-stat": "{:.2f}",
            "Incremental HAC p-value": "{:.3f}",
            "Incremental HAC q-value": "{:.3f}",
        }),
        use_container_width=True,
    )
    st.download_button(
        "Download momentum risk overlay results",
        data=momentum_risk_summary.to_csv().encode("utf-8"),
        file_name="momentum_risk_overlays.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download lagged market risk states",
        data=momentum_risk_states.to_csv().encode("utf-8"),
        file_name="momentum_risk_states.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download monthly risk overlay returns",
        data=momentum_risk_monthly.to_csv().encode("utf-8"),
        file_name="momentum_risk_overlay_returns.csv",
        mime="text/csv",
    )

    left, right = st.columns(2)
    with left:
        sharpe = rolling_sharpe(momentum, window=12)
        fig = px.line(sharpe, title="12-month rolling Sharpe ratio")
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.line(strategy["turnover"], title="Monthly one-way turnover")
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Transaction-cost sensitivity")
    cost_rows = []
    weights = top_quantile_weights(signal, quantile=quantile)
    for bps in (0, 5, 10, 20, 30, 50):
        bt = backtest(returns, weights, cost_bps=bps)
        sample = bt["net_return"].reindex(momentum.index)
        stats = performance_summary(sample)
        cost_rows.append({
            "Cost (bps)": bps, "CAGR": stats["CAGR"],
            "Sharpe": stats["Sharpe Ratio"],
            "Maximum drawdown": stats["Maximum Drawdown"],
        })
    cost_frame = pd.DataFrame(cost_rows)
    fig = px.line(cost_frame, x="Cost (bps)", y="CAGR", markers=True, title="CAGR versus one-way trading cost")
    fig.update_layout(yaxis_tickformat=".1%")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        cost_frame.style.format({
            "CAGR": "{:.2%}", "Sharpe": "{:.2f}",
            "Maximum drawdown": "{:.2%}",
        }),
        use_container_width=True, hide_index=True,
    )

with tab_data:
    st.subheader("Latest factor scores")
    latest = signal.dropna(how="all").iloc[-1].dropna().sort_values(ascending=False)
    st.dataframe(
        latest.rename("Momentum signal").to_frame().style.format("{:.2%}"),
        use_container_width=True,
    )
    st.download_button(
        "Download monthly strategy returns",
        data=combined.to_csv().encode("utf-8"),
        file_name="monthly_returns.csv", mime="text/csv",
    )
    st.download_button(
        "Download factor diagnostics",
        data=ic.join(quantiles).to_csv().encode("utf-8"),
        file_name="factor_diagnostics.csv", mime="text/csv",
    )
    st.download_button(
        "Download performance summary",
        data=summary.to_csv().encode("utf-8"),
        file_name="performance_summary.csv", mime="text/csv",
    )

st.divider()
if data_source == "Sharadar (point-in-time)" and use_sp500_universe:
    st.caption(
        "Research note: the S&P 500 universe is reconstructed at each formation date. "
        "Acquisition cash/stock terms are included where supplied; other terminal "
        "events exit at the last observed monthly close. Sharadar's final market-cap "
        "field is not a per-share delisting recovery. Verify security lineage and "
        "corporate-action handling before interpreting results as executable performance."
    )
elif data_source == "Sharadar (point-in-time)":
    st.caption(
        "Research note: the manually selected Sharadar universe is not survivorship-free. "
        "Use historical S&P 500 membership for point-in-time index eligibility. "
        "Acquisition terms are applied where available; otherwise terminal positions "
        "use an explicit last-trade liquidation convention."
    )
else:
    st.caption(
        "Research note: synthetic and SEC/yfinance modes are exploratory research inputs. "
        "They do not provide a survivorship-bias-free historical universe or complete "
        "delisting treatment. Synthetic performance does not establish a tradable anomaly."
    )
