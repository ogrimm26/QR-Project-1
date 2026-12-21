# QR Project 1 — Multi-factor Research Lab

A reproducible cross-sectional equity research laboratory with a Streamlit dashboard. The project studies whether price and point-in-time accounting characteristics contain information about subsequent stock returns, and whether that information survives neutralisation, walk-forward evaluation, portfolio construction and transaction costs.

**Research status:** exploratory research infrastructure. A functioning pipeline or statistically significant backtest is not, by itself, evidence of a persistent or executable trading edge.

## What the project studies

The central question is whether accounting characteristics add incremental information beyond price-derived signals, and how regularised forecasts compare with rolling Fama–MacBeth estimates out of sample.

The dashboard brings together:

- **Price signals:** 12–1 momentum, short-term reversal and low volatility.
- **Accounting signals:** value, profitability, conservative investment, ROA trends, leverage and filing-vintage features.
- **Network features:** directed lead–lag peer momentum, a symmetric contemporaneous-correlation benchmark, degree-matched graph placebos, and return-derived network centrality.
- **Forecast models:** Ridge, Elastic Net and rolling Fama–MacBeth.
- **Diagnostics:** Pearson IC, Spearman rank IC, Newey–West/HAC inference, quantile portfolios, cross-sectional OOS R², coefficient paths and factor-crowding diagnostics.
- **Implementation screens:** long-only and dollar-neutral long–short portfolios, turnover and proportional transaction-cost sensitivity.

The 15-hypothesis suite is documented in the [hypothesis catalogue](docs/HYPOTHESIS_CATALOG.md). H01 and H02 have dedicated studies: [12–1 momentum](docs/H01_MOMENTUM_DEEP_DIVE.md) and [short-term reversal](docs/H02_SHORT_TERM_REVERSAL_DEEP_DIVE.md). The low-volatility, value, profitability and conservative-investment studies are linked from the catalogue.

## Run locally

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
streamlit run app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501.

Run the test suite:

```bash
pytest -q
```

The repository is configured for Streamlit Community Cloud. To host it, connect the repository in your own Streamlit Community Cloud account, select branch `main` and entrypoint `app.py`. Deployment requires authorisation in that account.

## Data modes

### Synthetic

Deterministic synthetic market and filing data exercise the research pipeline and its tests. Synthetic results are calibration and software-validation output only; they are not empirical evidence for an asset-pricing effect.

### SEC EDGAR and market prices

- Historical adjusted prices are retrieved through `yfinance`; company facts are retrieved from SEC `data.sec.gov`.
- Provide a descriptive SEC User-Agent containing a contact email.
- Filing accession numbers, forms and SEC acceptance timestamps (where available from submissions metadata) are retained. Partial amendment vintages are preserved by carrying forward each unreported concept only from an earlier vintage of the same fiscal period; values are never backfilled from later filings. The conservative public-availability proxy remains the calendar day after filingDate, while acceptance time is retained for audit.
- SEC Company Facts is an extracted XBRL feed, not a complete historical restatement archive. Issuer-specific concepts and dimensional facts may be absent.

### Sharadar point-in-time

- Uses as-reported quarterly fundamentals (ARQ) and daily prices, with filing-date observations made available from the following calendar day.
- Dividend-adjusted close is used for return calculations; unadjusted close is retained for market-cap calculations.
- Set `SHARADAR_API_KEY` in the environment or enter it in the dashboard. The public test key is restricted to the 30 Dow constituents and the latest five years; broader and deeper history requires a subscription.
- Historical S&P 500 membership can be replayed at monthly formation dates. This is point-in-time index membership, not a complete historical US exchange universe.
- A deterministic sample of active and delisted common stocks is available with a subscribed key. It is a research sample, not a census of all listed securities.
- Permanent security identifiers are used internally to avoid stitching different securities together when ticker labels change or are reused.
- Price and filing panels preserve pre-IPO and post-delisting gaps. Missing returns while a position is held cause the backtest to stop unless a terminal corporate action explains the gap.
- Acquisition cash and stock consideration are incorporated when final terms are supplied. Ordinary delistings without recovery terms use last-trade close as an explicit fallback, not an invented delisting return.

Install the optional data dependencies with:

```bash
pip install -e ".[dev]"
```

For the Sharadar adapter, configure a key as described above. Real-data modes require network access.

## Research and statistical protocol

The main pipeline follows a chronological, point-in-time design:

1. Construct month-end market and accounting panels.
2. Compute signals using information available at each formation date.
3. Select the latest filing vintage whose availability date is no later than that formation date.
4. Form cross-sectional ranks and portfolios.
5. Align formation-date signals with the following holding-period return.
6. Fit forecasting models on prior observations only and compare them on common out-of-sample dates.
7. Report rank IC, forecast metrics, portfolio results, turnover and costs.

Important conventions:

- **12–1 momentum:** at month-end formation row (t), use (P_{t-1}/P_{t-13}-1), skipping the latest completed month (t). The signal predicts the return from (t) to (t+1).
- **Point-in-time filings:** a later revision may affect future signals, never earlier ones.
- **Fama–MacBeth:** estimate cross-sectional slopes in each training month and average them over the rolling training window.
- **Cross-sectional OOS R²:** pooled forecast-error improvement relative to a date-specific cross-sectional-mean benchmark.
- **IC / rank IC:** cross-sectional Pearson / Spearman correlation between the formation signal and next-month returns.
- **HAC inference:** Newey–West standard errors with calendar-month lag matching; missing IC months are not compressed into adjacent observations. See [TEMPORAL_HAC_METHODOLOGY.md](docs/TEMPORAL_HAC_METHODOLOGY.md).
- **Multiplicity:** the predeclared hypothesis suite reports Benjamini–Hochberg adjusted q-values. The threshold is q = 10%; a supported classification also requires at least 24 usable months and the predeclared effect direction. “Not supported” is not proof that a mechanism is false.

See [HYPOTHESIS_CATALOG.md](docs/HYPOTHESIS_CATALOG.md) for definitions, nulls, competing explanations and interpretation limits, and [RESEARCH_PROGRAM.md](docs/RESEARCH_PROGRAM.md) for the broader programme.

## Portfolio accounting and costs

The backtest uses formation weights at month (t) to earn the return from (t) to (t+1). An optional long-only exposure multiplier scales normalized risky weights and holds the residual in cash; the cash leg is included in turnover. Turnover is one-way traded notional: half the L1 change from post-return drifted holdings to the next target. Drift uses post-cost NAV, so transaction costs affect subsequent weights. Dollar-neutral long–short turnover is measured on signed risky positions. Initial deployment is charged from zero holdings.

The current proportional cost model does **not** model cash yield, financing, stock-borrow fees, margin constraints, market impact or capacity. Long–short results are therefore research diagnostics, not a complete execution simulation.

## Repository map

- `app.py` — Streamlit research dashboard
- `src/qr_project/data.py` — synthetic market data
- `src/qr_project/factors.py` — price-factor construction
- `src/qr_project/fundamentals.py` — synthetic filings, revisions and point-in-time accounting signals
- `src/qr_project/fundamental_revisions.py` — point-in-time vintage-to-vintage revision momentum, acceleration, freshness and vintage-depth coverage
- `src/qr_project/revision_study.py` — matched-sample, strictly walk-forward incremental-value tests
- `src/qr_project/filing_event_study.py` — conservative post-availability event timing and peer-adjusted returns
- `src/qr_project/experiment_manifest.py` — input-panel SHA-256 fingerprints and JSON experiment manifests
- `src/qr_project/sec_edgar.py` — SEC company-facts and market-price adapter
- `src/qr_project/sharadar.py` — Sharadar filings, prices, delisting events and S&P 500 membership
- `src/qr_project/multifactor.py` — walk-forward Ridge, Elastic Net and Fama–MacBeth forecasts
- `src/qr_project/network.py` — directed lead–lag and symmetric correlation network features
- `src/qr_project/network_sensitivity.py` — predeclared one-at-a-time graph parameter sensitivity
- `src/qr_project/momentum_risk.py` — lagged market risk states and momentum crash exposure overlays
- `src/qr_project/hypotheses.py` — predeclared hypothesis suite, HAC inference and FDR adjustment
- `src/qr_project/backtest.py` — portfolio construction, cash-aware exposure scaling, drift-aware turnover and transaction costs
- `src/qr_project/research.py` — IC, quantile portfolios and inference
- `docs/` — hypothesis definitions, deep dives, research programme and data notes
- `tests/` — unit, timing, integrity and invariant tests

## Limitations and interpretation

- SEC/yfinance is not a complete point-in-time security master or restatement archive.
- Sharadar coverage and historical action detail depend on subscription and provider coverage. Current identifier mappings still require further historical lineage validation.
- A manually entered universe is not survivorship-bias-free.
- Return-derived network edges are predictive associations, not causal or verified supply-chain links.
- Filing-vintage changes are not analyst-consensus earnings surprises. SEC Company Facts and provider as-reported feeds may not contain every amendment or restatement vintage; observed-change rates are not true restatement rates.
- The model comparison uses fixed research-baseline hyperparameters rather than a fully nested selection procedure.
- Transaction costs are stylised; financing, borrow, market impact, capacity and all execution constraints are not fully represented.

Treat results as exploratory research. Stronger claims require a frozen specification, complete data provenance, robustness across reasonable universes and periods, realistic implementation costs and independent confirmation.

## Research inspiration

The project adapts methodological ideas from work on regularised Fama–MacBeth forecasts, factor selection, factor correlation, information diffusion and point-in-time accounting data. The papers motivate questions and design choices; this repository does not reproduce their datasets or claim their empirical findings.

Selected references and operational definitions are maintained in the [hypothesis catalogue](docs/HYPOTHESIS_CATALOG.md) and [research programme](docs/RESEARCH_PROGRAM.md).
