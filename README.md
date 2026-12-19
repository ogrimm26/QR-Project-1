- **H03 Low-volatility Premium Deep Dive:** a dedicated study separating trailing total volatility, market beta and a one-factor residual-volatility proxy, with point-in-time neutralisation diagnostics, quintile spreads, HAC/bootstrap inference, and net long-only implementation. Synthetic calibration is not empirical evidence.\n# QR Project 1 — Multi-factor Research Lab
- **H04 Value Deep Dive:** point-in-time book-to-market with filing-vintage controls, negative-equity exclusion, size/industry/profitability/investment/leverage and momentum/reversal neutralisation, quintile spreads and net dollar-neutral portfolio analysis.\n
A quantitative research mini-project with an interactive Streamlit dashboard. It combines price and accounting characteristics from either reproducible synthetic filings or a real-data path using SEC EDGAR and adjusted market prices, then compares Ridge, Elastic Net, and rolling Fama–MacBeth forecasts under a common walk-forward protocol.

## Launch the dashboard

Requires Python 3.10+.

    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    streamlit run app.py

Open the local URL printed by Streamlit (normally http://localhost:8501).

### Publish a hosted dashboard

The repository is prepared for Streamlit Community Cloud:

1. Sign in to Streamlit Community Cloud with GitHub.
2. Create an app from this repository, using branch `main` and entrypoint `app.py`.
3. Deploy. The platform installs the packages listed in `requirements.txt`.

The hosted app will update when changes are pushed to the selected branch. Hosting requires you to authorize the deployment in your own Streamlit account.

## Research question

Do point-in-time accounting characteristics add cross-sectional predictive information beyond price signals, and how do regularised forecasts compare with rolling Fama–MacBeth estimates out of sample?

## Real-data mode

The dashboard has three data modes: **Synthetic**, **SEC EDGAR + market prices**, and **Sharadar (point-in-time)**.

- Enter a cross-section of US ticker symbols (at least eight).
- Supply a descriptive SEC User-Agent containing a contact email, as required by EDGAR fair-access guidance.
- Adjusted historical prices are retrieved through `yfinance`; US-GAAP company facts are retrieved from SEC `data.sec.gov`.
- SEC observations are joined within filing accession numbers. The reported filing date is retained, while `available_date` is conservatively set to the following calendar day because the Company Facts API does not provide an intraday availability timestamp.
- Filing vintages are retained by fiscal period and filing date. Later filings do not rewrite earlier signals in the project's point-in-time selection logic.

Install with `pip install -e ".[dev]"` (the `yfinance` dependency is included). SEC mode requires an internet connection and SEC User-Agent contact information.

### Sharadar mode

- Select **Sharadar (point-in-time)** and enter a comma-separated US ticker universe.
- The dashboard retrieves as-reported quarterly fundamentals (ARQ) and daily prices from Sharadar. Filing-date observations are made available from the following calendar day, conservatively avoiding same-day look-ahead when no intraday publication time is supplied.
- Dividend-adjusted close is used for return calculations; unadjusted close is kept separately for market-cap calculations.
- Set `SHARADAR_API_KEY` in the environment or enter a key in the sidebar. The default public test key is limited to the 30 Dow Jones constituents and the latest five years; a subscription is required for the broader active/delisted universe and deeper history.
- Enable **Use historical S&P 500 membership** to fetch the union of securities appearing in the requested period's quarterly snapshots and effective additions/removals, then reconstruct index eligibility at every monthly formation date.
- Enable **Sample the broader US common-stock universe** to draw a deterministic sample (100–2,000 securities) from Sharadar's active and delisted SEP common-stock securities master. ADRs and Canadian common stocks are included; secondary share classes and funds are excluded. This is a reproducible research sample, not the complete market universe. The public test key cannot price this broad sample; a subscribed key is required.
- All Sharadar panels use namespaced permanent security identifiers (PT:<permaticker>) internally. Ticker labels remain provider-facing input only, so historical ticker changes and ticker reuse do not splice two different securities into one return or filing history.
- Price and fundamental requests are batched to keep API queries bounded. The securities panel preserves pre-IPO and post-delisting gaps rather than forward-filling prices or dropping every security that lacks a complete history. Cross-sectional signals, model training, portfolio weights and the equal-weight benchmark are restricted to securities eligible at each formation date.
- Corporate-action terminal dates are treated as last-trade dates. For acquisitions, final cash-per-share and stock-exchange-ratio terms are valued using the acquirer's unadjusted close on the target's last trade date; cash and stock components are additive when both are supplied. For ordinary delistings without per-share recovery terms, the position exits at the last observed close. Sharadar's generic delisted-action value is final market capitalisation, not a per-share recovery. Subsequent missing returns are treated as cash (zero return), and positions cannot be re-formed after the terminal date. Missing returns while a position is held and no terminal action explains the gap cause the backtest to stop rather than silently assume zero.

The Sharadar adapter lives in `src/qr_project/sharadar.py`. It keeps provider-specific fields at the boundary and returns the same filing schema consumed by the point-in-time characteristics engine. The public test key can validate the API plumbing but is restricted to the 30 Dow constituents and five years across the sample tables; it cannot demonstrate the full delisted universe or a complete 500-name S&P membership history. A subscribed key is needed to validate those capabilities end to end. Sharadar describes its ARQ/ARY/ART dimensions as as-reported observations indexed by filing date; MR dimensions include restatements and should not be substituted into historical backtests.


**Data limitations:** SEC Company Facts is a convenient extracted XBRL feed, not a complete historical restatement archive. It may omit issuer-specific/custom taxonomy facts, dimensional facts, or required concepts. Annual duration facts can appear where a quarterly fact is unavailable. `yfinance` is a convenient research interface, not an institutional point-in-time market-data vendor. The Sharadar S&P 500 mode provides point-in-time index membership for the S&P 500 only; it is not a complete historical US exchange universe. Acquisition consideration is incorporated where Sharadar supplies final cash/stock terms; ordinary delistings without recovery terms still use last-trade close as an explicit fallback rather than an invented delisting return. The current permaticker mapping uses Sharadar's current securities master to assign stable IDs to its rewired historical ticker labels; it is not a time-versioned security-master snapshot. Full identifier lineage for every historical corporate action and every corporate-action adjustment still require further validation. Treat outputs as exploratory research, not a tradable performance record.

## Dashboard

- **Performance:** compounded wealth, drawdowns, CAGR, volatility, Sharpe, max drawdown, and full/in-sample/out-of-sample comparisons.
- **Factor diagnostics:** Pearson information coefficient, Spearman rank IC, Newey–West/HAC mean-IC inference, quantile portfolio returns, and long-short spread.
- **Multi-factor lab:** point-in-time book-to-market, gross profitability, asset growth, return on assets and leverage; momentum, reversal and low-volatility price signals; factor correlations; Ridge, Elastic Net and rolling Fama–MacBeth model comparison; cross-sectional OOS R², rank IC, predicted-score quintile returns, coefficient paths and net-of-cost portfolios. The filing audit shows reporting lags, revision frequency and signal availability.
- **Risk & robustness:** rolling Sharpe, turnover, and transaction-cost sensitivity.
- **Data:** latest factor scores and CSV downloads for returns, diagnostics, and summary metrics.
- **H01 Momentum Deep Dive:** a dedicated research page for the conventional skipped-month definition, raw-signal rank IC, HAC and block-bootstrap uncertainty, neutralisation, quintile monotonicity, chronological stability, turnover, and net long–short returns.
- **H02 Short-term Reversal Deep Dive:** a dedicated study of latest-month reversal, size/industry neutralisation, lagged liquidity concentration, daily final-five-session decomposition, optional closing-midquote comparison, and net portfolio economics. Synthetic calibration is clearly labelled.

Sidebar controls allow changes to universe size, history, momentum lookback, skip period, portfolio breadth, transaction costs, and random seed.

## Hypothesis lab

The dashboard includes a predeclared suite of **15 empirical hypotheses** spanning momentum, reversal, low volatility, value, profitability, investment, return-network diffusion, network centrality, accounting trends, filing freshness/timeliness, filing-vintage revisions, price/fundamental confirmation, and volatility-state dependence.

The suite reports monthly rank ICs, Newey–West HAC statistics, raw p-values, Benjamini–Hochberg adjusted q-values, observation counts, and an evidence classification. H01–H14 also have dollar-neutral 100% long / 100% short portfolios with lagged holdings, turnover, and proportional transaction costs; short-borrow fees, financing, market impact and capacity remain outside the model. The false-discovery-rate screening threshold is a BH-adjusted q-value of 10%, with at least 24 usable months required for a "Supported" or "Not supported" classification. A factor-crowding diagnostic is also displayed.

See [docs/HYPOTHESIS_CATALOG.md](docs/HYPOTHESIS_CATALOG.md) for operational definitions, nulls/competing explanations, recent research references, and limitations. H01 now has a dedicated [12–1 momentum deep dive](docs/H01_MOMENTUM_DEEP_DIVE.md) and dashboard page covering exact timing, neutralisation, dependence-aware inference, quantile monotonicity, turnover, and costs. Synthetic mode validates the research code but cannot establish real-world asset-pricing effects. Filing revision surprise is computed from successive vintages of the same fiscal-period ROA; it is not a consensus earnings surprise.

## Research programme

The project now includes a dedicated research programme covering information diffusion through stock networks, accounting revision dynamics, regime-conditioned factor premia, factor redundancy, and portfolio implementability. It records explicit hypotheses, nulls, competing explanations, and falsification tests rather than treating positive backtest results as proof of an anomaly.

The first network experiment builds a point-in-time directed lead–lag graph from historical monthly returns. Peer momentum and network in-strength enter the existing walk-forward model comparison. See [docs/RESEARCH_PROGRAM.md](docs/RESEARCH_PROGRAM.md) for the research questions, literature, statistical protocol, and next milestones. Network edges are predictive associations, not causal links.

## Research pipeline

1. Generate deterministic correlated daily returns for a synthetic equity universe.
2. Convert daily returns into month-end price indices.
3. Compute conventional 12–1 momentum as P[t−1] / P[t−13] − 1 at month-end formation row t, omitting the latest completed month t, then apply the signal to the following month's return.
4. Rank assets and form equal-weighted portfolios.
5. Align the formation-date signal with the following month's realised return.
6. Deduct proportional costs using one-way turnover.
7. Generate quarterly synthetic financial statements with 35–75 calendar-day initial reporting lags and occasional later revisions.
8. At each monthly formation date, select only filing vintages whose publication date is no later than that date. Derive book-to-market, gross profitability, asset growth, return on assets and leverage.
9. Combine accounting characteristics with lagged price signals and standardise each characteristic cross-sectionally.
10. Refit Ridge and Elastic Net models on a rolling 60-month window. Estimate Fama–MacBeth characteristic payoffs by running a cross-sectional OLS each prior month and averaging the slopes over the same window. All models require 24 prior usable months.
11. Compare rank IC, cross-sectional out-of-sample R², predicted-score quintiles, coefficients and net portfolio returns on identical forecast dates.

## Point-in-time filing data contract

`build_pit_fundamental_characteristics` accepts a provider-neutral filing table with one row per asset, fiscal period and vintage:

| Field | Meaning |
|---|---|
| `asset` | Stable security identifier |
| `fiscal_period_end` | End of the accounting period |
| `available_date` | First date this particular vintage was public |
| `revision` | Vintage sequence number |
| `book_equity`, `total_assets`, `revenue`, `gross_profit`, `operating_income`, `total_debt` | Accounting fields |
| `shares_outstanding` | Shares used to estimate formation-date market capitalisation |

`validate_filings` checks date ordering, duplicate vintage timestamps, numeric fields and denominator validity. To use a real dataset, map its original filing/publication timestamp and each historical vintage into this schema; do not substitute fiscal-period end dates for publication dates or overwrite older vintages with restated values.

## Statistical definitions

- **12–1 momentum:** at month-end formation row t, use P[t−1] / P[t−13] − 1. This uses the 12-month return ending at t−1 and skips the latest completed month t; the signal predicts the return from t to t+1.
- **Point-in-time filing:** each fiscal-period observation is represented by its latest vintage with `available_date` no later than the formation date. A later revision can affect future signals, never earlier ones.
- **Fundamental characteristics:** book-to-market = book equity / market capitalisation; gross profitability = gross profit / total assets; asset growth = negative year-over-year total-asset growth; ROA = operating income / total assets; leverage = negative total debt / total assets.
- **Fama–MacBeth:** estimate cross-sectional OLS slopes separately for each training month, then average those slopes over the rolling training window to forecast the next cross section.
- **Cross-sectional OOS R²:** one minus pooled squared forecast errors divided by the pooled squared demeaned returns, using the date-specific cross-sectional mean as the zero-information benchmark.
- **IC / Rank IC:** cross-sectional Pearson / Spearman correlation between the formation-date signal and next month's asset returns.
- **HAC test:** Newey–West heteroskedasticity- and autocorrelation-consistent standard errors for the time-series mean of monthly rank IC.
- **Quantile portfolios:** at each formation date, sort the eligible universe into five groups by signal and calculate equal-weighted next-month returns. Long-short is Q5 minus Q1.
- **Turnover:** one-way traded notional, defined as half the L1 change from post-return, drifted holdings to the new target. Drift uses post-cost NAV, so transaction costs affect subsequent portfolio weights. Long-only turnover includes the cash leg; dollar-neutral long–short turnover is measured on signed risky positions (cash financing is not separately charged). Initial deployment is charged from zero holdings, alongside the first holding-period return. This is a fully funded, zero-cash-yield accounting convention; financing, borrow fees, margin constraints and market impact are not modelled.

## Code layout

- `app.py` — Streamlit dashboard
- `src/qr_project/data.py` — synthetic market data
- `src/qr_project/factors.py` — momentum signal
- `src/qr_project/backtest.py` — long-only and dollar-neutral long–short portfolio construction and costs
- `src/qr_project/metrics.py` — performance statistics
- `src/qr_project/research.py` — IC, quantile portfolios, HAC inference, drawdowns
- `src/qr_project/multifactor.py` — lagged price signals, Ridge/Elastic Net/Fama–MacBeth walk-forward forecasts, OOS R²
- `src/qr_project/network.py` — directed lead–lag return networks, peer momentum, and network in-strength
- `src/qr_project/hypotheses.py` — 15 predeclared empirical hypotheses, filing-vintage signals, HAC inference, and FDR adjustment
- `src/qr_project/momentum_deep_dive.py` — dedicated H01 momentum robustness, neutralisation, bootstrap, and portfolio diagnostics
- `src/qr_project/reversal_deep_dive.py` — H02 short-term reversal, liquidity, daily decomposition, and portfolio diagnostics
- `docs/HYPOTHESIS_CATALOG.md` — operational hypothesis definitions and recent literature connections
- `docs/RESEARCH_PROGRAM.md` — research hypotheses, literature connections, falsification tests, and implementation roadmap
- `src/qr_project/fundamentals.py` — synthetic filings, publication lags, revision vintages, point-in-time accounting signals
- `src/qr_project/sec_edgar.py` — SEC company-facts adapter, accession-aware filing vintages, adjusted market-price loader
- `src/qr_project/sharadar.py` — Sharadar as-reported filing adapter, adjusted/unadjusted prices, delisting events, and S&P 500 membership replay
- `src/qr_project/run_experiment.py` — command-line experiment and CSV output
- `tests/` — unit and invariant tests

Run the tests with:

    pytest -q

## Important limitations

Synthetic mode remains available. SEC mode uses SEC XBRL and adjusted prices, but it is not a survivorship-bias-free or fully restatement-aware dataset. Sharadar mode supports historical S&P 500 membership and deterministic samples from the active/delisted common-stock securities master. The broader sample is not a complete census of all US listed securities, and all-universe-scale daily downloads remain intentionally out of scope for the interactive dashboard. Results are not evidence of a real-world trading edge. The project does not yet include complete execution/settlement treatment, market impact, borrow costs, liquidity constraints or a fully point-in-time security master. Model hyperparameters are fixed rather than selected in a nested validation loop; the model comparison is a research baseline, not a production forecast.


## Research inspiration

The implementation is motivated by recent empirical asset-pricing work:

- **Taming the global factor zoo** (Journal of International Money and Finance, 2026): parsimonious factor selection from a large global anomaly set using iterative LASSO. [DOI: 10.1016/j.jimonfin.2025.103466](https://doi.org/10.1016/j.jimonfin.2025.103466)
- **Cross-sectional expected returns: new Fama–MacBeth regressions in the era of machine learning** (Review of Finance, 2024): regularisation, predictor selection and forecast combination for large characteristic panels. [DOI: 10.1093/rof/rfae027](https://doi.org/10.1093/rof/rfae027)
- **Factor correlation and the cross section of asset returns** (Journal of Empirical Finance, 2024): factor correlation as a source of instability in high-dimensional selection. [DOI: 10.1016/j.jempfin.2024.101497](https://doi.org/10.1016/j.jempfin.2024.101497)
- **Economic aggregation of return signals in global markets** (Journal of Empirical Finance, 2025): grouping related signals into economically interpretable composites. [DOI: 10.1016/j.jempfin.2025.101663](https://doi.org/10.1016/j.jempfin.2025.101663)

This project adapts the research direction into a compact, reproducible teaching/research implementation. It does not reproduce the papers' datasets, factor definitions, or reported empirical results.


### Additional research references

- Han, He, Rapach and Zhou (2024), **Cross-sectional expected returns: new Fama–MacBeth regressions in the era of machine learning**, *Review of Finance*. The paper develops regularised Fama–MacBeth forecasts, predictor selection and forecast combination for large characteristic panels. [DOI: 10.1093/rof/rfae027](https://doi.org/10.1093/rof/rfae027)
- Lyle, Siano and Yohn (2026 revision), **Re-Adjusted Financial Statement Data: Challenges and Implications for Empirical Research**. Using point-in-time Compustat snapshots, the authors document substantial historical revisions and show that data vintages can materially change accounting-anomaly inferences. [SSRN 5107985](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5107985)
- **Anomaly Time** (2024), *Journal of Finance*. Uses first-public-release dates to study how anomaly signals should be timed relative to information releases. [DOI: 10.1111/jofi.13372](https://doi.org/10.1111/jofi.13372)

The synthetic implementation borrows the methodological concerns, not the papers' data or empirical findings.
