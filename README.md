# QR Project 1 — Multi-factor Research Lab

A reproducible quantitative research mini-project with an interactive Streamlit dashboard. It starts with a cost-aware momentum strategy, then extends it into grouped cross-sectional characteristics and a leakage-safe, walk-forward ridge model on a synthetic equity universe.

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

How much cross-sectional predictive information is contained in grouped price characteristics, and does a regularised walk-forward model improve on a simple 12–1 momentum baseline after transaction costs?

## Dashboard

- **Performance:** compounded wealth, drawdowns, CAGR, volatility, Sharpe, max drawdown, and full/in-sample/out-of-sample comparisons.
- **Factor diagnostics:** Pearson information coefficient, Spearman rank IC, Newey–West/HAC mean-IC inference, quantile portfolio returns, and long-short spread.
- **Multi-factor lab:** momentum, reversal and low-volatility composites; characteristic correlations; rolling ridge coefficients; rank IC; predicted-score quintile returns; and a net-of-cost comparison against the momentum baseline. The ridge model is refit using only strictly prior formation dates.
- **Risk & robustness:** rolling Sharpe, turnover, and transaction-cost sensitivity.
- **Data:** latest factor scores and CSV downloads for returns, diagnostics, and summary metrics.

Sidebar controls allow changes to universe size, history, momentum lookback, skip period, portfolio breadth, transaction costs, and random seed.

## Research pipeline

1. Generate deterministic correlated daily returns for a synthetic equity universe.
2. Convert daily returns into month-end price indices.
3. Compute 12–1 momentum as P[t−1] / P[t−13] − 1 at formation row t, then apply the signal to the following month's return.
4. Rank assets and form equal-weighted portfolios.
5. Align the formation-date signal with the following month's realised return.
6. Deduct proportional costs using one-way turnover.
7. Build 12–1 and 6–1 momentum, one-month reversal, and trailing low-volatility characteristics using lagged data.
8. Standardise each characteristic cross-sectionally and aggregate related signals into Momentum, Reversal, and Low-volatility groups.
9. Refit an L2-regularised cross-sectional return model on a rolling 60-month window, requiring 24 prior usable months. At formation date t, only labels from dates s < t enter training.
10. Evaluate factor IC, predicted-score quantiles, coefficients, and net portfolio returns alongside the original momentum baseline.

## Statistical definitions

- **12–1 momentum:** at formation row t, use P[t−1] / P[t−13] − 1: a 12-month cumulative return ending one month before the signal date. The backtest applies formation weights to the following month's return.
- **IC / Rank IC:** cross-sectional Pearson / Spearman correlation between the formation-date signal and next month's asset returns.
- **HAC test:** Newey–West heteroskedasticity- and autocorrelation-consistent standard errors for the time-series mean of monthly rank IC.
- **Quantile portfolios:** at each formation date, sort the eligible universe into five groups by signal and calculate equal-weighted next-month returns. Long-short is Q5 minus Q1.
- **Turnover:** one-way traded notional, defined as half the sum of absolute changes in portfolio weights. Initial deployment is charged from zero holdings.

## Code layout

- `app.py` — Streamlit dashboard
- `src/qr_project/data.py` — synthetic market data
- `src/qr_project/factors.py` — momentum signal
- `src/qr_project/backtest.py` — portfolio construction and costs
- `src/qr_project/metrics.py` — performance statistics
- `src/qr_project/research.py` — IC, quantile portfolios, HAC inference, drawdowns
- `src/qr_project/multifactor.py` — lagged characteristics, grouped signals, walk-forward ridge forecasts
- `src/qr_project/run_experiment.py` — command-line experiment and CSV output
- `tests/` — unit and invariant tests

Run the tests with:

    pytest -q

## Important limitations

The universe is synthetic and has heterogeneous expected returns and volatilities. Its results are not evidence of a real-world trading edge. The multi-factor extension uses price-derived characteristics only; it does not include accounting fundamentals, point-in-time filings, or a true liquidity measure. It omits market impact, borrow costs, liquidity constraints, delistings, corporate actions, and point-in-time universe membership. The ridge model is walk-forward in time, but its hyperparameters are fixed rather than tuned in a nested validation loop.


## Research inspiration

The implementation is motivated by recent empirical asset-pricing work:

- **Taming the global factor zoo** (Journal of International Money and Finance, 2026): parsimonious factor selection from a large global anomaly set using iterative LASSO. [DOI: 10.1016/j.jimonfin.2025.103466](https://doi.org/10.1016/j.jimonfin.2025.103466)
- **Cross-sectional expected returns: new Fama–MacBeth regressions in the era of machine learning** (Review of Finance, 2024): regularisation, predictor selection and forecast combination for large characteristic panels. [DOI: 10.1093/rof/rfae027](https://doi.org/10.1093/rof/rfae027)
- **Factor correlation and the cross section of asset returns** (Journal of Empirical Finance, 2024): factor correlation as a source of instability in high-dimensional selection. [DOI: 10.1016/j.jempfin.2024.101497](https://doi.org/10.1016/j.jempfin.2024.101497)
- **Economic aggregation of return signals in global markets** (Journal of Empirical Finance, 2025): grouping related signals into economically interpretable composites. [DOI: 10.1016/j.jempfin.2025.101663](https://doi.org/10.1016/j.jempfin.2025.101663)

This project adapts the research direction into a compact, reproducible teaching/research implementation. It does not reproduce the papers' datasets, factor definitions, or reported empirical results.
