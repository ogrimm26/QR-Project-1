# QR Project 1 — Momentum Research Lab

A reproducible quantitative research mini-project with an interactive Streamlit dashboard. It studies a monthly cross-sectional equity momentum strategy on a synthetic universe and exposes the factor diagnostics, backtest assumptions, and robustness checks.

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

Does a 12–1 momentum strategy generate attractive risk-adjusted returns after transaction costs, and does the result persist out of sample?

## Dashboard

- **Performance:** compounded wealth, drawdowns, CAGR, volatility, Sharpe, max drawdown, and full/in-sample/out-of-sample comparisons.
- **Factor diagnostics:** Pearson information coefficient, Spearman rank IC, Newey–West/HAC mean-IC inference, quantile portfolio returns, and long-short spread.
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
7. Evaluate performance and factor efficacy, including a chronological 70/30 in-sample/out-of-sample split.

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
- `src/qr_project/run_experiment.py` — command-line experiment and CSV output
- `tests/` — unit and invariant tests

Run the tests with:

    pytest -q

## Important limitations

The universe is synthetic and has heterogeneous expected returns and volatilities. Its results are not evidence of a real-world trading edge. This baseline omits market impact, borrow costs, liquidity constraints, delistings, corporate actions, and point-in-time universe membership. The chronological holdout is a basic diagnostic, not a substitute for walk-forward validation or a pre-registered research protocol.
