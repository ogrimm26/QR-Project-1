# QR Project 1 — Cross-Sectional Momentum Research

A reproducible mini-project studying a monthly cross-sectional equity momentum strategy on a synthetic universe.

## Research question

Does a 12–1 momentum strategy generate attractive risk-adjusted returns after transaction costs, and does the result persist out of sample?

## Pipeline

1. Generate deterministic correlated daily returns for a synthetic equity universe.
2. Convert daily returns into month-end price indices.
3. Compute 12–1 momentum: trailing 12-month return, excluding the latest month.
4. Rank assets and equal-weight the top quintile.
5. Apply month-end signals to the following month's returns (one-period lag).
6. Deduct proportional costs using one-way turnover.
7. Compare against a monthly equal-weight benchmark; report full-sample, in-sample and out-of-sample metrics.

## Run

Requires Python 3.10+.

    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    python -m qr_project.run_experiment
    pytest

The experiment writes monthly returns and performance summaries to outputs/.

## Structure

- src/qr_project/data.py — synthetic market data
- src/qr_project/factors.py — momentum signal
- src/qr_project/backtest.py — portfolio construction and costs
- src/qr_project/metrics.py — performance statistics
- src/qr_project/run_experiment.py — end-to-end experiment
- tests/test_research.py — unit and invariant tests

## Research extensions

Try alternative momentum horizons, volatility scaling, sector-neutral ranks, alternative weighting schemes, bootstrap confidence intervals, factor attribution, and capacity analysis. Replace synthetic data with a survivorship-bias-aware historical dataset before making claims about investability.

## Limitations

Synthetic results are not evidence of a real trading edge. This baseline omits market impact, borrow costs, liquidity constraints, delistings, corporate actions, and point-in-time universe membership.
