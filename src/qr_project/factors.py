"""Cross-sectional factor signal construction."""

import pandas as pd


def momentum_signal(
    prices: pd.DataFrame, lookback: int = 12, skip: int = 1
) -> pd.DataFrame:
    """Compute cumulative momentum, omitting the most recent skip months.

    At formation month t, the signal compounds returns ending at t-skip-1.
    Thus lookback=12, skip=1 is the conventional 12–1 signal: returns from
    t-12 through t-2, excluding the most recently completed month t-1.
    """
    if lookback < 1:
        raise ValueError("lookback must be positive")
    if skip < 0:
        raise ValueError("skip cannot be negative")
    if prices.empty or (prices <= 0).any().any():
        raise ValueError("prices must be non-empty and strictly positive")
    return prices.shift(skip + 1) / prices.shift(lookback + 1) - 1.0
