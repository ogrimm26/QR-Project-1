"""Cross-sectional factor signal construction."""

import pandas as pd


def momentum_signal(
    prices: pd.DataFrame, lookback: int = 12, skip: int = 1
) -> pd.DataFrame:
    """Compute cumulative momentum, excluding the most recent skip months."""
    if lookback < 1:
        raise ValueError("lookback must be positive")
    if skip < 0:
        raise ValueError("skip cannot be negative")
    if prices.empty or (prices <= 0).any().any():
        raise ValueError("prices must be non-empty and strictly positive")
    return prices.shift(skip) / prices.shift(lookback + skip) - 1.0
