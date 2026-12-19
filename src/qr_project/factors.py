"""Cross-sectional factor signal construction."""

import pandas as pd


def momentum_signal(
    prices: pd.DataFrame, lookback: int = 12, skip: int = 1
) -> pd.DataFrame:
    """Compute cumulative momentum, ending skip months before formation.

    At row t, the signal is P[t-skip] / P[t-lookback-skip] - 1.
    skip=1 omits the most recently completed return month t.
    With lookback=12 and skip=1, this is the conventional 12–1 signal:
    the 12-month cumulative return ending at t-1, applied to the
    subsequent return from t to t+1.
    """
    if lookback < 1:
        raise ValueError("lookback must be positive")
    if skip < 0:
        raise ValueError("skip cannot be negative")
    if prices.empty or (prices <= 0).any().any():
        raise ValueError("prices must be non-empty and strictly positive")
    return prices.shift(skip) / prices.shift(lookback + skip) - 1.0
