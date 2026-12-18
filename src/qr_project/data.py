"""Deterministic synthetic market data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_daily_returns(
    n_assets: int = 30, n_days: int = 2520, seed: int = 7
) -> pd.DataFrame:
    """Generate correlated daily simple returns for a synthetic equity universe."""
    if n_assets < 2:
        raise ValueError("n_assets must be at least 2")
    if n_days < 30:
        raise ValueError("n_days must be at least 30")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_days)
    columns = [f"Asset_{i:02d}" for i in range(n_assets)]
    market = rng.normal(0.00025, 0.009, size=n_days)
    drift = np.linspace(0.02, 0.12, n_assets) / 252
    volatility = np.linspace(0.009, 0.022, n_assets)
    noise = rng.normal(0.0, volatility, size=(n_days, n_assets))
    values = drift + 0.65 * market[:, None] + noise
    return pd.DataFrame(values, index=dates, columns=columns).clip(lower=-0.95)


def to_monthly_prices(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """Convert daily simple returns into month-end total-return price indices."""
    if daily_returns.empty or daily_returns.isna().any().any():
        raise ValueError("daily_returns must be non-empty and complete")
    if (daily_returns <= -1).any().any():
        raise ValueError("simple returns must be greater than -100%")
    prices = (1.0 + daily_returns).cumprod()
    return prices.resample("ME").last().dropna(how="all")
