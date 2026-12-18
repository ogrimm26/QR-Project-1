"""Performance and risk metrics for periodic strategy returns."""

import numpy as np
import pandas as pd


def performance_summary(
    returns: pd.Series, periods_per_year: int = 12, risk_free_rate: float = 0.0
) -> pd.Series:
    """Calculate CAGR, annualised volatility, Sharpe, drawdown and total return."""
    clean = returns.dropna().astype(float)
    if clean.empty:
        raise ValueError("returns must contain observations")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if (clean <= -1).any():
        raise ValueError("returns must be greater than -100%")

    wealth = (1.0 + clean).cumprod()
    years = len(clean) / periods_per_year
    cagr = wealth.iloc[-1] ** (1.0 / years) - 1.0
    volatility = clean.std(ddof=1) * np.sqrt(periods_per_year)
    periodic_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = clean - periodic_rf
    excess_vol = excess.std(ddof=1)
    sharpe = excess.mean() / excess_vol * np.sqrt(periods_per_year) if excess_vol > 0 else np.nan
    drawdown = wealth / wealth.cummax() - 1.0
    return pd.Series({
        "CAGR": cagr,
        "Annualised Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min(),
        "Total Return": wealth.iloc[-1] - 1.0,
    })
