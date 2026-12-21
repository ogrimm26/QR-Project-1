"""Cross-sectional factor diagnostics and statistical inference."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t
import statsmodels.api as sm


def forward_returns(prices: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Return asset returns over the next horizon months from each date."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    numeric = prices.to_numpy(dtype=float)
    observed = ~np.isnan(numeric)
    if not np.isfinite(numeric[observed]).all() or (numeric[observed] <= 0).any():
        raise ValueError("observed prices must be finite and strictly positive")
    return prices.shift(-horizon).div(prices).sub(1.0)


def information_coefficients(signal: pd.DataFrame, realised_returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate date-wise Pearson IC and Spearman rank IC."""
    if not signal.index.equals(realised_returns.index) or list(signal.columns) != list(realised_returns.columns):
        raise ValueError("signal and realised_returns must have identical axes")
    rows = []
    for date in signal.index:
        pair = pd.concat([
            signal.loc[date].rename("signal"),
            realised_returns.loc[date].rename("return"),
        ], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 3 or pair["signal"].nunique() < 2 or pair["return"].nunique() < 2:
            rows.append((np.nan, np.nan))
            continue
        rows.append((
            pair["signal"].corr(pair["return"]),
            spearmanr(pair["signal"], pair["return"]).statistic,
        ))
    return pd.DataFrame(rows, index=signal.index, columns=["IC", "Rank IC"])


def quantile_portfolio_returns(
    signal: pd.DataFrame, realised_returns: pd.DataFrame, n_quantiles: int = 5
) -> pd.DataFrame:
    """Calculate equal-weighted forward returns for signal-ranked quantiles."""
    if n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2")
    if not signal.index.equals(realised_returns.index) or list(signal.columns) != list(realised_returns.columns):
        raise ValueError("signal and realised_returns must have identical axes")
    output = pd.DataFrame(
        np.nan, index=signal.index,
        columns=[f"Q{i}" for i in range(1, n_quantiles + 1)],
    )
    for date in signal.index:
        pair = pd.concat([
            signal.loc[date].rename("signal"),
            realised_returns.loc[date].rename("return"),
        ], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < n_quantiles:
            continue
        ranks = pair["signal"].rank(method="first")
        buckets = pd.qcut(ranks, q=n_quantiles, labels=False) + 1
        for bucket in range(1, n_quantiles + 1):
            members = pair.loc[buckets == bucket, "return"]
            if not members.empty:
                output.loc[date, f"Q{bucket}"] = members.mean()
    output["Long-Short"] = output[f"Q{n_quantiles}"] - output["Q1"]
    return output


def _monthly_periods(index: pd.Index) -> np.ndarray:
    """Return calendar-month ordinals for a valid, ordered monthly index."""
    periods = index.to_period("M").asi8.astype(int)
    if np.any(np.diff(periods) <= 0):
        raise ValueError("DatetimeIndex must be strictly increasing by month")
    return periods


def hac_mean_test(series: pd.Series, max_lags: int | None = None) -> pd.Series:
    """Test a mean with Newey-West HAC errors, preserving gaps in monthly dates.

    For a DatetimeIndex, lag pairs are matched by calendar-month distance.
    Missing months are not compressed into adjacent observations, and the
    automatic bandwidth is based on the full calendar span rather than the
    number of non-missing observations. Non-datetime indexes retain the
    conventional equally-spaced statsmodels implementation.
    """
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(clean) < 5:
        raise ValueError("at least five observations are required")

    if not isinstance(clean.index, pd.DatetimeIndex):
        if max_lags is None:
            max_lags = max(1, int(4 * (len(clean) / 100) ** (2 / 9)))
        if max_lags < 0 or max_lags >= len(clean):
            raise ValueError("max_lags must be non-negative and smaller than sample size")
        model = sm.OLS(clean.to_numpy(), np.ones((len(clean), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": max_lags}
        )
        return pd.Series({
            "mean": float(model.params[0]),
            "hac_std_error": float(model.bse[0]),
            "t_stat": float(model.tvalues[0]),
            "p_value": float(model.pvalues[0]),
            "observations": int(model.nobs),
            "hac_lags": int(max_lags),
        })

    periods = _monthly_periods(clean.index)
    calendar_span = int(periods[-1] - periods[0] + 1)
    if max_lags is None:
        max_lags = max(1, int(4 * (calendar_span / 100) ** (2 / 9)))
        max_lags = min(max_lags, calendar_span - 1)
    if max_lags < 0 or max_lags >= calendar_span:
        raise ValueError("max_lags must be non-negative and smaller than calendar span")

    values = clean.to_numpy(dtype=float)
    mean = float(values.mean())
    residual = values - mean
    long_run_sum = float(residual @ residual)
    period_to_position = {period: position for position, period in enumerate(periods)}
    for lag in range(1, max_lags + 1):
        pairs = [
            (position, period_to_position[period + lag])
            for position, period in enumerate(periods)
            if period + lag in period_to_position
        ]
        if not pairs:
            continue
        left, right = np.asarray(pairs, dtype=int).T
        weight = 1.0 - lag / (max_lags + 1.0)
        long_run_sum += 2.0 * weight * float(residual[left] @ residual[right])

    standard_error = float(np.sqrt(max(long_run_sum, 0.0) / len(values) ** 2))
    t_stat = mean / standard_error if standard_error > 0.0 else np.nan
    p_value = (
        float(2.0 * student_t.sf(abs(t_stat), df=len(values) - 1))
        if np.isfinite(t_stat) else np.nan
    )
    return pd.Series({
        "mean": mean,
        "hac_std_error": standard_error,
        "t_stat": float(t_stat),
        "p_value": p_value,
        "observations": len(values),
        "hac_lags": int(max_lags),
    })


def rolling_sharpe(returns: pd.Series, window: int = 12) -> pd.Series:
    """Annualised rolling Sharpe ratio for monthly returns."""
    if window < 2:
        raise ValueError("window must be at least 2")
    return returns.rolling(window).mean() / returns.rolling(window).std(ddof=1) * np.sqrt(12)


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute drawdown from the running wealth peak."""
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    return wealth.div(wealth.cummax()).sub(1.0)
