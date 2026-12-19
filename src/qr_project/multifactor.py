"""Multi-factor characteristics and leakage-safe walk-forward prediction.

The implementation is inspired by recent work on parsimonious factor selection,
regularised cross-sectional forecasts, and correlated characteristics. It uses
price-derived signals only; it does not claim to reproduce any cited paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_characteristics(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build lagged price-based characteristics at each month-end formation date.

    Every characteristic uses information available at formation month t.
    Momentum skips the latest completed month t: 12-1 is P[t-1]/P[t-13]-1
    and 6-1 is P[t-1]/P[t-7]-1. One-month reversal uses the return ending
    at t; low volatility uses trailing returns through t-1.
    """
    if prices.empty or (prices <= 0).any().any():
        raise ValueError("prices must be non-empty and strictly positive")
    returns = prices.pct_change(fill_method=None)
    lagged_returns = returns.shift(1)
    return {
        "momentum_12_1": prices.shift(1).div(prices.shift(13)).sub(1.0),
        "momentum_6_1": prices.shift(1).div(prices.shift(7)).sub(1.0),
        "reversal_1m": -returns,
        "low_volatility": -lagged_returns.rolling(12, min_periods=12).std(),
    }


def standardize_characteristics(
    characteristics: dict[str, pd.DataFrame], clip: float = 3.0
) -> dict[str, pd.DataFrame]:
    """Cross-sectionally z-score each characteristic at each date."""
    if not characteristics:
        raise ValueError("at least one characteristic is required")
    if clip <= 0:
        raise ValueError("clip must be positive")
    first = next(iter(characteristics.values()))
    output = {}
    for name, frame in characteristics.items():
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError("all characteristics must have identical axes")
        mean = frame.mean(axis=1)
        std = frame.std(axis=1, ddof=0).replace(0.0, np.nan)
        output[name] = frame.sub(mean, axis=0).div(std, axis=0).clip(-clip, clip)
    return output


def composite_factor_scores(
    standardized: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Aggregate related signals into interpretable economic composites."""
    required = {"momentum_12_1", "momentum_6_1", "reversal_1m", "low_volatility"}
    missing = required.difference(standardized)
    if missing:
        raise ValueError(f"missing characteristics: {sorted(missing)}")
    return {
        "Momentum": standardized["momentum_12_1"].add(
            standardized["momentum_6_1"]
        ).div(2.0),
        "Reversal": standardized["reversal_1m"],
        "Low volatility": standardized["low_volatility"],
    }


def ridge_walk_forward_predictions(
    standardized: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    train_window: int = 60,
    min_train_months: int = 24,
    alpha: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict next-month cross-sectional returns using expanding/rolling ridge.

    At formation date t, the model is trained only on formation dates s < t.
    A historical label at s is the return from s to s+1, which is observable by
    formation date t. Targets are demeaned cross-sectionally to remove common
    market moves. Returns (predictions, coefficients), both indexed by date.
    """
    if not standardized:
        raise ValueError("at least one characteristic is required")
    if train_window < 1 or min_train_months < 2 or min_train_months > train_window:
        raise ValueError("invalid training-window configuration")
    if alpha < 0:
        raise ValueError("alpha cannot be negative")

    names = list(standardized)
    first = standardized[names[0]]
    if not first.index.equals(forward_returns.index) or not first.columns.equals(
        forward_returns.columns
    ):
        raise ValueError("features and forward_returns must have identical axes")
    for frame in standardized.values():
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError("all characteristics must have identical axes")

    dates, assets = first.index, first.columns
    predictions = pd.DataFrame(np.nan, index=dates, columns=assets)
    coefficients = pd.DataFrame(np.nan, index=dates, columns=names)

    for current in range(len(dates)):
        start = max(0, current - train_window)
        x_blocks, y_blocks = [], []
        usable_months = 0

        for past in range(start, current):
            date = dates[past]
            x_frame = pd.concat(
                [standardized[name].loc[date].rename(name) for name in names],
                axis=1,
            )
            y = forward_returns.loc[date].rename("target")
            sample = x_frame.join(y).replace([np.inf, -np.inf], np.nan).dropna()
            if len(sample) < 3:
                continue
            x_blocks.append(sample[names].to_numpy(dtype=float))
            y_values = sample["target"].to_numpy(dtype=float)
            y_blocks.append(y_values - y_values.mean())
            usable_months += 1

        if usable_months < min_train_months:
            continue

        x_train = np.vstack(x_blocks)
        y_train = np.concatenate(y_blocks)
        gram = x_train.T @ x_train
        beta = np.linalg.solve(gram + alpha * np.eye(len(names)), x_train.T @ y_train)

        current_x = pd.concat(
            [standardized[name].loc[dates[current]].rename(name) for name in names],
            axis=1,
        )
        valid = current_x.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
        if valid.any():
            predictions.loc[dates[current], valid] = (
                current_x.loc[valid, names].to_numpy(dtype=float) @ beta
            )
        coefficients.loc[dates[current]] = beta

    return predictions, coefficients


def walk_forward_model_comparison(
    standardized: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    train_window: int = 60,
    min_train_months: int = 24,
    ridge_alpha: float = 10.0,
    elastic_alpha: float = 0.0005,
    elastic_l1_ratio: float = 0.5,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Compare Ridge, Elastic Net, and rolling Fama-MacBeth forecasts.

    All methods use the same strictly-prior rolling training window and the
    same complete-case monthly cross sections. Fama-MacBeth averages the
    month-by-month OLS characteristic slopes over the training window.
    """
    from sklearn.linear_model import ElasticNet

    if not standardized:
        raise ValueError("at least one characteristic is required")
    if train_window < 1 or min_train_months < 2 or min_train_months > train_window:
        raise ValueError("invalid training-window configuration")
    if ridge_alpha < 0 or elastic_alpha < 0:
        raise ValueError("regularisation strengths cannot be negative")
    if not 0.0 <= elastic_l1_ratio <= 1.0:
        raise ValueError("elastic_l1_ratio must be between zero and one")

    names = list(standardized)
    first = standardized[names[0]]
    if not first.index.equals(forward_returns.index) or not first.columns.equals(
        forward_returns.columns
    ):
        raise ValueError("features and forward_returns must have identical axes")
    for frame in standardized.values():
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError("all characteristics must have identical axes")

    dates, assets = first.index, first.columns
    model_names = ("Ridge", "Elastic Net", "Fama-MacBeth")
    predictions = {
        name: pd.DataFrame(np.nan, index=dates, columns=assets)
        for name in model_names
    }
    coefficients = {
        name: pd.DataFrame(np.nan, index=dates, columns=names)
        for name in model_names
    }

    for current in range(len(dates)):
        start = max(0, current - train_window)
        x_blocks, y_blocks, fm_betas, fm_intercepts = [], [], [], []

        for past in range(start, current):
            date = dates[past]
            x_frame = pd.concat(
                [standardized[name].loc[date].rename(name) for name in names],
                axis=1,
            )
            y = forward_returns.loc[date].rename("target")
            sample = x_frame.join(y).replace([np.inf, -np.inf], np.nan).dropna()
            if len(sample) < max(3, len(names) + 1):
                continue

            x_values = sample[names].to_numpy(dtype=float)
            y_values = sample["target"].to_numpy(dtype=float)
            y_demeaned = y_values - y_values.mean()
            x_blocks.append(x_values)
            y_blocks.append(y_demeaned)

            design = np.column_stack([np.ones(len(x_values)), x_values])
            fm_beta = np.linalg.lstsq(design, y_demeaned, rcond=None)[0]
            fm_intercepts.append(float(fm_beta[0]))
            fm_betas.append(fm_beta[1:])

        if len(x_blocks) < min_train_months:
            continue

        x_train = np.vstack(x_blocks)
        y_train = np.concatenate(y_blocks)
        gram = x_train.T @ x_train
        ridge_beta = np.linalg.solve(
            gram + ridge_alpha * np.eye(len(names)), x_train.T @ y_train
        )
        elastic = ElasticNet(
            alpha=elastic_alpha,
            l1_ratio=elastic_l1_ratio,
            fit_intercept=False,
            max_iter=20_000,
            tol=1e-6,
        )
        elastic.fit(x_train, y_train)
        fm_beta = np.mean(np.vstack(fm_betas), axis=0)
        fm_intercept = float(np.mean(fm_intercepts))

        current_x = pd.concat(
            [standardized[name].loc[dates[current]].rename(name) for name in names],
            axis=1,
        )
        valid = current_x.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
        if not valid.any():
            continue
        x_current = current_x.loc[valid, names].to_numpy(dtype=float)

        beta_by_model = {
            "Ridge": ridge_beta,
            "Elastic Net": elastic.coef_,
            "Fama-MacBeth": fm_beta,
        }
        for model_name, beta in beta_by_model.items():
            intercept = fm_intercept if model_name == "Fama-MacBeth" else 0.0
            predictions[model_name].loc[dates[current], valid] = (
                intercept + x_current @ beta
            )
            coefficients[model_name].loc[dates[current]] = beta

    return predictions, coefficients


def cross_sectional_oos_r2(
    predictions: pd.DataFrame, realised_returns: pd.DataFrame
) -> float:
    """Pooled OOS R² versus each date's eligible-universe mean-return benchmark."""
    if not predictions.index.equals(realised_returns.index) or not predictions.columns.equals(
        realised_returns.columns
    ):
        raise ValueError("predictions and realised_returns must have identical axes")

    squared_errors = 0.0
    benchmark_sum_squares = 0.0
    observations = 0
    for date in predictions.index:
        pair = pd.concat(
            [
                predictions.loc[date].rename("prediction"),
                realised_returns.loc[date].rename("actual"),
            ],
            axis=1,
        ).replace([np.inf, -np.inf], np.nan).dropna()
        if pair.empty:
            continue
        demeaned = pair["actual"] - pair["actual"].mean()
        squared_errors += float(
            np.square(pair["actual"] - pair["prediction"]).sum()
        )
        benchmark_sum_squares += float(np.square(demeaned).sum())
        observations += len(pair)

    if observations == 0 or benchmark_sum_squares <= 0:
        return float("nan")
    return 1.0 - squared_errors / benchmark_sum_squares
