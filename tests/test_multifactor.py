import numpy as np
import pandas as pd
import pytest

from qr_project.multifactor import (
    build_characteristics,
    composite_factor_scores,
    ridge_walk_forward_predictions,
    standardize_characteristics,
)


def test_characteristics_are_lagged_and_have_expected_signs():
    dates = pd.date_range("2010-01-31", periods=20, freq="ME")
    prices = pd.DataFrame(
        {"up": np.arange(100.0, 120.0), "down": np.arange(120.0, 100.0, -1.0)},
        index=dates,
    )
    raw = build_characteristics(prices)
    assert raw["momentum_6_1"].loc[dates[8], "up"] > 0
    assert raw["momentum_6_1"].loc[dates[8], "down"] < 0
    # At t=13, conventional 12-1 skips the latest month t: P[t-1]/P[t-13].
    expected = prices.loc[dates[12], "up"] / prices.loc[dates[0], "up"] - 1
    assert raw["momentum_12_1"].loc[dates[13], "up"] == pytest.approx(expected)


def test_standardization_is_cross_sectional():
    index = pd.date_range("2020-01-31", periods=2, freq="ME")
    frame = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 3.0, 3.0]], index=index)
    standardized = standardize_characteristics({"x": frame})["x"]
    assert standardized.iloc[0].mean() == pytest.approx(0.0)
    assert standardized.iloc[0].std(ddof=0) == pytest.approx(1.0)
    assert standardized.iloc[1].isna().all()


def test_composites_group_momentum_signals():
    index = pd.date_range("2020-01-31", periods=1, freq="ME")
    cols = list("ABC")
    data = {
        "momentum_12_1": pd.DataFrame([[1.0, 0.0, -1.0]], index=index, columns=cols),
        "momentum_6_1": pd.DataFrame([[1.0, 0.0, -1.0]], index=index, columns=cols),
        "reversal_1m": pd.DataFrame([[0.0, 1.0, -1.0]], index=index, columns=cols),
        "low_volatility": pd.DataFrame([[0.0, -1.0, 1.0]], index=index, columns=cols),
    }
    scores = composite_factor_scores(data)
    assert scores["Momentum"].iloc[0].tolist() == [1.0, 0.0, -1.0]


def test_walk_forward_model_does_not_predict_before_training_history():
    rng = np.random.default_rng(9)
    dates = pd.date_range("2010-01-31", periods=40, freq="ME")
    assets = [f"A{i}" for i in range(8)]
    base = pd.DataFrame(rng.normal(size=(40, 8)), index=dates, columns=assets)
    features = {
        "x": base,
        "z": pd.DataFrame(rng.normal(size=(40, 8)), index=dates, columns=assets),
    }
    target = 0.01 * base + pd.DataFrame(
        rng.normal(scale=0.001, size=(40, 8)), index=dates, columns=assets
    )
    predictions, coefficients = ridge_walk_forward_predictions(
        features, target, train_window=12, min_train_months=8, alpha=1.0
    )
    assert predictions.iloc[:8].isna().all().all()
    assert predictions.iloc[8:].notna().any().any()
    assert coefficients.iloc[8:].notna().any().any()


def test_walk_forward_model_rejects_future_training_configuration():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    frame = pd.DataFrame(np.ones((3, 3)), index=index)
    with pytest.raises(ValueError):
        ridge_walk_forward_predictions(
            {"x": frame}, frame, train_window=2, min_train_months=3
        )



def test_price_characteristics_do_not_forward_fill_across_missing_prices():
    from qr_project.multifactor import build_characteristics

    dates = pd.date_range("2020-01-31", periods=15, freq="ME")
    values = [10.0 + i for i in range(15)]
    values[12] = float("nan")
    prices = pd.DataFrame({"A": values}, index=dates)

    characteristics = build_characteristics(prices)

    assert pd.isna(characteristics["reversal_1m"].loc[dates[13], "A"])
