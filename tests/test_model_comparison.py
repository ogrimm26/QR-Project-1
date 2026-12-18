import numpy as np
import pandas as pd
import pytest

from qr_project.multifactor import (
    cross_sectional_oos_r2,
    walk_forward_model_comparison,
)


def test_walk_forward_comparison_uses_same_prior_history_for_all_models():
    rng = np.random.default_rng(27)
    dates = pd.date_range("2010-01-31", periods=36, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    x = pd.DataFrame(rng.normal(size=(36, 12)), index=dates, columns=assets)
    z = pd.DataFrame(rng.normal(size=(36, 12)), index=dates, columns=assets)
    features = {"x": x, "z": z}
    target = 0.01 * x - 0.005 * z + pd.DataFrame(
        rng.normal(scale=0.001, size=(36, 12)), index=dates, columns=assets
    )

    predictions, coefficients = walk_forward_model_comparison(
        features, target, train_window=12, min_train_months=8,
        ridge_alpha=1.0, elastic_alpha=0.0001,
    )
    assert set(predictions) == {"Ridge", "Elastic Net", "Fama-MacBeth"}
    assert set(coefficients) == set(predictions)
    for model in predictions:
        assert predictions[model].iloc[:8].isna().all().all()
        assert predictions[model].iloc[8:].notna().any().any()
        assert coefficients[model].iloc[8:].notna().any().any()


def test_cross_sectional_oos_r2_is_one_for_perfect_predictions():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    assets = list("ABCD")
    actual = pd.DataFrame(
        np.tile([-0.02, -0.01, 0.01, 0.02], (4, 1)),
        index=dates, columns=assets,
    )
    predicted = actual.sub(actual.mean(axis=1), axis=0)
    assert cross_sectional_oos_r2(predicted, actual) == pytest.approx(1.0)


def test_model_comparison_rejects_invalid_elastic_net_ratio():
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    frame = pd.DataFrame(np.ones((3, 3)), index=dates)
    with pytest.raises(ValueError):
        walk_forward_model_comparison(
            {"x": frame}, frame, train_window=2, min_train_months=2,
            elastic_l1_ratio=1.5,
        )
