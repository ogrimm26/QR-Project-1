import numpy as np
import pandas as pd
import pytest

from qr_project.network import (
    build_network_characteristics,
    estimate_lead_lag_network,
)


def test_lead_lag_network_recovers_directed_source_to_target_edge():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2010-01-31", periods=120, freq="ME")
    assets = [f"A{i}" for i in range(20)]
    source = pd.DataFrame(
        rng.normal(size=(120, 20)), index=dates, columns=assets
    )
    target = pd.DataFrame(
        rng.normal(size=(120, 20)), index=dates, columns=assets
    )
    target["A1"] = 0.9 * source["A0"] + rng.normal(scale=0.2, size=120)

    weights, strength = estimate_lead_lag_network(
        source, target, n_neighbors=3, min_observations=60,
        min_correlation=0.1,
    )

    assert weights.loc["A0", "A1"] > 0.0
    assert weights.loc["A1", "A0"] == 0.0
    assert weights["A1"].sum() == pytest.approx(1.0)
    assert strength["A1"] > 0.1
    assert np.allclose(np.diag(weights), 0.0)


def test_lead_lag_network_is_sparse_and_requires_minimum_history():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-31", periods=12, freq="ME")
    frame = pd.DataFrame(rng.normal(size=(12, 8)), index=dates)

    weights, strength = estimate_lead_lag_network(
        frame, frame, n_neighbors=2, min_observations=20
    )

    assert (weights.to_numpy() == 0.0).all()
    assert (strength == 0.0).all()


def test_network_characteristics_are_point_in_time():
    rng = np.random.default_rng(17)
    dates = pd.date_range("2015-01-31", periods=60, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    returns = pd.DataFrame(
        rng.normal(scale=0.04, size=(60, 12)), index=dates, columns=assets
    )
    momentum = pd.DataFrame(
        rng.normal(size=(60, 12)), index=dates, columns=assets
    )
    options = {
        "window": 24,
        "n_neighbors": 3,
        "min_observations": 12,
        "min_correlation": 0.0,
    }
    baseline = build_network_characteristics(returns, momentum, **options)

    changed = returns.copy()
    changed.iloc[40:] = rng.normal(scale=0.2, size=changed.iloc[40:].shape)
    perturbed = build_network_characteristics(changed, momentum, **options)

    pd.testing.assert_series_equal(
        baseline["peer_momentum"].loc[dates[40]],
        perturbed["peer_momentum"].loc[dates[40]],
    )
    pd.testing.assert_series_equal(
        baseline["network_in_strength"].loc[dates[40]],
        perturbed["network_in_strength"].loc[dates[40]],
    )


def test_network_characteristics_have_expected_shape_and_lag():
    rng = np.random.default_rng(23)
    dates = pd.date_range("2018-01-31", periods=45, freq="ME")
    assets = [f"A{i}" for i in range(20)]
    returns = pd.DataFrame(rng.normal(size=(45, 20)), index=dates, columns=assets)
    returns.iloc[1:, 1] = (
        0.9 * returns.iloc[:-1, 0].to_numpy()
        + rng.normal(scale=0.15, size=44)
    )
    momentum = pd.DataFrame(rng.normal(size=(45, 20)), index=dates, columns=assets)

    result = build_network_characteristics(
        returns, momentum, window=18, n_neighbors=2, min_observations=12,
        min_correlation=0.0, fdr_q=0.10,
    )

    assert set(result) == {"peer_momentum", "network_in_strength"}
    for frame in result.values():
        assert frame.index.equals(dates)
        assert list(frame.columns) == assets
        assert frame.iloc[:13].isna().all().all()
    assert result["network_in_strength"].iloc[13:].notna().any().any()
    assert pd.notna(result["peer_momentum"].loc[dates[13], "A1"])


def test_network_characteristics_reject_misaligned_panels():
    dates = pd.date_range("2020-01-31", periods=30, freq="ME")
    returns = pd.DataFrame(np.ones((30, 8)), index=dates)
    momentum = returns.copy()
    momentum.columns = list("ABCDEFGH")

    with pytest.raises(ValueError, match="identical asset columns"):
        build_network_characteristics(returns, momentum)


def test_network_rejects_invalid_false_discovery_rate():
    dates = pd.date_range("2020-01-31", periods=30, freq="ME")
    frame = pd.DataFrame(np.random.default_rng(1).normal(size=(30, 8)), index=dates)

    with pytest.raises(ValueError, match="fdr_q"):
        estimate_lead_lag_network(frame, frame, fdr_q=0.0)
