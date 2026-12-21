import numpy as np
import pandas as pd
import pytest

from qr_project.network import (
    build_network_characteristics,
    degree_matched_random_weights,
    neutralize_cross_sectional_signal,
    estimate_lead_lag_network,
    estimate_symmetric_correlation_network,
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


def test_symmetric_correlation_network_has_symmetric_support():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2010-01-31", periods=120, freq="ME")
    assets = [f"A{i}" for i in range(20)]
    returns = pd.DataFrame(
        rng.normal(size=(120, 20)), index=dates, columns=assets
    )
    returns["A1"] = 0.9 * returns["A0"] + rng.normal(scale=0.2, size=120)

    weights, strength = estimate_symmetric_correlation_network(
        returns, n_neighbors=3, min_observations=60,
        min_correlation=0.1,
    )

    support = weights.to_numpy() > 0.0
    assert support[0, 1] and support[1, 0]
    assert np.array_equal(support, support.T)
    assert np.allclose(np.diag(weights), 0.0)
    column_sums = weights.sum(axis=0)
    assert np.allclose(column_sums[column_sums > 0.0], 1.0)
    assert (strength >= 0.0).all()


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
    pd.testing.assert_series_equal(
        baseline["peer_momentum_symmetric"].loc[dates[40]],
        perturbed["peer_momentum_symmetric"].loc[dates[40]],
    )


def test_future_perturbation_control_detects_a_deliberately_leaky_feature():
    rng = np.random.default_rng(73)
    dates = pd.date_range("2018-01-31", periods=50, freq="ME")
    returns = pd.DataFrame(
        rng.normal(size=(50, 8)), index=dates,
        columns=[f"A{i}" for i in range(8)],
    )
    cutoff = dates[35]
    changed = returns.copy()
    changed.loc[cutoff:] = changed.loc[cutoff:] + 5.0

    def assert_future_invariant(builder):
        baseline_feature = builder(returns)
        perturbed_feature = builder(changed)
        pd.testing.assert_series_equal(
            baseline_feature.loc[cutoff],
            perturbed_feature.loc[cutoff],
        )

    # A deliberately bad one-period lead must be caught by the same
    # future-perturbation invariant used for the production graph features.
    with pytest.raises(AssertionError):
        assert_future_invariant(lambda panel: panel.shift(-1))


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

    assert set(result) == {
        "peer_momentum", "peer_momentum_symmetric", "network_in_strength",
        "peer_momentum_placebo", "peer_momentum_excess",
        "peer_momentum_neutralized",
    }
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


def test_network_structure_diagnostics_report_topology_and_edge_stability():
    rng = np.random.default_rng(61)
    dates = pd.date_range("2015-01-31", periods=60, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    returns = pd.DataFrame(
        rng.normal(scale=0.04, size=(60, 12)), index=dates, columns=assets
    )

    momentum = pd.DataFrame(
        rng.normal(size=(60, 12)), index=dates, columns=assets
    )
    _, summary, asset_panel = build_network_characteristics(
        returns, momentum, window=24, n_neighbors=3, min_observations=12,
        min_correlation=0.0, placebo_repeats=3, return_diagnostics=True,
    )

    assert summary.index.equals(dates[13:])
    assert asset_panel.index.names == ["date", "asset"]
    assert len(asset_panel) == len(summary) * len(assets)
    assert {
        "edge_count", "edge_density", "mean_in_degree", "mean_out_degree",
        "mean_in_strength", "mean_effective_neighbours", "edge_jaccard",
        "edge_turnover", "mean_placebo_dispersion",
    }.issubset(summary.columns)
    assert {
        "in_degree", "out_degree", "in_strength", "effective_neighbours",
        "incoming_edge_jaccard", "placebo_peer_momentum_sd",
    }.issubset(asset_panel.columns)
    assert summary["edge_density"].between(0.0, 1.0).all()
    finite_effective = asset_panel["effective_neighbours"].dropna()
    assert (finite_effective >= 1.0).all()
    finite_placebo_sd = asset_panel["placebo_peer_momentum_sd"].dropna()
    assert (finite_placebo_sd >= 0.0).all()
    assert summary["edge_jaccard"].dropna().between(0.0, 1.0).all()


def test_network_structure_diagnostics_are_point_in_time():
    rng = np.random.default_rng(67)
    dates = pd.date_range("2015-01-31", periods=60, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    returns = pd.DataFrame(
        rng.normal(size=(60, 12)), index=dates, columns=assets
    )
    options = {
        "window": 24, "n_neighbors": 3,
        "min_observations": 12, "min_correlation": 0.0,
    }
    momentum = pd.DataFrame(
        rng.normal(size=(60, 12)), index=dates, columns=assets
    )
    _, base_summary, base_assets = build_network_characteristics(
        returns, momentum, placebo_repeats=1,
        return_diagnostics=True, **options
    )
    changed = returns.copy()
    changed.loc[dates[40]:] = rng.normal(
        scale=0.2, size=changed.loc[dates[40]:].shape
    )
    _, new_summary, new_assets = build_network_characteristics(
        changed, momentum, placebo_repeats=1,
        return_diagnostics=True, **options
    )

    pd.testing.assert_series_equal(
        base_summary.loc[dates[40]], new_summary.loc[dates[40]]
    )
    pd.testing.assert_frame_equal(
        base_assets.loc[dates[40]], new_assets.loc[dates[40]]
    )


def test_network_builder_can_return_structure_diagnostics_in_same_pass():
    rng = np.random.default_rng(71)
    dates = pd.date_range("2015-01-31", periods=45, freq="ME")
    assets = [f"A{i}" for i in range(10)]
    returns = pd.DataFrame(
        rng.normal(size=(45, 10)), index=dates, columns=assets
    )
    momentum = pd.DataFrame(
        rng.normal(size=(45, 10)), index=dates, columns=assets
    )
    options = {
        "window": 18, "n_neighbors": 3, "min_observations": 12,
        "min_correlation": 0.0, "placebo_repeats": 2,
    }

    features = build_network_characteristics(returns, momentum, **options)
    with_diagnostics, summary, asset_panel = build_network_characteristics(
        returns, momentum, return_diagnostics=True, **options
    )
    assert set(with_diagnostics) == set(features)
    for name in features:
        pd.testing.assert_frame_equal(with_diagnostics[name], features[name])
    assert summary.index.equals(dates[13:])
    assert asset_panel.index.names == ["date", "asset"]
    assert len(asset_panel) == len(summary) * len(assets)


def test_network_rejects_invalid_false_discovery_rate():
    dates = pd.date_range("2020-01-31", periods=30, freq="ME")
    frame = pd.DataFrame(np.random.default_rng(1).normal(size=(30, 8)), index=dates)

    with pytest.raises(ValueError, match="fdr_q"):
        estimate_lead_lag_network(frame, frame, fdr_q=0.0)



def test_degree_matched_random_graph_preserves_directed_degree_sequence():
    assets = [f"A{i}" for i in range(12)]
    matrix = np.zeros((12, 12), dtype=float)
    for i in range(12):
        matrix[i, (i + 1) % 12] = 1.0
        matrix[i, (i + 2) % 12] = 0.5
    weights = pd.DataFrame(matrix, index=assets, columns=assets)
    weights = weights.div(weights.sum(axis=0).replace(0.0, np.nan), axis=1).fillna(0.0)

    placebo = degree_matched_random_weights(weights, random_state=19)

    assert np.array_equal((placebo.to_numpy() > 0).sum(axis=0), (weights.to_numpy() > 0).sum(axis=0))
    assert np.array_equal((placebo.to_numpy() > 0).sum(axis=1), (weights.to_numpy() > 0).sum(axis=1))
    assert np.allclose(np.diag(placebo), 0.0)
    assert np.allclose(placebo.sum(axis=0).to_numpy(), 1.0)


def test_degree_matched_random_graph_is_reproducible_and_validates_axes():
    assets = list("ABCDE")
    weights = pd.DataFrame(0.0, index=assets, columns=assets)
    for i in range(5):
        weights.iloc[i, (i + 1) % 5] = 1.0
        weights.iloc[i, (i + 2) % 5] = 1.0
    weights = weights.div(weights.sum(axis=0), axis=1)

    first = degree_matched_random_weights(weights, random_state=4)
    second = degree_matched_random_weights(weights, random_state=4)

    pd.testing.assert_frame_equal(first, second)
    with pytest.raises(ValueError, match="identical axes"):
        degree_matched_random_weights(weights.rename(columns=dict(zip(assets, reversed(assets)))))


def test_neutralized_peer_signal_is_orthogonal_to_controls():
    rng = np.random.default_rng(202)
    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    assets = [f"A{i}" for i in range(40)]
    own = pd.DataFrame(rng.normal(size=(1, 40)), index=dates, columns=assets)
    log_cap = rng.normal(10.0, 1.0, size=40)
    cap = pd.DataFrame(np.exp(log_cap)[None, :], index=dates, columns=assets)
    industry_codes = np.repeat(["10", "20", "30", "40"], 10)
    industry = pd.DataFrame([industry_codes], index=dates, columns=assets)
    industry_effect = pd.Series(industry_codes).map(
        {"10": 0.5, "20": -0.3, "30": 0.2, "40": -0.1}
    ).to_numpy()
    noise = rng.normal(scale=0.1, size=40)
    signal = pd.DataFrame(
        (1.7 * own.iloc[0].to_numpy() + 0.8 * log_cap + industry_effect + noise)[None, :],
        index=dates, columns=assets,
    )

    residual = neutralize_cross_sectional_signal(
        signal, own, cap, industry, min_observations=12
    ).iloc[0]

    assert residual.notna().all()
    design = pd.DataFrame({
        "intercept": 1.0,
        "own": own.iloc[0],
        "log_cap": np.log(cap.iloc[0]),
    })
    dummies = pd.get_dummies(industry.iloc[0], drop_first=True, dtype=float)
    design = pd.concat([design, dummies], axis=1).to_numpy()
    assert np.max(np.abs(design.T @ residual.to_numpy())) < 1e-8


def test_network_builder_emits_placebo_and_neutralized_panels():
    rng = np.random.default_rng(27)
    dates = pd.date_range("2016-01-31", periods=42, freq="ME")
    assets = [f"A{i}" for i in range(16)]
    returns = pd.DataFrame(rng.normal(size=(42, 16)), index=dates, columns=assets)
    momentum = pd.DataFrame(rng.normal(size=(42, 16)), index=dates, columns=assets)
    cap = pd.DataFrame(
        np.exp(rng.normal(10, 1, size=(42, 16))), index=dates, columns=assets
    )
    industry = pd.DataFrame(
        np.tile(np.repeat(["10", "20", "30", "40"], 4), (42, 1)),
        index=dates, columns=assets,
    )

    result = build_network_characteristics(
        returns, momentum, window=18, min_observations=12,
        min_correlation=0.0, placebo_repeats=2, market_cap=cap,
        industry_labels=industry,
    )

    assert result["peer_momentum_placebo"].shape == returns.shape
    assert result["peer_momentum_excess"].shape == returns.shape
    assert result["peer_momentum_neutralized"].shape == returns.shape
