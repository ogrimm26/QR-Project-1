import numpy as np
import pandas as pd

from qr_project.network_sensitivity import (
    NETWORK_SENSITIVITY_CONFIGS,
    _directed_peer_momentum,
    evaluate_network_parameter_sensitivity,
)


def _planted_network_panels():
    rng = np.random.default_rng(83)
    dates = pd.date_range("2010-01-31", periods=84, freq="ME")
    assets = [f"A{i}" for i in range(12)]
    returns = pd.DataFrame(
        rng.normal(size=(84, 12)), index=dates, columns=assets
    )
    returns["A1"] = 0.95 * returns["A0"] + rng.normal(scale=0.08, size=84)
    returns["A3"] = 0.90 * returns["A2"] + rng.normal(scale=0.10, size=84)
    returns["A5"] = 0.88 * returns["A4"] + rng.normal(scale=0.10, size=84)
    momentum = pd.DataFrame(
        rng.normal(size=(84, 12)), index=dates, columns=assets
    )
    forward = pd.DataFrame(
        rng.normal(scale=0.02, size=(84, 12)), index=dates, columns=assets
    )
    forward.iloc[-1] = np.nan
    return returns, momentum, forward


def test_network_sensitivity_uses_one_common_sample_for_every_configuration():
    returns, momentum, forward = _planted_network_panels()

    summary = evaluate_network_parameter_sensitivity(
        returns, momentum, forward, min_observations=12,
        quantile=0.25, cost_bps=10.0,
    )

    assert list(summary.index) == [
        config[0] for config in NETWORK_SENSITIVITY_CONFIGS
    ]
    assert summary["Common target observations"].nunique() == 1
    assert summary["Forecast months"].nunique() == 1
    assert (summary["Common target observations"] > 0).all()
    assert summary["Net Sharpe"].notna().all()
    assert {
        "Window", "Neighbours", "Correlation floor", "Mean rank IC",
        "Net CAGR", "Net Sharpe", "Max drawdown", "Mean one-way turnover",
        "Sample assets",
    }.issubset(summary.columns)


def test_directed_peer_sensitivity_feature_is_point_in_time():
    returns, momentum, _ = _planted_network_panels()
    options = {
        "window": 36, "n_neighbors": 5, "min_observations": 12,
        "min_correlation": 0.02, "fdr_q": 0.10,
    }
    baseline = _directed_peer_momentum(returns, momentum, **options)
    cutoff = returns.index[55]
    changed = returns.copy()
    changed.loc[cutoff:] = changed.loc[cutoff:] + 3.0
    perturbed = _directed_peer_momentum(changed, momentum, **options)

    pd.testing.assert_series_equal(
        baseline.loc[cutoff], perturbed.loc[cutoff]
    )


def test_network_sensitivity_rejects_misaligned_axes():
    returns, momentum, forward = _planted_network_panels()
    forward.columns = list(reversed(forward.columns))

    try:
        evaluate_network_parameter_sensitivity(returns, momentum, forward)
    except ValueError as exc:
        assert "share assets" in str(exc)
    else:
        raise AssertionError("misaligned asset columns should be rejected")
