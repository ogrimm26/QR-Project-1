"""Run the complete synthetic momentum research experiment."""

from pathlib import Path

import pandas as pd

from qr_project.backtest import backtest, equal_weight_benchmark, top_quantile_weights
from qr_project.data import generate_daily_returns, to_monthly_prices
from qr_project.factors import momentum_signal
from qr_project.metrics import performance_summary


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = generate_daily_returns()
    prices = to_monthly_prices(daily)
    monthly_returns = prices.pct_change()

    signal = momentum_signal(prices, lookback=12, skip=1)
    momentum_weights = top_quantile_weights(signal, quantile=0.20)
    benchmark_weights = equal_weight_benchmark(monthly_returns)

    momentum = backtest(monthly_returns, momentum_weights, cost_bps=10.0)
    benchmark = backtest(monthly_returns, benchmark_weights, cost_bps=10.0)
    strategy_active = (
        (momentum_weights.shift(1).fillna(0.0).sum(axis=1) > 0)
        | (momentum_weights.sum(axis=1) > 0)
    )
    benchmark_active = (
        (benchmark_weights.shift(1).fillna(0.0).sum(axis=1) > 0)
        | (benchmark_weights.sum(axis=1) > 0)
    )
    momentum["net_return"] = momentum["net_return"].where(strategy_active)
    benchmark["net_return"] = benchmark["net_return"].where(benchmark_active)
    results = pd.DataFrame({
        "Momentum (net)": momentum["net_return"],
        "Equal Weight": benchmark["net_return"],
    }).dropna()

    split = int(len(results) * 0.70)
    rows = []
    for name, series in results.items():
        samples = {
            "Full": series,
            "In-sample": series.iloc[:split],
            "Out-of-sample": series.iloc[split:],
        }
        for sample_name, sample in samples.items():
            stats = performance_summary(sample).to_dict()
            rows.append({
                **stats,
                "Strategy": name,
                "Sample": sample_name,
            })

    summary = pd.DataFrame(rows).set_index(["Strategy", "Sample"])
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    results.to_csv(output / "monthly_returns.csv", index_label="date")
    summary.to_csv(output / "performance_summary.csv")
    print(summary.to_string(float_format=lambda value: f"{value: .3f}"))
    print(f"\nOutputs saved to {output.resolve()}")
    return results, summary


if __name__ == "__main__":
    run()
