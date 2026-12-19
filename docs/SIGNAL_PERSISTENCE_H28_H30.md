# Out-of-sample signal persistence: H28-H30

## Research question

Do historical momentum information coefficients contain usable information about future momentum efficacy? H22-H24 describe historical time trends, a predeclared level shift, and horizon sensitivity. H28-H30 instead evaluate persistence and forecastability using only information available before each forecast target.

## Predeclared hypotheses

- **H28 — First-order persistence:** monthly 12-1 momentum rank IC is positively associated with the prior month's realised rank IC. Estimate an OLS slope with Newey-West HAC errors (six lags).
- **H29 — Trailing-state persistence:** the trailing 12-month mean rank IC, calculated through t-1, positively predicts current month's rank IC. Estimate a HAC slope with six lags.
- **H30 — Walk-forward forecast value:** an expanding-window AR(1) model forecasts next month's rank IC better than the expanding historical-mean benchmark. The primary loss differential is benchmark squared forecast error minus AR(1) squared forecast error. A positive mean favours AR(1); HAC inference uses six lags. Also report OOS R-squared relative to the historical-mean benchmark.

The signal at each formation date must be point-in-time. A forecast for month t is formed using only realised IC observations through t-1. Its target IC is observed only after the following month's asset returns have occurred. The AR(1) and benchmark are refit at every forecast origin; no random train/test split is used.

## Statistical protocol

H28-H30 form one predeclared family and share Benjamini-Hochberg correction at q=10%. H28 and H29 require at least 36 usable monthly observations. H30 requires at least 12 out-of-sample forecast errors after the initial 36-month training period. Missing cross-sections remain missing. A supported label requires a positive effect and adjusted q-value below the threshold.

## Interpretation limits

IC persistence is not itself a tradable strategy. A forecast of cross-sectional rank IC does not identify which securities will outperform, and a positive OOS R-squared does not imply profitable timing after costs. The historical-mean benchmark is deliberately simple; a future extension should compare against shrinkage, regime-conditioned, and factor-specific alternatives. HAC inference does not eliminate all model-selection or nonstationarity concerns. Synthetic data validates implementation only.

## Reproducibility

The evaluator returns a three-row hypothesis summary and monthly diagnostics containing realised IC, lagged IC, trailing IC, AR(1) forecasts, expanding-mean forecasts, and the squared-error differential. It requires a consecutive monthly DatetimeIndex and identically aligned signal and price panels.
