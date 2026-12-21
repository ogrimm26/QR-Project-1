# Temporal stability inference (H22–H24)

## Calendar-aware HAC

The temporal stability suite reports monthly cross-sectional rank ICs for the
predeclared momentum signal. Missing IC observations are retained at their
original calendar months; they are not compressed into adjacent observations.

- **H22:** OLS slope of monthly one-month rank IC on elapsed years, with a
  Newey–West covariance estimator whose lag pairs are matched by calendar
  month distance.
- **H23:** OLS coefficient on a predeclared post-midpoint indicator, using the
  same calendar-aware HAC regression.
- **H24:** Mean rank IC for 1-, 3-, and 6-month forward returns, tested with
  the shared calendar-aware mean-HAC routine. Overlapping horizons use
  predeclared lags 0, 2, and 5 respectively.

For regression HAC, the score is \(s_t=x_t\hat\epsilon_t\). At lag \(\ell\),
only observations whose month ordinals differ by exactly \(\ell\) enter the
cross-product. A missing month therefore contributes no artificial
lag-one covariance. The sandwich covariance uses the OLS bread, Newey–West
Bartlett weights, and a finite-sample correction.

## Axis and missing-data contract

The forward-return builder uses row shifts. Consequently, the temporal stability
evaluation requires a unique, increasing, contiguous monthly index. A missing
calendar month is rejected rather than silently interpreting the next
available row as a one-, three-, or six-month horizon. Asset-level missing
prices and insufficient cross-sectional IC observations remain missing; no
synthetic IC values are inserted.

## Interpretation

The HAC correction addresses serial dependence in the monthly test statistics;
it does not make the midpoint split causal or correct for every possible
structural break. H22–H24 remain predictive diagnostics. Their five predeclared
p-values are adjusted together using Benjamini–Hochberg correction.
