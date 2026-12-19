# Factor breadth and redundancy hypotheses H25-H27

## Motivation

A portfolio can hold many securities and still contain few independent sources of risk. Correlated characteristics create a similar problem at the signal layer: the nominal number of factors can overstate the dimensionality of the information set. This extension measures the spectrum of the cross-sectional factor-correlation matrix rather than relying only on average pairwise correlation.

## Predeclared tests

- **H25 — Effective breadth under stress:** spectral effective rank is lower when lagged market volatility is higher. Effective rank is the entropy-based quantity \(\exp(-\sum_i p_i\log p_i)\), where \(p_i\) are non-negative correlation-matrix eigenvalues normalised to sum to one.
- **H26 — Dominant-factor concentration under stress:** the largest normalised eigenvalue share increases with lagged market volatility.
- **H27 — Predictive breadth:** current effective rank predicts next-month cross-sectional return dispersion. This is two-sided and is interpreted as a diversification-state diagnostic, not a causal claim.

At each formation date, factor correlations are computed across the securities with complete observations for all included factors. At least eight securities are required by default. The market-volatility state is the rolling standard deviation of the equal-weighted universe return, shifted by one month so that it is known at formation. H27's dependent variable is the cross-sectional standard deviation of the following month's security returns.

The three HAC slope tests use Newey-West errors with six lags and one shared Benjamini-Hochberg correction at q=10%. A minimum of 24 usable monthly observations is required for a supported/not-supported label. Missing factor values are not imputed. Effective rank, top eigenvalue share, and mean absolute pairwise correlation are descriptive diagnostics.

## Interpretation limits

These are factor-set diagnostics, not estimates of the number of independent tradable bets. The factor set and transformations are fixed by the caller; common-sample requirements can reduce coverage. The equal-weight universe return is not a market benchmark. The tests do not establish that volatility causes factor crowding, nor that effective rank can time portfolio risk. Synthetic data checks implementation only. Real-data inference depends on point-in-time universe, factor availability, and price-quality assumptions.

## Reproducibility

The evaluator accepts a dictionary of factor panels and a monthly-return panel with identical date and security axes. The caller must construct each factor using information available at the formation date. The function returns a three-row hypothesis table and a monthly diagnostics panel.
