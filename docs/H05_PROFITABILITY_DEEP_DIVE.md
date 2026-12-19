# H05 — Profitability and quality

## Research question

Does operating profitability predict subsequent returns, and does it add information beyond value, size and momentum? Is profitability an independent signal or a quality screen within cheap stocks?

## Predeclared primary test

At month-end formation date t, use the latest accounting vintage whose publication date is no later than t:

\[
GP/A_{i,t}=\frac{Gross\ Profit_{i,\tau(i,t)}}{Total\ Assets_{i,\tau(i,t)}}.
\]

The target is the adjusted total-return price change from t to t+1. The primary statistic is the monthly cross-sectional Spearman rank IC between raw, unclipped gross profitability and next-month returns. The time-series mean is tested with Newey-West/HAC standard errors; a six-month circular block bootstrap provides an uncertainty interval.

## Alternative definitions and competing explanations

The engine reports operating income/book equity, operating income/assets (ROA), and a four-fiscal-quarter change in gross profitability. These are separate accounting constructs, not interchangeable labels. ROE is deliberately not inferred: the input schema does not contain net income attributable to common shareholders, and operating income/book equity is not conventional ROE.

The raw signal is also residualised cross-sectionally against log market capitalisation, book-to-market, 12–1 momentum, value and momentum jointly, and SIC-industry indicators. These are diagnostics; they do not establish causal independence.

## Value–profitability interaction

Within each formation date, firms are split into cheap and expensive groups at the median point-in-time book-to-market rank. Within each valuation group, the engine compares the mean forward return of the higher- versus lower-profitability half. This asks whether profitability differentiates returns among cheap firms as well as expensive firms. The split is descriptive and should be treated cautiously when the cross-section is small.

## Portfolio diagnostic

A dollar-neutral sleeve buys the top profitability quintile and shorts the bottom quintile, equal-weighting each side to 50% gross exposure. Reported costs are proportional to one-way turnover. Borrow fees, financing, market impact, taxes, capacity and execution delays are not modelled. The resulting series is not factor-model alpha.

## Synthetic data audit

The synthetic filing generator assigns persistent firm-level gross and operating margins. This creates cross-sectional dispersion and persistence for software calibration, but it also makes profitability highly persistent by construction. It does **not** link those margin draws to future stock returns, so synthetic data cannot validate a profitability premium. Synthetic results must never be described as empirical evidence.

## Data requirements and limitations

Required fields are asset, fiscal period end, available date, revision, gross profit, operating income, total assets, book equity, total debt, and shares outstanding. Filing vintages are selected point-in-time. Accounting comparability across sectors, one-off items, restatements, survivorship, delistings, stale prices, and corporate-action treatment remain important data-quality risks.

## Literature

- Novy-Marx (2013), “The Other Side of Value: The Gross Profitability Premium,” *Journal of Financial Economics*, 108(1), 1–28. DOI: [10.1016/j.jfineco.2013.01.003](https://doi.org/10.1016/j.jfineco.2013.01.003).
- Fama and French (2015), “A Five-Factor Asset Pricing Model,” *Journal of Financial Economics*, 116(1), 1–22. DOI: [10.1016/j.jfineco.2014.10.010](https://doi.org/10.1016/j.jfineco.2014.10.010).

The literature motivates the test; it does not guarantee the effect in this universe, sample, or implementation.
