# H06 — Conservative investment

## Research question

Do firms that expand their asset base more slowly earn higher subsequent returns? Is low investment an independent signal, or does it proxy for profitability, value, size, momentum, or industry composition?

## Primary signal and timing

At each month-end formation date t, select the latest reported vintage for each fiscal period with available_date no later than t. For each issuer, compare the latest known total assets with the latest known fiscal-period observation approximately one year earlier:

\[
AG_{i,t}=\frac{A_{i,\tau(i,t)}}{A_{i,\tau(i,t)-1y}}-1,
\qquad CI_{i,t}=-AG_{i,t}.
\]

The primary signal is negative asset growth, so larger values indicate more conservative investment. The dependent variable is the total return from t to t+1. Rank IC is computed cross-sectionally each month; the mean IC is assessed with HAC standard errors and a six-month circular block bootstrap.

The implementation uses a fiscal-period observation 330–400 days before the latest known period, rather than assuming every issuer has a complete, perfectly regular quarterly history. If no suitable prior-year observation exists, the signal is missing.

## Competing explanations and conditional tests

The raw signal is residualised against size, gross profitability, book-to-market, 12–1 momentum, profitability plus value jointly, and SIC-industry indicators. A separate interaction diagnostic compares conservative-minus-aggressive returns among high- and low-profitability firms. These are robustness diagnostics, not causal identification.

## Portfolio diagnostic

The engine forms an equal-weighted, dollar-neutral portfolio that buys the most conservative quintile and shorts the most aggressive quintile, with 50% gross exposure on each side. Net returns deduct proportional costs on one-way turnover. Borrow fees, financing, market impact, capacity, taxes and execution constraints are omitted.

## Synthetic data audit

The synthetic filing generator gives each firm a persistent growth-rate parameter, with quarter-specific noise. Those parameters are independent of simulated future returns; no investment premium is deliberately encoded. The resulting signals are useful for testing data timing and calculations, not for asserting an empirical anomaly. The generator also does not model acquisitions, divestitures, capitalisation policy, inflation, currency translation, or industry-specific accounting conventions.

## Interpretation and literature

The investment effect is motivated by the asset-growth anomaly and investment-based asset-pricing models. Cooper, Gulen and Schill (2008) study asset growth and the cross-section of stock returns. Fama and French (2015) include conservative-minus-aggressive investment (CMA) in their five-factor model. Hou, Xue and Zhang (2015) construct a q-factor investment factor and show that many apparent anomalies are not robust across broad tests; model choice and sample composition matter. Later work finds that the joint cross-sectional relation between investment and profitability can materially affect the strength of both premiums.

- Hou, Xue and Zhang (2015), “Digesting Anomalies: An Investment Approach,” *Review of Financial Studies*, 28(3), 650–705. DOI: [10.1093/rfs/hhu068](https://doi.org/10.1093/rfs/hhu068).
- Chue and Xu (2022), “Profitability, asset investment, and aggregate stock returns,” *Journal of Banking & Finance*, 143, 106597. DOI: [10.1016/j.jbankfin.2022.106597](https://doi.org/10.1016/j.jbankfin.2022.106597).
- “The cross-section of investment and profitability: Implications for asset pricing” (2022), *Journal of Financial Economics*, 145(3), 706–724. DOI: [10.1016/j.jfineco.2022.06.003](https://doi.org/10.1016/j.jfineco.2022.06.003).

These studies motivate a test; they do not establish that the effect persists in this universe or sample.
