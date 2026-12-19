# H01 Deep Dive — 12–1 Momentum

## Research question

Does medium-term stock-return continuation predict the next month's cross-sectional returns after excluding the most recently completed month, and does the result survive neutralisation, alternative portfolio views, and trading costs?

## Signal and timing contract

At formation month t:

\[
MOM_{i,t}^{12-1}=\frac{P_{i,t-1}}{P_{i,t-13}}-1.
\]

The numerator ends at t−1, so the latest completed month t is excluded. The target is:

\[
R_{i,t\rightarrow t+1}=\frac{P_{i,t+1}}{P_{i,t}}-1.
\]

This project uses month-end observations. The formation signal is known at t and is evaluated against the subsequent holding-period return. A prior revision incorrectly moved the numerator back to t−2. Under this repository's convention, row t is the month-end formation date and the target is P[t+1]/P[t]. Therefore P[t−1]/P[t−13] is the correct 12-month signal that skips the latest completed month t. The factor constructor, multifactor features, main hypothesis suite, tests, and public definitions have been aligned to this timing. H01's main-suite rank IC now uses the raw momentum return rather than the clipped cross-sectional z-score; clipping can create tied ranks at the tails. The standardised panel remains available to multivariate prediction models.

## Economic mechanism

A momentum premium is commonly interpreted through gradual information diffusion and investor underreaction: information is incorporated into prices over time, so relative winners may continue to outperform. Other mechanisms can generate similar patterns:

- time-varying risk exposure and compensation for bearing crash risk;
- industry or sector trends shared by related firms;
- short-term reversal or liquidity effects contaminating the recent-return window;
- microstructure effects, stale prices, and asynchronous trading;
- survivorship, delisting, and universe-construction choices.

A positive rank IC alone cannot distinguish these mechanisms.

## Predeclared hypothesis

- **Alternative:** the mean monthly cross-sectional Spearman rank IC of 12–1 momentum for next-month returns is positive.
- **Null:** the mean rank IC is non-positive.
- **Primary statistic:** monthly cross-sectional Spearman rank IC, averaged through time.
- **Inference:** Newey–West HAC mean test with calendar gaps preserved; six-month circular moving-block bootstrap interval as a complementary uncertainty diagnostic.
- **Minimum cross-section:** configurable, default 10 securities for the dedicated module.
- **No causal claim:** evidence is predictive association, not proof of underreaction.

## Required robustness layers

1. **Signal timing:** perturb future prices and verify earlier signals and outcomes do not change.
2. **Size neutralisation:** residualise both the signal and realised return against log point-in-time market capitalisation within each formation month.
3. **Industry neutralisation:** residualise both against point-in-time industry fixed effects.
4. **Two-way neutralisation:** jointly control for log market capitalisation and industry fixed effects.
5. **Portfolio monotonicity:** inspect equal-weighted Q1–Q5 forward returns and the Q5−Q1 spread.
6. **Net implementation:** form a dollar-neutral 100% long / 100% short portfolio at each formation date; charge one-way turnover costs at the same formation date because the input is already the forward holding-period return.
7. **Temporal stability:** inspect rolling IC and pre/post midpoint summaries; do not select the split after seeing the result.
8. **Uncertainty:** report HAC inference and block-bootstrap confidence intervals rather than relying on a naive IID t-test.

Neutralisation requires correctly aligned, point-in-time size and industry panels. The engine deliberately does not manufacture those controls when they are unavailable.

## Dashboard data contract

The H01 page accepts CSV panels in wide format: first column is the monthly date, every remaining column is a stable security identifier, and each row is one consecutive month. The adjusted-price panel is required. Optional market-cap and industry panels must have exactly the same dates and columns. Market capitalisation and industry classifications must reflect what was knowable at each formation date. Do not forward-fill missing prices, use current constituents for historical periods, or replace unresolved terminal returns with zero. The engine rejects non-consecutive monthly histories because row shifts would otherwise cease to represent calendar months.

## Interpretation discipline

- Rank IC is not a return, Sharpe ratio, or expected portfolio P&L.
- Q5−Q1 monotonicity is not proof that the relationship is linear or stable.
- A positive gross spread can be erased by turnover and costs.
- A statistically significant result can still be economically small.
- The isolated H01 p-values and subperiod p-values are nominal diagnostics. The main H01–H15 suite's BH-adjusted q-value remains the family-level decision statistic; robustness variants must not be mined for whichever one happens to be significant.
- Results should be replicated across survivorship-aware universes and data vendors before being treated as robust.
- The synthetic dashboard is software calibration only. Its generated data are not designed to contain a momentum premium.

## Remaining work before an empirical conclusion

- Run on a broad, survivorship-aware US equity universe with point-in-time membership.
- Use historical market capitalisation and industry classifications at each formation date.
- Add explicit delisting return and corporate-action sensitivity analysis.
- Compare value-weighted and equal-weighted portfolios, liquidity screens, and alternative breakpoints.
- Add borrow fees, financing, spread/impact, capacity, and participation constraints.
- Record data snapshot, universe, parameter configuration, and output hashes in an experiment manifest.
