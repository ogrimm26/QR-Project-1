# H04 — Value premium: point-in-time book-to-market study

## Primary question and timing

Does higher book equity relative to market equity predict higher subsequent returns after the accounting information is public?

At formation date t, use the latest fiscal-period book equity vintage published by t:

\[
BM_{i,t}=BE_{i,\tau(i,t)}/ME_{i,t},\quad
\tau(i,t)=\arg\max_{\tau}\{\text{period end}:\text{available date}\le t\}.
\]

The target is adjusted total return from t to t+1. Book equity must be positive; zero or negative equity is excluded rather than treated as extreme cheapness. The denominator should be unadjusted month-end price times point-in-time shares outstanding. If adjusted prices are used as a proxy, results are not production-grade.

The primary test is positive mean monthly cross-sectional Spearman rank IC of raw, unclipped B/M. HAC inference and a six-month circular moving-block bootstrap interval are reported. H04 remains part of the predeclared H01–H15 family; diagnostics are not extra confirmatory discoveries.

## Accounting availability and vintages

Fiscal period end is not publication date. A balance-sheet value cannot enter until its actual available date. A later revision affects only formation dates on or after publication; the original vintage remains in force before then. Fama and French's classic design used a conservative reporting gap rather than assuming fiscal-year-end data were immediately public. Modern research should use actual filing timestamps, permanent identifiers, restatement history, delisting returns and a survivorship-aware universe.

## Diagnostics

- Size-neutral: cross-sectional residualisation against log market capitalisation.
- Industry-neutral: point-in-time SIC groups. Financial SIC divisions 60–69 are excluded by default because book equity and leverage are not comparable with operating firms.
- Profitability-neutral: gross profits / assets.
- Investment-neutral: negative annual asset growth.
- Leverage-neutral: negative debt / assets.\n- Momentum-neutral and reversal-neutral: control for 12–1 momentum and latest-month reversal, since current market capitalisation can mechanically overlap with price-return signals.
- Quintiles: Q1 (lowest B/M, growth) through Q5 (highest B/M, value), plus Q5−Q1 forward returns. Inspect monotonicity.
- Portfolio: equal-weighted dollar-neutral long high B/M / short low B/M, with turnover and proportional costs. Borrow fees, short rebates, impact, financing, capacity and taxes are omitted.

Profitability is an important competing dimension. Novy-Marx (2013) finds gross profitability has substantial cross-sectional predictive power and materially affects value-strategy results. Fama–French five-factor research motivates treating profitability and investment as separate dimensions.

## Falsification

The value claim is weakened by non-positive raw rank IC, non-positive Q5−Q1 spread, non-monotonic quintiles, or disappearance after defensible point-in-time controls. If distressed, highly levered firms drive the result, describe it as distress exposure rather than clean value alpha. Neutralised rank IC is a diagnostic, not causal decomposition.

## Data contract

Adjusted monthly total-return prices for forward returns; separate unadjusted month-end prices for market capitalisation; point-in-time filings with asset, fiscal_period_end, available_date, revision, book_equity, total_assets, revenue, gross_profit, operating_income, total_debt, shares_outstanding and SIC. Preserve historical vintages and delisting returns.

## Literature

- Fama and French (1992), “The Cross-Section of Expected Stock Returns,” *Journal of Finance*. DOI: [10.1111/j.1540-6261.1992.tb04398.x](https://doi.org/10.1111/j.1540-6261.1992.tb04398.x).
- Fama and French (2015), “A Five-Factor Asset Pricing Model,” *Journal of Financial Economics*. DOI: [10.1016/j.jfineco.2014.10.010](https://doi.org/10.1016/j.jfineco.2014.10.010).
- Novy-Marx (2013), “The Other Side of Value: The Gross Profitability Premium,” *Journal of Financial Economics*. DOI: [10.1016/j.jfineco.2013.01.003](https://doi.org/10.1016/j.jfineco.2013.01.003).
- Fama and French (1996), “Multifactor Explanations of Asset Pricing Anomalies,” *Journal of Finance*. DOI: [10.1111/j.1540-6261.1996.tb05202.x](https://doi.org/10.1111/j.1540-6261.1996.tb05202.x).

## Evidence status

Synthetic tests verify publication lags, vintage handling, negative-equity exclusion, portfolio arithmetic and costs. They do not establish a live-market value premium.
