# H03 — Low-volatility premium: deep-dive protocol

## Primary question and timing

Does lower trailing total return volatility predict higher next-month cross-sectional returns? At month-end formation date t:

\[
LOWVOL_{i,t}=-\operatorname{SD}_{ddof=1}(r_{i,t-12},\ldots,r_{i,t-1}).
\]

The target is \(r_{i,t+1}=P_{i,t+1}/P_{i,t}-1\). The return ending at t is deliberately excluded from the risk estimate. The primary statistic is monthly cross-sectional Spearman rank IC; the directional alternative is a positive mean IC. HAC inference and a six-month circular moving-block bootstrap interval are reported. H03 remains one member of the predeclared H01–H15 family; deep-dive diagnostics are not extra confirmatory discoveries.

## Distinguish three risk concepts

1. **Total volatility (primary):** standard deviation of trailing 12 monthly returns through t−1.
2. **Market beta (diagnostic):** rolling covariance with / variance of the equal-weighted leave-one-out universe return proxy, using prior monthly returns.
3. **Idiosyncratic volatility (diagnostic):** rolling standard deviation of residuals from a one-factor regression against that market proxy. This is not a Fama–French residual-risk estimate.

These are not interchangeable. Ang et al. (2006) study idiosyncratic volatility relative to a factor model; Frazzini and Pedersen (2014) study low-beta investing under leverage and margin constraints. Neither establishes that a simple total-volatility sort earns an investable premium.

## Diagnostics and interpretation

- Beta, size, profitability, leverage and industry score-neutralisation are diagnostics. Optional controls must be point-in-time.
- Compare Q1 (lowest risk) through Q5 (highest risk), and Q1−Q5 returns. A monotonic pattern is more persuasive than a spread driven only by Q5.
- Compare the total-volatility spread with a separate low-beta quintile spread. Similar results suggest beta may be the dominant component.
- The dashboard reports a long-only low-volatility sleeve with turnover and proportional costs. It omits borrow fees, financing, market impact, capacity, taxes and benchmark constraints.
- Inspect rolling IC and risk decomposition across subperiods and regimes before interpreting full-sample averages.

## Falsification and data quality

The claim is weakened by a non-positive raw rank IC, non-positive Q1−Q5 spread, concentration in illiquid securities, or disappearance under defensible point-in-time controls. A significant raw signal is not automatically risk-adjusted alpha. Serious attribution requires traded factor returns and time-series portfolio regressions.

Required data: positive adjusted monthly prices, permanent security identifiers, survivorship-aware membership and delisting returns. Optional controls require exactly matching axes and point-in-time values. Do not backfill modern classifications or restated accounting values.

## Literature

- Ang, A., Hodrick, R. J., Xing, Y. and Zhang, X. (2006), “The Cross-Section of Volatility and Expected Returns,” *Journal of Finance*, 61(1), 259–299. DOI: [10.1111/j.1540-6261.2006.00836.x](https://doi.org/10.1111/j.1540-6261.2006.00836.x). Distinguishes total and factor-model idiosyncratic volatility.
- Baker, M., Bradley, B. and Wurgler, J. (2011), “Benchmarks as Limits to Arbitrage: Understanding the Low-Volatility Anomaly,” *Financial Analysts Journal*, 67(1), 40–54. Discusses benchmark constraints and institutional incentives.
- Frazzini, A. and Pedersen, L. H. (2014), “Betting Against Beta,” *Journal of Financial Economics*, 111(1), 1–25. DOI: [10.1016/j.jfineco.2013.10.005](https://doi.org/10.1016/j.jfineco.2013.10.005). Develops the low-beta / leverage-constraint mechanism.

## Evidence status

Synthetic calibration tests validate timing, data handling and software behaviour only. They do not encode a low-volatility premium and are not empirical support.
