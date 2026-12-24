# Research Program: Information Diffusion, Networks, and Conditional Equity Premia

## Purpose

The Multi-factor Research Lab should evolve from a dashboard that compares familiar signals into a reproducible empirical asset-pricing laboratory. The central question is not simply whether a predictor has a positive information coefficient. It is:

> What economic mechanism could generate the predictability, what competing explanation could produce the same pattern, and what test would distinguish them?

Every research module should have a point-in-time data contract, a predeclared baseline, a strictly walk-forward evaluation, and explicit falsification tests. A result that disappears after costs, universe controls, or a reasonable benchmark is still a useful research result.

## Research track 1 — Information diffusion through directed stock networks

### Motivation

Firms are linked through production, trade, financing, common investors, and shared information. Their equity returns may therefore contain information about one another. A directed network is useful because the relationship from A's past return to B's future return need not be symmetric.

Relevant work includes:

- Yu, Hu and Zhong (2023), *Trade links and return predictability: The Australian evidence*, which studies customer–supplier information diffusion. [DOI: 10.1016/j.pacfin.2023.101975](https://doi.org/10.1016/j.pacfin.2023.101975)
- Lee, Shi, Sun and Zhang (2024), *Production complementarity and information transmission across industries*, which studies return and operating-activity spillovers through production-complementarity links. [DOI: 10.1016/j.jfineco.2024.103812](https://doi.org/10.1016/j.jfineco.2024.103812)
- Ahn, Gorduză and Park (2024), *Hidden neighbours: extracting industry momentum from stock networks*, which combines return-correlation and corporate-text networks. [DOI: 10.1007/s11408-024-00455-4](https://doi.org/10.1007/s11408-024-00455-4)
- Howard (2025), *Causal Network Representations in Factor Investing*, which explores causal-discovery graphs for peer identification, factor construction, and timing. [DOI: 10.1002/isaf.70001](https://doi.org/10.1002/isaf.70001)
- Billio, Caporin, Panzica and Pelizzon (2023), *The impact of network connectivity on factor exposures, asset pricing, and portfolio diversification*. [DOI: 10.1016/j.iref.2022.11.002](https://doi.org/10.1016/j.iref.2022.11.002)

The current implementation deliberately starts with a return-derived **predictive lead–lag network**. It is not a supply-chain graph and it does not establish causality. This makes it possible to test the idea using the existing monthly panel before adding external relationship data.

### Hypotheses

**H1 — Peer information adds incremental signal.** A stock's neighbours' lagged momentum predicts its next-month return after controlling for its own momentum, reversal, volatility, and point-in-time accounting characteristics.

- Null: the peer-momentum coefficient and incremental out-of-sample rank IC are zero after own-stock characteristics.
- Main outcome: change in walk-forward rank IC, cross-sectional OOS R², and net portfolio performance.
- Falsification: the signal should not survive if neighbour identities are randomly permuted or if the graph is estimated using future returns (the latter is a leakage test, not a valid strategy).

**H2 — Predictability is stronger when information is harder to process.** Peer-momentum effects should be larger among smaller or less liquid securities and when investor attention is plausibly constrained.

- Null: the peer-momentum effect is invariant across information-friction buckets.
- Needed data: point-in-time market capitalisation and, ideally, dollar volume, analyst coverage, or attention measures.
- Caution: size is only a rough proxy for attention and must not be described as a direct attention measure.

**H3 — Directed links contain information beyond symmetric similarity.** A directed lead–lag network should add value beyond a symmetric correlation network and simple sector/industry momentum.

- Null: directionality does not improve predictions or risk forecasts.
- Falsification: compare directed edges with symmetric correlation edges, random graphs preserving degree, and industry peers when point-in-time classifications become available.

**H4 — Network centrality is more useful for risk than for raw return ranking.** Highly connected firms may have less independent return variation and may reduce the diversification benefit of holding many nominally different names.

- Null: centrality does not explain residual covariance, portfolio concentration, or marginal contribution to risk.
- Outcomes: realised residual correlation, effective number of bets, concentration, drawdown, and risk-model residuals.

**H5 — Network effects are state-dependent.** Spillovers may strengthen after market drawdowns, during high volatility, or when cross-sectional dispersion is high.

- Null: network-signal efficacy is stable across market states.
- Method: define regimes using information available at formation; compare conditional IC and portfolio returns with interaction terms and block-bootstrap confidence intervals.

### Current implementation

The new module src/qr_project/network.py provides:

- estimate_lead_lag_network: estimates a sparse, directed source-to-target graph from lagged return pairs, using pairwise-complete correlations after cross-sectional demeaning.
- build_network_characteristics: builds peer momentum and network in-strength at each formation date.
- Strict historical cutoffs: at formation row t, source returns end at t−2 and target returns end at t−1. This matches the existing one-month skip convention used by own-stock momentum.
- No self-edges; positive incoming edges are thresholded, screened with a per-target Benjamini–Hochberg false-discovery-rate procedure, limited to the strongest neighbours, and normalised.
- Pairwise correlation tests account for missing observations without forward-filling.
- Candidate edges are associations selected from many pairwise tests; FDR control reduces, but does not eliminate, selection bias. Degree-matched random-graph and out-of-sample ablations remain mandatory.

The dashboard includes these features in the walk-forward model and displays their monthly rank IC. The graph is re-estimated through time rather than fit once on the full sample.

### Required baselines and robustness checks

1. Own-stock momentum only.
2. Own-stock momentum plus peer momentum.
3. Own-stock momentum plus network in-strength.
4. Full existing characteristic model without network features.
5. Full model with network features.
6. Symmetric correlation-neighbour momentum.
7. Randomised graph with matched in-degree.
8. Industry-peer momentum once point-in-time industry labels are available.

Report gross and net results, turnover, exposure concentration, long–short spread, rank IC, HAC inference, OOS R², and stability of edge membership. A higher Sharpe ratio alone is not sufficient evidence.

## Research track 2 — Accounting information as a sequence, not a snapshot

Accounting characteristics are often treated as levels: profitability, leverage, investment, and valuation. But markets react to information arriving over time. A revision, a surprise, or a persistent sequence of improving disclosures may be more informative than the latest level.

### Hypotheses

**H6 — Revision momentum predicts returns.** Repeated upward revisions to profitability or book equity predict future returns beyond the current accounting level.

**H7 — Freshness matters.** The predictive content of a fundamental signal decays with time since publication, and the decay rate differs across accounting concepts.

**H8 — Disagreement is informative.** Large differences between successive filing vintages may predict uncertainty, future volatility, or a higher required return.

**H9 — Price and accounting information interact.** Fundamental improvement combined with positive price momentum predicts differently from either signal in isolation.

### Experiments

- Build changes and acceleration measures from successive point-in-time filing vintages.
- Measure time since last filing and time since last material revision.
- Separate first public releases from later amendments/restatements.
- Test whether revision signals survive controls for the latest level, momentum, size, and industry.
- Compare signals using accounting-period time versus actual publication-availability time.

The filing-vintage engine now feeds `src/qr_project/fundamental_revisions.py`. It constructs event-time features from successive vintages of the same asset/fiscal period:

- **ROA revision:** change in operating income / total assets between adjacent vintages of one fiscal period.
- **ROA revision momentum:** sum of the latest four non-missing vintage-to-vintage ROA changes.
- **ROA revision acceleration:** latest ROA change minus the preceding ROA change.
- **Book-equity revision momentum:** sum of log percentage changes across the latest four eligible revisions; this compounds sequential percentage changes.
- **Revision count:** number of subsequent-vintage events with a non-zero change in at least one tracked measure (ROA or positive book equity) in the configured availability lookback. Identical comparative re-publications refresh filing age but are not revisions.
- **Freshness:** calendar days since the latest known filing and since the latest known revision are kept separate. An ordinary first publication resets filing age but is not a revision.

Every feature is evaluated using only events whose conservative public-availability date is no later than the formation date. A later amendment can change future feature values, never historical ones. Missing accounting concepts remain missing rather than being interpreted as zero. The features are deliberately separate from the current accounting-level characteristics so incremental value can be tested by nested ablations.

### Empirical design and literature

The motivating literature supports testing information arrival and fundamental change, but it does not establish that the particular vintage-difference features above earn alpha:

- Chan, Jegadeesh and Lakonishok (1996), [Momentum Strategies](https://doi.org/10.1111/j.1540-6261.1996.tb05222.x), find that past earnings surprises and past returns each predict subsequent drift after controlling for the other. This motivates a nested test against price momentum rather than a univariate revision IC.
- Palmrose, Richardson and Scholz (2004), [Determinants of market reactions to restatement announcements](https://doi.org/10.1016/j.jacceco.2003.06.003), document heterogeneous market reactions to restatements, with severity and direction relevant to the response. This motivates preserving revision sign and magnitude rather than using only an event count.
- Hollie, Livnat and Segal (2011), [Earnings Revisions in SEC Filings From Prior Preliminary Announcements](https://doi.org/10.1177/0148558X11409006), study differences between preliminary earnings announcements and subsequent SEC filings. Their setting is narrower than general quarterly vintage changes; a filing-vintage change should not automatically be labelled an earnings surprise.
- Tan et al. (2022), [Fundamental momentum and enhanced fundamental momentum](https://doi.org/10.1016/j.iref.2022.02.012), construct a multi-characteristic fundamental momentum signal. Their China-market evidence is a motivation for testing the mechanism, not an expected result for this US equity sample.
- Lyle, Siano and Yohn (2024), [Re-Standardized Financial Statement Data](https://business.columbia.edu/sites/default/files-efs/imce-uploads/ADP/Fall%202024/Lyle%20Siano%20Yohn%202024.pdf), show why historical standardisation changes can affect accounting research and why snapshot data matter. S&P's [Point-In-Time vs. Lagged Fundamentals](https://www.spglobal.com/content/dam/spglobal/mi/en/documents/general/sp-capitaliq-quantamental-point-in-time-vs-lagged-fundamentals.pdf) is useful provider methodology background, but is vendor research rather than independent peer-reviewed evidence.

The confirmatory test should compare a baseline containing the existing accounting levels, 12–1 momentum, reversal, low volatility, and point-in-time size/industry controls against the same model plus revision features. Both models must use identical asset-date observations, training windows, and target returns. Report incremental out-of-sample rank IC and cross-sectional OOS R-squared, not just the revision signal's standalone IC. Use a predeclared feature family and one multiplicity correction; treat freshness and revision counts as diagnostics unless a directional alternative is registered in advance.

A further data milestone is to distinguish amended forms (for example, 10-Q/A and 10-K/A) from ordinary later filings that re-present comparative figures. The current event engine counts only changed tracked values, but does not yet classify why the value changed. Do not infer fraud, error correction, or material restatement from a numeric change alone.

**Provider boundary:** these are filing-vintage changes, not analyst-consensus earnings surprises. SEC Company Facts exposes accession-linked reported facts but is not a complete restatement archive; the Sharadar as-reported dimensions also have provider-specific coverage and vintage semantics. A lack of observed revisions is therefore not evidence that a company had no economic restatements. Before empirical interpretation, record provider, dimension, filing forms, date coverage, and the share of issuer-periods with multiple usable vintages. Do not use fiscal-period end dates as publication dates, and do not overwrite old vintages with restated values.

## Research track 3 — Regime-conditioned factor premia

Factor strategies can have long periods of weak performance and episodic crashes. A conditional strategy may be useful, but apparent timing gains can be data-mined or regime-specific.

Relevant work:

- Daniel and Moskowitz (2016), *Momentum Crashes*, documents momentum crashes associated with panic states and sharp market rebounds. [NBER Working Paper 20439](https://www.nber.org/papers/w20439)
- Angelidis and Tessaromatis (2023), *The disappearing profitability of volatility-managed equity factors*, reports that historical volatility-timing profits weakened after changes in the trading and information environment. [DOI: 10.1016/j.finmar.2023.100857](https://doi.org/10.1016/j.finmar.2023.100857)

### Hypotheses

**H10 — Momentum crash risk is predictable from state variables.** Market drawdown, realised volatility, and cross-sectional dispersion jointly identify periods when momentum's downside risk is elevated.

**H11 — Factor timing is not free.** Any improvement from volatility scaling should survive realistic turnover, costs, and a strictly lagged state estimate.

**H12 — Regime interactions are more stable than hard switches.** Smooth exposure scaling may outperform binary on/off rules out of sample.

### Experiments — first implementation

- [x] Estimate lagged market drawdown, annualised realised volatility, cross-sectional return dispersion, and market-return skewness.
- [x] Compare static momentum, inverse-volatility scaling, smooth drawdown/volatility scaling, negative-skew/volatility scaling, and a predeclared binary drawdown/volatility rule.
- [x] Report net CAGR, Sharpe, maximum drawdown, worst month, 5% CVaR, turnover, gross exposure, and paired HAC inference with BH q-values across overlays.
- [x] Split static momentum outcomes into high/low cross-sectional-dispersion regimes using a threshold estimated only from prior dispersion observations.
- [x] Test future-perturbation invariance and reject non-contiguous monthly calendars before row-shift horizon construction.
- [ ] Extend the regime comparison across subperiods and point-in-time universes; current results are a first diagnostic, not a selected trading rule.

The overlays are applied to QR1's existing long-only top-quantile momentum sleeve, not a classic long-short winner-minus-loser factor; momentum-crash results in the literature therefore do not transfer directly. The high/low dispersion table reports conditional monthly mean, monthly volatility, worst month, and 5% CVaR; it does not annualise intermittent regime observations. The risk states are estimated from an equal-weighted return proxy for the point-in-time eligible universe. The inverse-volatility overlay targets this market proxy, not the realised volatility of the strategy portfolio. The long-only backtest applies exposure multipliers to normalized weights and holds residual capital as cash, including the cash leg in turnover. Smooth scalers are clipped to [0.25, 1.0] and never increase leverage. The binary comparator halves exposure when trailing annualised volatility exceeds 10% or trailing drawdown is below -10%; thresholds are predeclared and not tuned on the sample.

**Recent motivation:** Bianchi, De Polis, and Petrella (2026), [“Time-Varying Skewness and Momentum Crashes”](https://doi.org/10.1093/rapstu/raag010), *The Review of Asset Pricing Studies*, studies conditional volatility and skewness as predictors of momentum crashes. QR1 uses this as motivation for a lagged market-skewness state, not as a direct replication or performance benchmark.

## Research track 4 — Factor redundancy, crowding, and effective breadth

### Hypotheses

**H13 — The apparent factor zoo is lower-dimensional.** Many named factors are redundant combinations of a smaller number of economic themes.

**H14 — Redundancy changes through time.** Correlation and common exposure among factors rise in stressed markets, reducing diversification precisely when it is most needed.

**H15 — Portfolio breadth is not the number of holdings.** A portfolio of many highly connected stocks may contain fewer independent bets than a smaller portfolio with lower network concentration.

### Experiments

- Compare raw characteristics with economically grouped composites.
- Track rolling factor correlation, eigenvalue concentration, and effective rank.
- Measure portfolio effective number of bets and network concentration.
- Compare equal-weight, risk-scaled, and correlation-aware allocations.
- Test whether network-aware constraints improve drawdown and diversification without destroying expected return.

## Research track 5 — Market frictions and implementability

A statistical anomaly is not yet a strategy. The project should gradually move from a frictionless monthly backtest to a portfolio implementation model.

### Hypotheses

**H16 — Signal strength and implementability are negatively related.** The strongest apparent signals may occur among securities with the highest turnover, widest spreads, or weakest price coverage.

**H17 — Capacity changes factor rankings.** The best gross strategy may not be the best net strategy once market capitalisation, turnover, and participation constraints are included.

**H18 — Delisting and corporate-action treatment changes anomaly conclusions.** Strategies that select distressed or small securities may be especially sensitive to terminal-return assumptions.

### Experiments

- Add point-in-time market capitalisation, dollar volume, and liquidity proxies.
- Model turnover-dependent transaction costs and participation caps.
- Report capacity by portfolio size and market-impact assumptions.
- Keep unresolved corporate actions explicit; never silently convert unknown returns to zero.
- Compare results on the same point-in-time universe and dates.

## Statistical protocol

All new research tracks should follow these standards:

1. **Predeclare the hypothesis.** Record the expected sign, mechanism, null, primary outcome, and main competing explanation before examining results.
2. **Point-in-time features.** No future filings, future universe membership, future graph edges, or revised future classifications.
3. **Walk-forward evaluation.** At date t, fit only on labels whose outcome is observable by t. Keep the forecast horizon and formation convention consistent.
4. **Ablation.** Compare the new feature against the existing model without it, on exactly the same dates and assets.
5. **Multiple-testing control.** Track every tested variant. Use false-discovery controls for broad signal screens and block bootstrap or appropriate HAC inference for dependent monthly observations.
6. **Economic significance.** Report net returns, turnover, drawdown, concentration, and capacity assumptions alongside statistical significance.
7. **Stability.** Report subperiods, market-cap buckets, sectors when available, and sensitivity to graph window and neighbour count.
8. **Reproducibility.** Save configuration, data provenance, universe definition, random seed, feature version, and output tables for every experiment.

Do not select the best of dozens of variants and then report its unadjusted t-statistic as if it were the only test.

## Near-term implementation roadmap

### Phase A — Directed return networks

- [x] Add a point-in-time directed lead–lag network.
- [x] Add peer momentum and in-strength characteristics.
- [x] Integrate the features into walk-forward Ridge, Elastic Net, and Fama–MacBeth models.
- [x] Add a dashboard panel for network IC.
- [x] Add degree-preserving directed graph placebos and peer-signal IC comparisons.\n- [x] Add point-in-time size and SIC-industry residualisation where the provider supplies classifications.\n- [ ] Add full walk-forward model ablation tables and matched-degree placebo portfolio tests.
- [ ] Add graph stability, edge turnover, and effective-neighbour diagnostics.

### Phase B — Accounting information dynamics

- [x] Add filing-to-filing change, acceleration, and revision momentum features with vintage-depth coverage diagnostics.
- [x] Add a matched-sample, strictly walk-forward baseline-versus-revision model comparison.
- [ ] Add signal age and decay profiles.
- [x] Add a conservative filing-availability event study using the first month-end strictly after publication, leave-one-out peer returns, overlapping-horizon HAC and BH adjustment.
- [x] Separate first publications, amendment-form changes and other observed vintage changes in the audit output. Full restatement classification remains provider/document limited.

### Phase C — Conditional factor risk

- [ ] Add market drawdown, realised volatility, and cross-sectional dispersion states.
- [ ] Add momentum crash diagnostics and conditional downside-risk models.
- [ ] Compare static and managed factor exposures with net-of-cost walk-forward tests.

### Phase D — Portfolio implementation

- [ ] Add point-in-time size and liquidity measures.
- [ ] Add liquidity-aware position caps and turnover budgets.
- [ ] Add effective number of bets and network-aware concentration metrics.
- [ ] Add experiment manifests and machine-readable result archives.

## Questions to guide the next experiments

These are research questions, not assumptions about what the data will show:

1. Is peer momentum really information diffusion, or is it just a more complicated proxy for industry momentum and common factor exposure?
2. If A predicts B, does B also predict A? If not, what economic mechanism explains the asymmetry?
3. Do the most predictive edges also connect firms with the greatest shared downside risk?
4. Does a network signal work because investors are inattentive, because supply-chain shocks propagate slowly, or because the network is proxying for an omitted factor?
5. Are accounting revisions more predictive when the firm's network neighbours are already moving in the same direction?
6. Does network centrality predict lower idiosyncratic risk but higher systemic tail exposure?
7. Does the signal survive when we remove the largest connected component, or is the entire result driven by a small cluster of mega-cap stocks?
8. Can we identify a regime in which value, momentum, and profitability become complements rather than substitutes?
9. How much of the apparent edge is left after turnover, spread, market impact, and delisting uncertainty?
10. Which negative result would most strongly falsify the economic story?

## Reference list

- Yu, M., Hu, X. and Zhong, A. (2023). Trade links and return predictability: The Australian evidence. *Pacific-Basin Finance Journal*. [https://doi.org/10.1016/j.pacfin.2023.101975](https://doi.org/10.1016/j.pacfin.2023.101975)
- Lee, C. M. C., Shi, T. T., Sun, S. T. and Zhang, R. (2024). Production complementarity and information transmission across industries. *Journal of Financial Economics*. [https://doi.org/10.1016/j.jfineco.2024.103812](https://doi.org/10.1016/j.jfineco.2024.103812)
- Ahn, J. C., Gorduză, D. and Park, S. (2024). Hidden neighbours: extracting industry momentum from stock networks. *Financial Markets and Portfolio Management*. [https://doi.org/10.1007/s11408-024-00455-4](https://doi.org/10.1007/s11408-024-00455-4)
- Howard, C. (2025). Causal Network Representations in Factor Investing. *Intelligent Systems in Accounting, Finance and Management*. [https://doi.org/10.1002/isaf.70001](https://doi.org/10.1002/isaf.70001)
- Billio, M., Caporin, M., Panzica, R. and Pelizzon, L. (2023). The impact of network connectivity on factor exposures, asset pricing, and portfolio diversification. *International Review of Economics & Finance*. [https://doi.org/10.1016/j.iref.2022.11.002](https://doi.org/10.1016/j.iref.2022.11.002)
- Daniel, K. and Moskowitz, T. J. (2016). Momentum Crashes. *Journal of Financial Economics*. [https://www.nber.org/papers/w20439](https://www.nber.org/papers/w20439)
- Angelidis, T. and Tessaromatis, N. (2023). The disappearing profitability of volatility-managed equity factors. *Journal of Financial Markets*. [https://doi.org/10.1016/j.finmar.2023.100857](https://doi.org/10.1016/j.finmar.2023.100857)


### Phase A extension — Neutralisation and degree-matched placebos

The network module now reports raw peer momentum, a degree-matched placebo peer score, observed-minus-placebo peer momentum, and a cross-sectional residual signal. Directed double-edge swaps preserve every node's in-degree and out-degree; edge weights are permuted across the rewired graph and incoming weights are renormalised. Eight degree-preserving placebo graphs are re-drawn at each formation date using deterministic, distinct seeds; the dashboard reports the median placebo score and its cross-seed standard deviation rather than hiding seed dispersion.

The residual signal is estimated separately at each formation date against own-stock 12–1 momentum, log market capitalisation, and SIC two-digit industry fixed effects when SIC is available. Market capitalisation is reconstructed from contemporaneous unadjusted price and the latest shares-outstanding vintage publicly available by that date. SEC Company Facts SIC metadata and synthetic SIC labels are retained. The current Sharadar adapter does not expose SIC, so Sharadar runs omit industry fixed effects and explicitly report the coverage limitation; no sector label is inferred from its security category.

The dashboard compares observed and degree-matched placebo rank IC and displays the neutralised signal. The directed lead–lag score is also compared with a symmetric contemporaneous-correlation peer score estimated over the same trailing target-return window. The symmetric baseline corrects across the full family of undirected pairs, retains an edge when either endpoint selects it among its top-k neighbours, and normalises incoming weights. It asks whether directional timing adds information beyond ordinary positive co-movement. These are diagnostics rather than causal tests. Degree-preserving randomisation does not preserve geography, sector, common ownership, edge-weight topology, or the full dependence structure of the original graph. The common-sample out-of-sample model ablation and cost-aware long–short portfolio comparison are now implemented. Rolling edge persistence, incoming/outgoing degree, in-strength, and effective-neighbour counts are reported in the dashboard. The dashboard also reports seven predeclared one-at-a-time sensitivity configurations around the 36-month / five-neighbour / 0.05-correlation-floor baseline. For universes larger than 100 assets, sensitivity is run on a deterministic 100-asset subsample and is explicitly descriptive; no best setting is selected.


### Phase A extension — Common-sample walk-forward ablation

The dashboard now compares seven Ridge specifications: a non-network baseline; baseline plus directed lead–lag peer momentum; baseline plus network in-strength; baseline plus both directed peer momentum and in-strength; and baseline plus symmetric correlation, neutralised peer momentum, or degree-matched placebo. The baseline excludes all network-derived fields, including network in-strength and observed-minus-placebo excess.

The comparison uses a strict common complete-case sample: an asset-date is eligible only when every baseline characteristic, each of the five candidate network features, and the next-period target are observed. All seven specifications therefore share identical target observations. Each model is refit using only strictly prior formation dates, with the same rolling window and Ridge penalty.

Reported outcomes are monthly out-of-sample rank IC, Newey–West HAC inference for each mean rank IC, paired incremental rank-IC differences versus the non-network baseline, Benjamini–Hochberg q-values across the six paired comparisons, incremental pooled cross-sectional OOS R-squared, and cost-aware dollar-neutral long–short portfolio metrics. Portfolio weights formed at date t are aligned with the forward return from t to t+1. The common-sample restriction can materially reduce coverage; the dashboard reports the retained observation count.

This is an incremental predictive ablation, not a causal design. The placebo is a feature from a degree-matched random graph, not an independent market benchmark. Portfolio metrics deduct proportional turnover costs but do not include short-borrow fees, financing, market impact, liquidity constraints, or capacity. Synthetic-data results remain software validation rather than market evidence.




### Research frontier — ordered signatures and economic peer networks

Two 2026 papers motivate the next generation of the network study:

- Cartea, Cucuringu, and Jin, [“Detecting lead–lag relationships in stock returns and portfolio strategies”](https://doi.org/10.1016/j.jempfin.2026.101775), *Journal of Empirical Finance* 89 (November 2026), Article 101775. Their key point is that a strong contemporaneous common factor can make ordinary cross-correlation peak at lag zero even when a delayed channel exists. They use ordered level-2 signatures and a discrete lag-1 antisymmetric statistic, \(\widehat A_{ij}=\frac{1}{2(n-1)}\sum_{t=2}^{n}(r_{i,t-1}r_{j,t}-r_{j,t-1}r_{i,t})\), to identify direction. **Next methodological extension:** implement this as a separate daily lead–lag benchmark, not as a silent replacement for the monthly Pearson graph. Daily corporate-action-adjusted returns, rolling-window inference, and realistic trading costs are prerequisites; the paper's reported performance is not transferable to QR1.
- Avramov, Ge, Li, and Linton, [“Dual Peer Effects and Cross-Stock Predictability”](https://doi.org/10.1016/j.jfineco.2026.104274), *Journal of Financial Economics* 180 (2026), Article 104274. Their Peer Index combines peer strength with a firm's position in an economically motivated peer network and predicts returns and earnings surprises. **Next economic-link extension:** compare the return-inferred network with feasible industry/sector peer graphs first, then supplier/customer or analyst-coverage links only when point-in-time histories are available.

These are research directions, not evidence that QR1 has an exploitable alpha. The signature statistic and economic peer index must be implemented as separate, predeclared benchmarks with their own point-in-time and cost tests.

### Phase A extension — Graph-parameter sensitivity

The sensitivity module varies one setting at a time: graph window (24, 36, 60 months), neighbour count (3, 5, 8), or positive-correlation floor (0.02, 0.05, 0.10), with the 36 / 5 / 0.05 specification as the reference. All configurations are evaluated on the same complete-case asset-date sample and with the same forward-return alignment and turnover-cost model. This is descriptive robustness analysis, not a hyperparameter search: no configuration is selected based on its reported Sharpe or rank IC. When the selected universe exceeds 100 names, the sensitivity panel uses a deterministic 100-name subsample to keep the dashboard responsive; the primary network feature and walk-forward ablation continue to use the full selected universe.

### Public implementation cross-check — graph diffusion

The public repository [tatsunori-ono/graph-diffusion-equity-research](https://github.com/tatsunori-ono/graph-diffusion-equity-research) provides a useful engineering cross-check: it explicitly timestamps rolling graphs at t−1, tests future-perturbation invariance of earlier predictions, refits models walk-forward, and reports permutation/bootstrap diagnostics. QR1 adapts the testing discipline, not its graph definition: that project uses rolling contemporaneous correlation and residual-return diffusion, whereas QR1's primary graph estimates directed source-to-target lead–lag dependence. Its small-universe reported real-data results are negative; no performance numbers are transferred or treated as evidence for QR1.

### Phase E — Market frictions and implementability (H16–H18)

The H16–H18 extension adds daily dollar-volume inputs for SEC/yfinance and
Sharadar price sources. Synthetic mode generates a reproducible volume panel
strictly for pipeline validation. Trailing ADV is calculated from the last 63
daily observations available on or before each formation date, requiring at
least 20 observations.

- **H16 — Liquidity-conditioned momentum:** compares monthly momentum rank IC
  in the least- and most-liquid cross-sectional thirds. The primary effect is
  low-ADV minus high-ADV rank IC; Newey–West inference preserves missing
  calendar months and the two inferential tests H16/H18 receive a common
  Benjamini–Hochberg adjustment. This is a liquidity-bucket comparison, not a
  direct bid–ask-spread or investor-attention test.
- **H17 — Capacity and factor ranking:** compares the rank ordering of
  long–short factor Sharpe ratios before and after capping each position at
  5% of trailing ADV over a 21-trading-day rebalance horizon, for a stated
  USD 10 million NAV. The long and short sleeves are matched to preserve
  dollar neutrality; constrained exposure is not levered back up. This is a
  transparent participation-cap scenario, not a market-impact model or a
  capacity estimate. Results depend on NAV, participation, and holding-period
  assumptions and are descriptive rather than a separate significance test.
- **H18 — Terminal-event sensitivity:** compares momentum rank IC from raw
  price returns with event-adjusted returns in formation months whose next
  period return panel changes under documented delisting/acquisition treatment.
  It reports the adjusted-minus-raw IC difference with HAC inference. It does
  not invent delisting returns: unresolved terminal events remain unresolved,
  and the post-last-trade zero-return convention is explicitly a cash
  liquidation assumption. H18 is insufficient when no relevant event-adjusted
  observations are present.

Missing daily volume or corporate-action coverage is not imputed. In particular,
the SEC/yfinance source has no corporate-action event archive in this project,
so H18 remains insufficient there; synthetic results validate code only.
Sharadar's public test key coverage remains limited, and its volume fields must
be present in the provider response for H16/H17 to run.



### Phase G — Signal robustness and cross-sectional structure (H19–H21)

H19–H21 examine whether momentum results are robust to factor crowding, industry composition, and firm size. The evaluator uses point-in-time aligned factor, market-cap, industry, and forward-return panels. Missing metadata is left missing rather than inferred.

- **H19 — Crowding and momentum decay:** computes mean absolute cross-factor correlation at each formation date and regresses current momentum rank IC on the *prior month's* crowding measure with HAC standard errors. A negative slope is consistent with crowded factor environments preceding weaker momentum efficacy. This is predictive, not causal.
- **H20 — Industry-relative momentum:** subtracts each industry's contemporaneous cross-sectional median momentum score, retaining industries with at least two observed constituents. It compares industry-relative and absolute momentum rank IC on identical asset-date observations. The effect is relative minus absolute rank IC; it is not a sector-neutral portfolio return or a transaction-cost-adjusted strategy.
- **H21 — Size-segment robustness:** estimates momentum rank IC separately in small-, mid-, and large-cap terciles formed from point-in-time market capitalisation. Each tercile has its own monthly IC series and HAC mean test. These are separate tests, not a formal test that segment effects differ from one another.

The five inferential rows (H19, H20, and the three H21 size segments) receive one Benjamini–Hochberg adjustment as a single predeclared family. At least 24 usable months are required for a supported/not-supported classification. Missing industry or market-cap panels produce insufficient evidence for the corresponding tests. SEC-derived industry and market-cap coverage depends on issuer metadata and filing availability; the current Sharadar adapter does not supply a complete SIC industry panel, so H20 can remain unavailable in Sharadar mode. Synthetic data validates software behavior only.


### Phase H — Temporal stability and horizon sensitivity (H22–H24)

H22–H24 evaluate the canonical point-in-time 12–1 momentum signal against future returns. They use the same signal panel and formation dates, with no look-ahead in the forward-return construction.

- **H22 — Temporal trend:** estimates the linear trend in monthly one-month rank IC, with time measured in years and Newey–West HAC errors (six lags). The predeclared directional alternative is a non-negative trend; this is not proof that the signal is stationary.
- **H23 — Midpoint shift:** estimates the post-midpoint minus pre-midpoint mean rank-IC difference using a HAC regression with a split fixed at the chronological sample midpoint. This is a two-sided diagnostic for a level shift, not a data-mined breakpoint search. It does not establish the cause of any change.
- **H24 — Forward-horizon sensitivity:** estimates mean cross-sectional rank IC for cumulative 1-, 3-, and 6-month forward returns. The 3- and 6-month targets overlap across formation dates; HAC lag lengths are at least horizon minus one (2 and 5 months, respectively). These overlapping horizon results are not independent.

The five predeclared tests (H22, H23, and the three H24 horizons) share one Benjamini–Hochberg correction. The rolling 36-month IC is descriptive; it is not an additional inferential test. A cumulative multi-month return is measured from the formation-date price to the price at the horizon, so it includes intervening months and is not a sequence of independent monthly observations. Synthetic results validate implementation only and are not empirical market evidence.


### Phase I — Out-of-sample signal persistence (H28–H30)

This phase asks whether a factor's historical predictive efficacy contains information about its next-period efficacy, rather than merely documenting historical instability.

- **H28 — First-order IC persistence:** regress current monthly 12–1 momentum rank IC on the prior month's realised rank IC using Newey–West HAC errors.
- **H29 — Trailing-state persistence:** test whether the trailing 12-month mean rank IC, computed strictly through the prior month, predicts current rank IC.
- **H30 — Forecast value:** compare an expanding-window AR(1) forecast of next month's rank IC with an expanding historical-mean benchmark. Report the out-of-sample R-squared and HAC inference on the benchmark-minus-model squared-error differential.

Forecasts are made before the target month's forward returns are observed. Missing IC months remain missing and are never compressed into adjacent observations when constructing AR(1) pairs. H28–H30 share one Benjamini–Hochberg family. The suite reports forecast skill, not a security-selection strategy; a forecast of aggregate IC does not by itself establish tradable timing value. Synthetic calibration is software validation only.


### Phase J — Short-term reversal research deep dive (H02)

H02 has a dedicated study of the negative latest-completed-month return, measured from month-end t−1 to t and evaluated against t to t+1. The main-suite rank IC uses the raw return signal rather than a clipped z-score. The deep-dive page adds dependence-aware inference, winsorisation and a one-month-stale signal diagnostic, point-in-time size/industry neutralisation, dollar-volume terciles, a daily-price split between the earlier formation-month return and its final five trading sessions, and an optional closing-midquote comparison to diagnose transaction-price bounce. It reports turnover and proportional costs for a dollar-neutral loser-minus-winner portfolio.

The final-five-session comparison is a microstructure warning diagnostic, not a bid–ask-bounce identification test. Quote midpoints, trade direction, or intraday data are needed to identify bid–ask bounce directly. The primary H02 test remains the sole confirmatory statistic within the deep-dive page; sensitivity variants are not separate discoveries. Family-level inference continues to use the BH-adjusted H02 q-value from the predeclared H01–H15 family. Synthetic calibration is software validation only.



### Phase K — Point-in-time filing revisions and incremental value

The revision engine treats a later observation for the same issuer and fiscal
period as a candidate vintage, not automatically as a revision event. It
compares adjacent vintages on two tracked concepts: operating income divided by
total assets (ROA) and positive book equity. An event is counted only when at
least one comparable tracked measure changes. An identical comparative
re-publication refreshes filing age but is not a changed-vintage event. If a
follow-up vintage exists but neither tracked concept can be compared, the
revision signal remains missing rather than being set to zero.

The feature layer separates:

- **ROA revision momentum:** sum of the latest four non-missing same-period
  vintage-to-vintage ROA changes.
- **ROA revision acceleration:** the latest publication-date aggregate ROA
  change less the preceding distinct publication-date aggregate. Same-day
  changes are aggregated, and unchanged comparable vintages contribute zero.
  It remains missing until two distinct publication dates with comparable ROA
  changes exist.
- **Book-equity revision momentum:** sum of log changes in positive book equity,
  equivalent to compounding the eligible percentage revisions.
- **Revision count:** count of observed changed-vintage events over a
  configurable availability-date lookback.
- **Filing age and revision age:** days since the latest available filing and
  latest observed changed vintage, kept distinct.

After the first known filing, a zero revision-momentum value means no observed
change in the tracked concept. Before the first known filing, the value remains
missing. Flat cross-sectional revision panels are standardised to zero for
observed assets, because a month with no cross-sectional ranking information
should not be discarded as if the data were unavailable.

**Incremental-value protocol.** The dashboard compares a fixed baseline of six established
price/accounting factors (12–1 momentum, reversal, low volatility, value,
profitability and conservative investment) plus filing freshness against the
same Ridge specification augmented with ROA revision momentum, book-equity
revision momentum and 365-day changed-vintage count. Filing freshness is
deliberately a baseline control rather than being credited to revision alpha.
ROA revision acceleration and days since the last revision are exploratory
single-feature diagnostics, not inputs to the confirmatory nested model. Both variants share a complete-case asset-date mask
defined using predictor availability only. Realised forward returns are not
used to define the prediction mask; they enter only as historical training
labels after their outcomes have become observable, and as evaluation targets
after predictions have been generated. Both variants use the same 60-month
rolling window, 24-month minimum history and Ridge penalty. The report includes
paired OOS rank IC, the HAC test of the monthly IC difference, pooled
cross-sectional OOS R-squared and the identical asset-date observation count.

Single-feature ICs are exploratory and use each feature's own available sample;
their p-values are adjusted together with Benjamini–Hochberg. They must not be
confused with the matched nested model comparison. The nested comparison is
one predeclared confirmatory test, not a search over hyperparameters.

**Coverage interpretation.** The vintage audit reports asset-period depth,
multi-vintage share, follow-up vintage count, the share of follow-ups with at
least one comparable tracked concept, and observed changed-vintage events.
Change rates are reported both per all follow-ups and per comparable follow-up.
An accession-linked event ledger retains prior/current availability dates, ROA
and book-equity values, filing forms and accession identifiers.
Where SEC form metadata exists, changed events are split between amendment
forms and other forms; this is a document-type diagnostic, not proof that an
amendment is a material restatement. The observed-change rate divides tracked changes by all supplied
follow-up vintages, including those whose concepts cannot be compared; it is
therefore not a true restatement rate. SEC Company Facts is not a complete
restatement archive, and a provider's as-reported dimensions have their own
coverage and version semantics. A numeric change is not classified as an
accounting error, fraud, or material restatement without filing-form and
document-level evidence.

**Current limitation.** ROA revisions are computed from the provider's supplied
operating-income and asset values. Provider field definitions must be verified
for fiscal-period comparability (including quarterly versus year-to-date
presentation), currency/scale consistency, and amendment treatment before
real-data results are interpreted. Synthetic revision histories validate
software timing and model plumbing only; they do not establish market alpha.


**Filing-availability event study.** The dashboard now maps first observed vintages
and observed changed-vintage events to the first month-end strictly after the
conservative public-availability date. It measures 1-, 3- and 6-month returns
against an equal-weight peer benchmark excluding the event security. Multiple
filings for the same security, formation month and event type share one
asset-month return observation while retaining the number of underlying
filings. The 3- and 6-month windows overlap, so HAC lags are at least horizon
minus one; p-values across event type and horizon are adjusted as one BH family.
This is a descriptive timing study, not a causal announcement test. First observed vintages are not analyst-consensus earnings surprises and may
not be the issuer's first-ever filing when provider history is incomplete.
Overlapping events may share return windows. The event study deliberately discards the
partial month between filing availability and the next month-end rather than
assuming the filing was public before that month's close. The SEC adapter also
retains the accession-level acceptance timestamp from the submissions endpoint
when available. The conservative monthly formation rule still uses
filingDate + one calendar day; acceptance time is preserved for audit and
future daily-resolution research. Acceptance timestamps may be absent for
older accessions not present in the SEC submissions recent-file index.


**Reproducibility manifest.** The dashboard exports a JSON manifest containing
the data source, universe and run settings, model specification, software
versions, code revision when available, result summaries, and SHA-256
fingerprints of the price, forward-return and filing panels. Credential-like
configuration keys are redacted recursively. Non-finite results serialize as
JSON null. The manifest identifies the exact input panels but does not archive
the raw provider data; retain the source snapshot separately when licensing
permits. The fingerprint is intended to detect accidental changes in inputs,
not to replace source provenance or data licensing records.


### Recent literature updates and research implications

- **Lyle, Siano and Yohn (2025; revised 2026), [Re-Adjusted Financial Statement Data: Challenges and Implications for Empirical Research](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5107985).** Using Compustat Snapshot, the authors report repeated revisions to the same firm-period observations and material changes to accounting values; their replication analysis finds that a substantial share of accounting anomalies changes materially across vintages. This is the strongest motivation for preserving vintage lineage and running a controlled latest-value versus original-vintage ablation. It is a working paper, not a claim that the same revision frequency applies to our SEC/Sharadar universe.
- **Wang (2026), [Point-in-Time Data Integrity in Quantitative Equity Research](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7183438).** This working paper formalizes valid, public, system and tradable time, bitemporal storage, duration classification and cryptographically identifiable experiment manifests. QR1 currently stores fiscal period end, conservative public availability, SEC acceptance time when available, and the first monthly tradable formation date. System-time ingestion snapshots and explicit quarter/YTD/annual lineage remain future work.
- **Guettler, Naeem, Norden and Van Doornik (2024), [Pre-publication revisions of bank financial statements: A novel way to monitor banks?](https://www.sciencedirect.com/science/article/abs/pii/S1042957324000020), Journal of Financial Intermediation.** Their bank setting studies revisions before public release. This is not the same phenomenon as public SEC filing-vintage changes: our public data cannot observe internal pre-publication revisions. It motivates a clear boundary between public restatement signals and private supervisory signals.
- **Schroeder (2025), [Effects of Non-Reliance Disclosures in Form 8-K Filings on Stock Prices](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5118253).** Item 4.02 non-reliance disclosures precede formal restatements and may provide a distinct early-warning signal. QR1 should treat this as a separate 8-K event stream, not fold it into ordinary 10-Q/10-K vintage changes.
- **Trading Behavior and Price Adjustment Following Earnings Restatement Disclosures by US Multinational Corporations (2025), [Journal of Corporate Accounting & Finance](https://onlinelibrary.wiley.com/doi/10.1002/jcaf.70021).** This study motivates testing the timing of market adjustment after restatement disclosures, while separating price reaction from trading-volume response.

**Next controlled data-integrity experiment.** Compare four information sets while holding the asset universe, target returns, model, training window and portfolio construction fixed: (A) period-end activation with latest values (deliberately leaky upper-bound diagnostic); (B) filing-date activation with latest values; (C) accession-level original reported values at public availability; and (D) original reported values at the first tradable monthly formation date. The A/B cases are diagnostic leakage controls, never candidate production signals. The comparison should report how IC, OOS R² and portfolio spread change as timing and vintage rules become progressively stricter. Before implementing A/B, ensure the latest-value reconstruction is explicitly marked as contaminated and cannot enter the main dashboard scorecard.
