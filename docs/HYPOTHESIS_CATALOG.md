# Fifteen Predeclared Equity Research Hypotheses

This catalogue defines the hypothesis suite implemented in the dashboard's **Hypothesis lab** tab. The tests are designed to be falsifiable, comparable, and explicit about information timing.

## Statistical protocol

- Formation-date signal at month t predicts the return from t to t+1. Row t is the month-end formation date. Conventional 12–1 momentum is P[t−1]/P[t−13]−1, omitting the latest completed month t; H02 uses the negative return P[t]/P[t−1]−1 ending at formation t.
- Price-derived inputs use only information available at formation t. The H15 market-state variable is deliberately lagged through t−1.
- Filing-derived features use only filing vintages with `available_date <= formation_date`.
- H01-H14 use the time series of monthly cross-sectional Spearman rank IC. H01 and H02 use their raw return-based signals for rank inference; clipped standardised model features are not substituted for the primary rank signals.
- H15 estimates the change in monthly momentum rank IC in a high-volatility state.
- Mean-IC and interaction inference uses Newey-West HAC standard errors.
- The 15 p-values are adjusted together using Benjamini-Hochberg at q=10%.
- If a hypothesis has no estimable p-value, it remains in the predeclared family as p=1 for the adjustment; its displayed q-value remains missing and its status is insufficient evidence.
- A hypothesis is **Supported** only when it has at least 24 usable months, the estimated effect has the predeclared sign, and its BH-adjusted q-value is below 10%.
- **Not supported** means the available sample did not meet that evidence threshold. **Insufficient evidence** means too few usable months or an unestimable statistic. Neither category proves the economic mechanism false.

The suite reports effect size, HAC t-statistic, raw p-value, adjusted q-value, and usable months. The dashboard also exposes monthly IC histories and a factor-crowding diagnostic.

## Hypothesis catalogue

| ID | Hypothesis | Expected direction | Operational test | Main competing explanation |
|---|---|---:|---|---|
| H01 | 12–1 momentum | + | Rank IC of cumulative return P[t−1]/P[t−13] at formation t, skipping the latest completed month t | Common market/industry trend; short-term reversal; sector momentum |
| H02 | Short-term reversal | + | Rank IC of negative return from month-end t−1 to t, predicting t to t+1 | Liquidity provision; bid–ask bounce; stale prices; temporary price pressure |
| H03 | Low-volatility premium | + | Rank IC of negative trailing 12-month volatility | Leverage, quality, or defensive-sector exposure |
| H04 | Value | + | Rank IC of point-in-time book-to-market | Distress and accounting measurement |
| H05 | Profitability | + | Rank IC of gross profit / total assets | Industry composition and accounting comparability |
| H06 | Conservative investment | + | Rank IC of negative year-over-year asset growth | Firm lifecycle and growth opportunities |
| H07 | Peer momentum | + | Rank IC of neighbour-weighted 12–1 momentum from the directed lagged-return network | Industry and common-factor momentum |
| H08 | Network centrality discount | − | Rank IC of incoming network strength | Network size, estimation noise, or omitted risk |
| H09 | Incremental peer momentum | + | Rank IC of peer momentum residualised on own 12–1 momentum cross-sectionally | Nonlinear own-momentum exposure |
| H10 | ROA trend | + | Rank IC of latest known quarterly ROA less ROA four fiscal quarters earlier | Earnings seasonality and reporting mix |
| H11 | Filing freshness | + | Rank IC of negative days since latest known filing | Reporting frequency and firm size |
| H12 | Filing timeliness | + | Rank IC of negative reporting lag (available date less fiscal period end) | Firm size, complexity, and earnings news |
| H13 | Price–fundamental confirmation | + | Rank IC of the minimum of standardised momentum and profitability; high only when both are strong | Simple quality or momentum exposure |
| H14 | ROA revision momentum | + | Rank IC of the sum of the latest four non-missing same-period vintage-to-vintage ROA changes | Mechanical re-reporting, accounting noise, provider vintage gaps, and stale revisions |
| H15 | Momentum state dependence | − | HAC slope of monthly momentum rank IC on a lagged high-volatility indicator | Crisis sample composition and volatility clustering |

H15's high-volatility threshold is an expanding historical median. It is not estimated from the full sample. The market-volatility input is formed from the equal-weighted universe return through t-1.

## H01 and H02 deep dives

- H01 has a dedicated [12–1 momentum protocol](H01_MOMENTUM_DEEP_DIVE.md) and implementation. It specifies the skipped-month signal, point-in-time neutralisation, dependence-aware inference, quantile monotonicity, and net portfolio diagnostics.
- H02 has a dedicated [short-term reversal protocol](H02_SHORT_TERM_REVERSAL_DEEP_DIVE.md) and implementation. It decomposes the formation month into earlier-month and final-five-session components, compares adjusted closes with optional daily closing midquotes, examines lagged liquidity concentration, and evaluates turnover costs.

Both dashboards support empirical CSV panels but clearly distinguish uploaded-data results from synthetic software calibration.

- H03–H06 have dedicated deep dives: [low volatility](H03_LOW_VOLATILITY_DEEP_DIVE.md), [value](H04_VALUE_DEEP_DIVE.md), [profitability and quality](H05_PROFITABILITY_DEEP_DIVE.md), and [conservative investment](H06_CONSERVATIVE_INVESTMENT_DEEP_DIVE.md). H05 compares raw gross profitability with alternative accounting definitions and value interactions. H06 evaluates point-in-time asset growth, neutralisation controls, and profitability-conditioned investment spreads.

## Why these hypotheses?

### 1. Information diffusion and economic networks

Recent work connects stock returns through supply-chain and production relationships:

- Yu, Hu and Zhong (2023), **Trade links and return predictability: The Australian evidence**, *Pacific-Basin Finance Journal*. Finds that customer returns predict supplier returns and that the effect varies with attention and firm size. [DOI: 10.1016/j.pacfin.2023.101975](https://doi.org/10.1016/j.pacfin.2023.101975)
- Yu, Hu and Zhong (2024), **Network centrality, information diffusion and asset pricing**, *International Review of Financial Analysis*. Studies the pricing and information-diffusion implications of trade-network centrality. [DOI: 10.1016/j.irfa.2024.103223](https://doi.org/10.1016/j.irfa.2024.103223)
- Lee, Shi, Sun and Zhang (2024), **Production complementarity and information transmission across industries**, *Journal of Financial Economics*. Shows that links based on production complementarity can connect firms across conventional industry boundaries. [DOI: 10.1016/j.jfineco.2024.103812](https://doi.org/10.1016/j.jfineco.2024.103812)
- Duan and Larkin (2025), **Short-term institutional investors and the diffusion of supply chain information**, *Journal of Empirical Finance*. Studies institutional investors' ability to process public but slowly diffusing supply-chain information. [DOI: 10.1016/j.jempfin.2025.101581](https://doi.org/10.1016/j.jempfin.2025.101581)
- Jin (2024), **Business aspects in focus, investor underreaction and return predictability**, *Journal of Corporate Finance*. Uses earnings-call topic similarity to measure time-varying business relatedness. [DOI: 10.1016/j.jcorpfin.2023.102525](https://doi.org/10.1016/j.jcorpfin.2023.102525)
- Zhang, Qiao, Ge and Shen (2026), **Uncovering interfirm links through textual topic similarity: A comomentum analysis in financial markets**, *The British Accounting Review*. Uses MD&A topic similarity to build interfirm links and tests peer-return and earnings-surprise predictability. [DOI: 10.1016/j.bar.2024.101446](https://doi.org/10.1016/j.bar.2024.101446)

The present implementation uses a return-derived predictive graph because verified supply-chain and historical text-link data are not currently available in the project's provider pipeline. The graph is not a causal network. H07-H09 are preliminary tests; an economic network should eventually be compared with the return-derived network.

### 2. Accounting information and disclosure timing

- Brooks, Cheng, Liu and Yu (2024), **The timeliness of 10-K filings, financial performance, and stock returns**, *Journal of Corporate Accounting & Finance*. Studies the association between filing timing, future financial performance, and returns. [DOI: 10.1002/jcaf.22665](https://doi.org/10.1002/jcaf.22665)
- Lyle, Siano and Yohn (2026 revision), **Re-Adjusted Financial Statement Data: Challenges and Implications for Empirical Research**. Examines the consequences of financial-statement data vintages for empirical research. [SSRN 5107985](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5107985)
- Siano (2025), **The News in Earnings Announcement Disclosures: Capturing Word Context Using LLM Methods**, *Management Science*. Finds that contextual language features in earnings releases contain information beyond conventional textual and financial-statement surprise measures. [DOI: 10.1287/mnsc.2024.05417](https://doi.org/10.1287/mnsc.2024.05417)
- Zhang et al. (2026) also motivate the possibility that textual peer links predict future earnings surprises, not only returns.

The current suite tests accounting levels, ROA trends, filing freshness, reporting speed, and same-period vintage revisions. It does not yet ingest historical 10-K/10-Q text or earnings-call transcripts. H11-H14 are therefore constrained by the coverage and vintage quality of the chosen data source.

### 3. Factor timing and implementation

- Schwarz (2025), **On the performance of volatility-managed equity factors — International and further evidence**, *Journal of Empirical Finance*. Finds that volatility management is not a panacea and that transaction costs erode much of the benefit for several factors. [DOI: 10.1016/j.jempfin.2024.101560](https://doi.org/10.1016/j.jempfin.2024.101560)

H15 is deliberately a narrow test of momentum IC conditional on lagged market volatility. It is not a volatility-managed portfolio backtest. A subsequent implementation should compare exposure scaling, downside-risk scaling, turnover, and costs.

## Interpretation and limitations

1. **This is a screening suite, not a factor-discovery machine.** The 15 tests are predeclared, but the characteristics themselves are not all independent. BH correction helps control the family of reported tests; it does not correct every form of research selection or dependence.
2. **Synthetic mode tests code paths, not market hypotheses.** A result from generated data is a software demonstration and has no empirical asset-pricing interpretation.
3. **Universe quality matters.** SEC/yfinance is not a complete point-in-time security master. Sharadar coverage depends on subscription and its historical identifier/action coverage. A manually entered universe is not survivorship-free.
4. **Filing revisions are not synonymous with earnings surprises.** H14 sums up to four changes between known vintages of the same fiscal-period ROA. It is not a consensus-forecast surprise; unchanged comparative re-publications are not counted as revisions.
5. **Network centrality is not economic centrality.** H08 uses in-strength in the return-derived graph, not customer/supplier concentration or production-network centrality.
6. **The test horizon is one month.** Some mechanisms may operate over shorter event windows or longer holding periods. Those require separate, correctly timed tests.
7. **A statistical result is not an implementable strategy.** Transaction costs, borrow fees, market impact, capacity, delisting recovery and portfolio constraints remain separate requirements.

## Next research extensions

- Replace return-derived peer links with point-in-time customer/supplier links, production-complementarity measures, and filing-text similarity.
- Add an event-study engine for earnings releases and filing announcements using timestamps and daily prices.
- Compare original filings, amendments, and restatements separately.
- Add industry and market-cap neutralised ICs, matched-universe controls, and degree-preserving network placebos.
- Add block-bootstrap confidence intervals and a persistent experiment registry to account for repeated research iterations.
- Add portfolio-level net returns and turnover for each hypothesis, not just rank IC.


## Portfolio-level translation

H01–H14 are also translated into monthly dollar-neutral long–short portfolios. At each formation date, the expected sign is applied to the signal, the top quantile is held long, and the bottom quantile is held short. The default portfolio has 100% long and 100% short exposure (200% gross, zero net). Formation weights at month t earn the realised return at t+1. The backtest reports gross/net returns, one-way turnover, transaction costs, and exposures. Initial deployment is charged.

This is a first implementability screen, not a complete execution simulation. The cost model is proportional and symmetric; it does not yet include stock-borrow availability or fees, rebates, financing, market impact, liquidity constraints, or capacity. Long–short returns from the synthetic mode are software checks only. The dashboard therefore labels these as research portfolios and does not present them as executable strategies.


## H03 — Low-volatility premium

**Primary signal:** negative trailing 12-month sample standard deviation of monthly returns, ending at t−1, predicting the return from formation date t to t+1. The primary test is mean monthly cross-sectional rank IC.

**Deep dive:** [H03 methodology and falsification protocol](H03_LOW_VOLATILITY_DEEP_DIVE.md) · [Interactive dashboard](../pages/06_h03_low_volatility.py).

The deep dive distinguishes total volatility, a rolling beta to an equal-weighted universe proxy, and a one-factor residual-volatility proxy. It reports beta/size/industry/profitability/leverage neutralisation where point-in-time panels are supplied, quintile returns, a low-beta benchmark, and a costed long-only sleeve. These are diagnostics; the predeclared suite remains the confirmatory family. Synthetic results are calibration only.


## H04 — Value premium

**Primary signal:** raw book equity divided by contemporaneous market equity, using the latest accounting vintage publicly available by formation date t. Non-positive book equity is excluded. The target is the return from t to t+1; use unadjusted market prices and point-in-time shares for the denominator.

**Deep dive:** [H04 point-in-time value protocol](H04_VALUE_DEEP_DIVE.md) · [Interactive dashboard](../pages/07_h04_value.py).

Diagnostics include size, industry, profitability, investment, leverage, momentum and reversal neutralisation; B/M quintiles; Q5−Q1 returns; and a costed dollar-neutral value portfolio. The raw B/M rank IC is the primary test. Synthetic calibration is not empirical evidence.
