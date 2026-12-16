# Decision memos

These are retrospective learning memos based on the datasets and analysis
workflow in this repository. They are not production approvals. No
product-specific minimum practical effect, cost, revenue threshold, or complete
experiment protocol was supplied.

## 1. Cookie Cats: `gate_30` vs. `gate_40`

**Decision: Do Not Ship `gate_40` based on the current evidence.**

### Experiment context and quality

- **Control / treatment:** `gate_30` / `gate_40`.
- **Preselected primary metric:** day-1 retention (`retention_1`), following
  the Day 2 design notebook.
- **Analysis population:** 90,189 players; 44,700 control and 45,489
  treatment.
- **Quality audit:** no missing required values, duplicate player IDs,
  unexpected versions, invalid game-round counts, or invalid retention flags.
- **SRM:** using the assumed 50/50 allocation, chi-square p = 0.00861. This
  does not cross the configured 0.001 alert threshold, but is below 0.05 and
  warrants checking assignment and instrumentation before relying on causal
  interpretation. Cookie Cats has no pre-treatment covariates for balance
  checks.
- **Planning context:** an illustrative 44% baseline, 2 percentage-point
  absolute MDE, alpha 0.05, and 80% target power required 9,712 participants
  per arm. Both observed arms exceeded that count. These were planning
  assumptions, not a pre-registered business threshold or observed-effect
  post-hoc power claim.

### Outcome evidence

Frequentist intervals are 95% Newcombe intervals for rate differences and
Welch intervals for means. Bayesian binary summaries use independent
Beta(1,1) priors and 100,000 seeded posterior draws. The continuous Bayesian
summary uses the Bayesian bootstrap with 10,000 draws.

| Metric | `gate_30` | `gate_40` | Absolute lift (B − A) and 95% interval | Frequentist result | Bayesian summary |
| --- | ---: | ---: | --- | --- | --- |
| **Day-1 retention (primary)** | 20,034 / 44,700 (44.82%) | 20,119 / 45,489 (44.23%) | −0.591 pp [−1.239, +0.058] pp | z = −1.784; p = 0.0744 | Posterior lift −0.591 pp [−1.241, +0.055] pp; P(`gate_40` > `gate_30`) = 3.65% |
| Day-7 retention | 8,502 / 44,700 (19.02%) | 8,279 / 45,489 (18.20%) | −0.820 pp [−1.328, −0.312] pp | z = −3.164; p = 0.00155 | Posterior lift −0.819 pp [−1.328, −0.311] pp; P(`gate_40` > `gate_30`) = 0.081% |
| Game rounds (mean, exploratory) | 52.456 | 51.299 | −1.157 rounds [−3.720, +1.405] | Welch t = −0.885; p = 0.376 | Bayesian-bootstrap lift −1.157 [−4.394, +0.823]; P(`gate_40` > `gate_30`) = 16.53% |

The exploratory joint day-1/day-7 retention profile differed by assignment
(Pearson chi-square = 10.82, 3 df, p = 0.0127; Cramér's V = 0.011). The effect
size is small, and this result is not a substitute for the preselected primary
metric. Multiple outcomes were examined without a family-wide adjustment.
Game rounds are highly skewed and the mean comparison is sensitive to their
tail.

### Rationale and next actions

The primary result does not show improvement, its 95% interval includes zero,
and the posterior probability of better day-1 retention is low. The
statistically significant day-7 decline adds a potential downside. The
planning MDE of 2 pp was illustrative; absence of significance does not prove
equivalence, and no practical threshold was provided.

1. Keep `gate_30` as the default rather than shipping `gate_40` from this
   analysis.
2. Investigate the 50/50 SRM p-value against assignment logs before using the
   dataset to make a causal claim.
3. If the product team still wants to test `gate_40`, define the primary
   retention window, business MDE, sample plan, guardrails, and stopping rule
   in advance; re-run with verified randomization.
4. Monitor day-1/day-7 retention and game rounds as secondary guardrails in a
   properly designed follow-up. Do not select a winning metric after seeing
   results.

## 2. Marketing A/B: PSA vs. advertising

**Decision: Do Not Ship an ad-policy change on this file alone; first verify
the assignment design and allocation.**

### Experiment context and quality

- **Control / treatment:** `psa` / `ad`.
- **Primary metric:** conversion (`converted`); **secondary metric:**
  `total ads` per user.
- **Analysis population:** 588,101 users; 23,524 PSA and 564,577 ad
  assignments (about 4.0% PSA).
- **Quality audit:** no missing required values, duplicate user IDs,
  unexpected groups, invalid conversions, invalid ad counts, invalid weekdays,
  or invalid hours.
- **SRM:** unevaluable because the source file does not state the planned
  PSA/control allocation. A 50/50 or 95/5 assumption would flag the observed
  counts, but neither assumption is verified. The observed 4% share must not
  be used as its own target ratio.
- **Planning context:** no prespecified alpha/power/MDE/assignment-ratio plan
  is documented. The large sample gives precise observed differences, but
  does not establish that assignment or exposure was randomized correctly.

### Outcome evidence

The frequentist conversion test is a pooled two-proportion z-test with a
Newcombe 95% interval. The conversion posterior uses independent Beta(1,1)
priors and 30,000 seeded draws; the secondary mean posterior is a Bayesian
bootstrap with 10,000 draws.

| Metric | PSA control | Ad treatment | Absolute lift (B − A) and 95% interval | Frequentist result | Bayesian summary |
| --- | ---: | ---: | --- | --- | --- |
| **Conversion (primary)** | 420 / 23,524 (1.785%) | 14,423 / 564,577 (2.555%) | +0.769 pp [+0.587, +0.936] pp | z = 7.370; p = 1.71 × 10⁻¹³; relative lift +43.1% | Posterior lift +0.765 pp [+0.589, +0.937] pp; all 30,000 draws favored ads (Monte Carlo estimate 1.000) |
| Total ads per user (secondary mean) | 24.761 (median 12) | 24.823 (median 13) | +0.062 ads [−0.497, +0.622] | Welch t = 0.218; p = 0.827 | Bayesian-bootstrap lift +0.063 [−0.516, +0.611]; P(ad mean > PSA mean) = 59.63% |

The empirical bootstrap 95% interval for conversion lift was +0.594 to
+0.941 pp. The 95% interval for the secondary `total ads` mean difference
crosses zero under Welch, empirical bootstrap, and Bayesian bootstrap methods.

Five of seven exploratory `most ads day` segments had Benjamini-Hochberg
adjusted p-values below 0.05. Adjustment covers only those seven tests.
Exposure timing is post-assignment behavior, so slicing by it may induce
selection/collider bias; these results do not show that ads work better for a
causal weekday subgroup.

### Rationale and next actions

The conversion difference is large relative to its standard error and
consistent across frequentist, bootstrap, and Bayesian summaries. However, the
allocation protocol is undocumented, SRM cannot be judged, no practical
threshold or ad-cost/revenue measure is available, and the exposed-group
counts are highly imbalanced. The result is a strong association, not yet a
verified causal business case.

1. Do not change ad policy solely on this analysis.
2. Retrieve the original experiment specification, randomization code,
   intended PSA holdout fraction, assignment logs, and exposure definitions.
3. If design and instrumentation are verified, evaluate the conversion lift
   against a predeclared business threshold and include spend, revenue, and
   downstream quality guardrails. The existing sample is large; extending it
   solely to obtain a smaller p-value is not the next step.
4. Treat `most ads day` slices as exploratory only. If weekday treatment
   heterogeneity is important, test it prospectively using pre-treatment
   strata and a predeclared multiplicity plan.

## Reproducibility notes

The frequentist tables and segment outputs are generated by
`notebooks/day3_frequentist_analysis.ipynb` and
`notebooks/day4_bootstrap_bayesian_segments.ipynb`. Cookie Cats Bayesian
binary summaries above were recomputed from its local CSV using the existing
`beta_binomial_analysis` helper (Beta(1,1), 100,000 draws, seed 20261216).
The game-rounds Bayesian bootstrap used 10,000 draws and seed 20261218.
Marketing Bayesian/bootstrap settings follow the Day 4 notebook (seed
20261216, 30,000 Beta-Binomial draws and 10,000 Bayesian-bootstrap draws).
Posterior probabilities are Monte Carlo estimates; intervals are rounded for
readability.
