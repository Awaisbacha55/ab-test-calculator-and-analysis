# Sample-size calculator verification

The binary planner was compared with [Evan Miller's A/B test sample-size
calculator](https://www.evanmiller.org/ab-testing/sample-size.html), using its
default two-sided settings:

| Input / output | Evan Miller | This app |
| --- | ---: | ---: |
| Baseline conversion rate | 20% | 20% |
| Absolute minimum detectable effect | 5 percentage points | 5 percentage points |
| Significance level | 0.05 | 0.05 |
| Power | 0.80 | 0.80 |
| Allocation | 50% / 50% | 50% / 50% |
| Required participants per variant | 1,030 | 1,092 |

This app's result is 62 participants per arm (about 6.02%) higher than the
online calculator's displayed result. This is a methodology difference, not
just rounding: the app uses statsmodels `NormalIndPower` with Cohen's h
(arcsine-transformed proportions), while Evan Miller's calculator uses a
pooled-variance normal approximation. The online calculator rounds its
unrounded result to the nearest whole participant; this app rounds required
sample sizes up to whole participants. Consequently, the results should not be
expected to match exactly.

The comparison checks the planner's inputs, direction, and order of magnitude.
It is not a claim that either approximation is universally preferable. For a
real experiment, confirm that the chosen test, allocation, baseline, power,
and minimum practical effect match the analysis plan.
