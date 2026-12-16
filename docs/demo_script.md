# 2–3 minute demo walkthrough

**Target length: 2:45.** Record the app in a browser and keep the
`docs/decision_memos.md` summary available for the analysis portion.

## 0:00–0:25 — Problem and overview

**On screen:** Show the README title and project layout, then open the live
app (or local app before deployment).

**Narration:** “ABTest Lab is a compact experimentation workflow. A positive
raw lift is not enough to ship: we also need sample planning, data-quality and
SRM checks, uncertainty intervals, and a practical decision threshold. The
project combines reusable Python analysis with a Streamlit planner and result
analyzer.”

## 0:25–1:15 — Dataset analysis and decisions

**On screen:** Show the two decision memo headings and highlight the primary
metric rows and the SRM notes.

**Narration:** “For Cookie Cats, the planned primary was day-1 retention. The
gate-40 variant was down 0.59 percentage points, with a 95% interval from
minus 1.24 to plus 0.06 and p equal to 0.074. Day-7 retention was down 0.82
points, with an interval excluding zero. The 50/50 SRM p-value was 0.0086, so
we recommend not shipping gate-40 and investigating assignment.

“For the Marketing A/B file, conversion was 2.55% for ads versus 1.79% for
PSA, a 0.77-point lift with a narrow interval and a strong posterior. But the
planned PSA allocation is missing, so SRM is unevaluable. Our recommendation
is to verify randomization and costs before a policy change. The weekday
segments are exploratory and multiplicity-adjusted only within those seven
tests.”

## 1:15–2:15 — Planner and Result Analyzer

**On screen:** In the Sample Size & Power Planner, enter a 20% baseline and a
5-point absolute MDE; show the required sample and curve. Then switch to the
Result Analyzer's binary example and point out SRM, the confidence interval,
bootstrap interval, and posterior probability. If time allows, switch to
continuous summary statistics.

**Narration:** “The planner supports binary or continuous outcomes, alpha,
power, custom allocation, and optional duration. For this example it shows
the sample requirement and how it changes with the minimum detectable effect.
The result analyzer reports the test and interval, not just a winner label.
Bootstrap and Bayesian summaries can be toggled on, and Bayesian output
includes the probability treatment is better and expected loss. These are
uncertainty summaries under their stated assumptions, not guarantees.”

## 2:15–2:45 — Limitations and wrap-up

**On screen:** Return to the limitations section in README and show the live
app URL or placeholder.

**Narration:** “The main limitations are missing Marketing assignment
specification, no business-defined practical threshold, and the risks of
peeking or exploratory slicing. The next steps are to publish the app, verify
the live deployment, and add experiment-specific decision thresholds. The
code, tests, reproducible notebooks, and full decision memos are linked in the
repository.”
