# A/B Test Analyzer & Sample Size Calculator

## Problem Statement

Experiment teams need a consistent way to estimate the participants required
before launching an A/B test and to evaluate results after data collection.
This project provides a modular statistics engine and a Streamlit interface
for those two steps.

## Project Structure

```text
.
├── app/
│   └── streamlit_app.py
├── notebooks/
│   ├── 01_day1_stats_refresh.ipynb
│   ├── 02_day2_experiment_design.ipynb
│   ├── day3_frequentist_analysis.ipynb
│   └── day4_bootstrap_bayesian_segments.ipynb
├── src/
│   ├── __init__.py
│   ├── bootstrap_bayesian.py
│   ├── data_quality.py
│   ├── frequentist.py
│   ├── power_analysis.py
│   ├── segments.py
│   └── stats_engine.py
├── tests/
│   ├── test_bootstrap_bayesian.py
│   ├── test_data_quality.py
│   ├── test_frequentist.py
│   ├── test_marketing_data_quality.py
│   ├── test_segments.py
│   └── test_power_analysis.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Datasets

Raw datasets are kept under `data/raw/` locally and excluded from version
control. The Day 3 analysis notebook expects `cookie_cats.csv` and
`marketing_AB.csv` in that directory. It reports row counts, missing values,
duplicate IDs, and assignment counts before analysis; it does not silently
impute or discard incomplete observations.

## How to Run

Use Python 3.9 or newer, create and activate a virtual environment, then install
the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app\streamlit_app.py
```

The Streamlit app provides two workflows:

- **Sample Size & Power Planner:** plan binary or continuous experiments with
  configurable alpha, power, traffic allocation, and optional daily traffic.
- **Result Analyzer:** enter binary outcome counts, continuous summary
  statistics, or upload a CSV of continuous observations. Review SRM, the
  relevant frequentist comparison, and optional bootstrap/Bayesian analyses
  with uncertainty intervals.

The statistics functions are available from `src.stats_engine` and
`src.power_analysis`. Frequentist functions are available from
`src.frequentist`:

- `two_proportion_test` compares binary conversion/retention rates with a
  pooled two-proportion z-test, Wilson rate intervals, a Newcombe interval for
  treatment-minus-control lift, and a delta-method relative-lift interval.
- `welch_t_test` compares independent numeric outcomes without assuming equal
  variances; mean-difference and relative-lift intervals are also returned.
- `chi_square_test` tests a categorical contingency table and reports Cramér's
  V and minimum expected cell count.
- `bootstrap_mean_comparison` returns seeded empirical-bootstrap draws and
  percentile intervals for variant means and their absolute/relative lift.
- `beta_binomial_analysis` samples independent Beta-Binomial posteriors for
  binary outcomes and reports posterior lift, `P(treatment > control)`, and
  expected loss for either decision.
- `bayesian_bootstrap_mean_comparison` estimates posterior distributions for
  means without assuming normally distributed observations.
- `binary_segment_analysis` reports segment-level conversion comparisons and
  Benjamini-Hochberg adjusted p-values for the tested segment family.

Run the full test suite with `python -m pytest`; focused frequentist checks can
be run with `python -m pytest tests/test_frequentist.py`.
Run `notebooks/day3_frequentist_analysis.ipynb` from top to bottom to analyze
both available datasets. Relative-lift intervals use a first-order
approximation and should be interpreted cautiously when the control rate or
mean is near zero.

Run `notebooks/day4_bootstrap_bayesian_segments.ipynb` to compare bootstrap,
frequentist, and Bayesian results for the Marketing A/B dataset. Its source file
does not document the planned PSA/control allocation, so SRM results are
conditional on any ratio supplied by the analyst. Segment findings by ad
exposure day are exploratory, and adjusted p-values cover only that selected
segment family; exposure-derived segments should not be interpreted as causal
subgroup effects.

The legacy `required_sample_size_per_variant` helper interprets MDE as an
**absolute** difference in conversion rates: `0.02` represents a
two-percentage-point lift. It assumes equal allocation, a two-sided test, and
independent variants. The Streamlit planner additionally supports custom
allocation.

The planner's conversion sample-size method and its comparison with an online
calculator are documented in
[docs/calculator_verification.md](docs/calculator_verification.md).
The app and its edge cases are smoke-tested as part of `python -m pytest`.

## Day 2: Experiment Design and Dataset 1

Dataset 1 is the [Cookie Cats mobile-game A/B test](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats). It compares the original level-30 gate (`gate_30`) with a level-40 gate (`gate_40`) and includes player ID, assignment, game rounds, and day-1/day-7 retention. Download `cookie_cats.csv` from Kaggle and save it as `data/raw/cookie_cats.csv`; the raw dataset is excluded from Git, and Kaggle's dataset terms apply.

Run the Day 2 notebook from the repository root with `jupyter notebook notebooks\02_day2_experiment_design.ipynb`. It calculates a sample-size plan before loading the outcomes, then checks required columns, missing values, duplicate player IDs, assignment labels, valid game-round counts, binary retention flags, and 50/50 sample-ratio mismatch (SRM). With the illustrative 44% baseline, 2-percentage-point MDE, 5% alpha, and 80% power, the plan is 9,712 players per variant (19,424 total). Replace these assumptions with an appropriate historical baseline and a product-relevant MDE before planning a real experiment.

An SRM p-value below 0.001 is a warning to investigate assignment and instrumentation. Cookie Cats does not contain pre-treatment covariates, so the audit does not claim covariate balance using post-assignment outcomes. Outcome analysis and decision recommendations are planned for later project days.

The audit was run against the public Cookie Cats CSV: 90,189 rows, 44,700 `gate_30` and 45,489 `gate_40` assignments, with no missing required fields, duplicate user IDs, invalid game-round counts, or invalid retention flags. The SRM chi-square test gives p = 0.00861. This is above the configured 0.001 alert threshold but below 0.05, so the threshold does not flag it while the difference still merits investigation before interpreting outcomes. The source CSV is not stored in this repository.

## Decision Memos

Record the decision made from each experiment, along with the primary metric,
analysis window, statistical evidence, practical impact, and follow-up action.
Keep decision notes with the experiment's source data so that conclusions can
be reviewed later.
