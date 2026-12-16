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
│   └── day3_frequentist_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── frequentist.py
│   ├── power_analysis.py
│   └── stats_engine.py
├── tests/
│   └── test_frequentist.py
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

The Streamlit page currently provides the two planned interface tabs. The
statistics functions are available from `src.stats_engine` and
`src.power_analysis`. Frequentist functions are available from
`src.frequentist`:

- `two_proportion_test` compares binary conversion/retention rates with a
  pooled two-proportion z-test, Wilson rate intervals, a Newcombe interval for
  treatment-minus-control lift, and a delta-method relative-lift interval.
- `welch_t_test` compares independent numeric outcomes without assuming equal
  variances; mean-difference and relative-lift intervals are also returned.
- `chi_square_test` tests a categorical contingency table and reports Cramér's
  V and minimum expected cell count.

Run the focused checks with `python -m pytest tests/test_frequentist.py`.
Run `notebooks/day3_frequentist_analysis.ipynb` from top to bottom to analyze
both available datasets. Relative-lift intervals use a first-order
approximation and should be interpreted cautiously when the control rate or
mean is near zero.

The sample-size helper interprets MDE as an **absolute** difference in
conversion rates: `0.02` represents a two-percentage-point lift. Its
calculation assumes equal allocation, a two-sided test, and independent
variants.

## Decision Memos

Record the decision made from each experiment, along with the primary metric,
analysis window, statistical evidence, practical impact, and follow-up action.
Keep decision notes with the experiment's source data so that conclusions can
be reviewed later.
