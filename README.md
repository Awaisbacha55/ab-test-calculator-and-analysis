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
├── src/
│   ├── __init__.py
│   ├── power_analysis.py
│   └── stats_engine.py
├── requirements.txt
└── README.md
```

## Datasets

No datasets or sample records are included. The analysis functions accept
experiment counts or observed samples from the caller, so real experiment data
can be supplied without relying on fabricated examples.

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
`src.power_analysis`.

The sample-size helper interprets MDE as an **absolute** difference in
conversion rates: `0.02` represents a two-percentage-point lift. Its
calculation assumes equal allocation, a two-sided test, and independent
variants.

## Decision Memos

Record the decision made from each experiment, along with the primary metric,
analysis window, statistical evidence, practical impact, and follow-up action.
Keep decision notes with the experiment's source data so that conclusions can
be reviewed later.
