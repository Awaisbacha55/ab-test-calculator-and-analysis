# ABTest Lab — Statistical Experimentation & Decision Engine

ABTest Lab is a learning project and reusable toolkit for planning and
interpreting A/B tests. It combines sample-size planning, experiment-quality
checks, statistical inference, exploratory segment analysis, and a Streamlit
calculator.

**Why it matters:** a raw lift alone cannot establish that a change caused an
improvement. Small samples create noisy estimates; a low p-value does not
measure business value; sample-ratio mismatch (SRM), missing data, peeking, and
multiple comparisons can undermine an otherwise convincing result. ABTest Lab
reports uncertainty and data-quality context alongside estimates so decisions
are not based on a point estimate alone.

## Live app and demo

- **Live app:** _Not deployed yet — paste the published Streamlit URL here._
- **Demo video:** _Not recorded yet — paste the Loom or YouTube URL here._

## Project layout

```text
.
├── streamlit_app.py             # Root entry point for local run and hosting
├── app/
│   └── streamlit_app.py          # Streamlit UI implementation
├── data/raw/                     # Local-only source CSVs; ignored by Git
├── notebooks/
│   ├── 01_day1_stats_refresh.ipynb
│   ├── 02_day2_experiment_design.ipynb
│   ├── day3_frequentist_analysis.ipynb
│   └── day4_bootstrap_bayesian_segments.ipynb
├── src/
│   ├── bootstrap_bayesian.py
│   ├── data_quality.py
│   ├── frequentist.py
│   ├── power_analysis.py
│   ├── segments.py
│   └── stats_engine.py
├── tests/
├── docs/
│   ├── calculator_verification.md
│   ├── decision_memos.md
│   ├── demo_script.md
│   └── deployment.md
├── requirements.txt
└── .gitignore
```

## Data sources

The raw datasets are not committed. Download them from their source pages,
observe the source dataset's terms, and place the CSVs at these paths:

1. **Cookie Cats mobile-game A/B test** — [Kaggle dataset
   page](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats).
   Save the file as `data/raw/cookie_cats.csv`. The experiment compares the
   `gate_30` and `gate_40` versions and includes day-1/day-7 retention and game
   rounds.
2. **Marketing A/B Testing** — [Kaggle dataset
   page](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing).
   Save the file as `data/raw/marketing_AB.csv`. The data contains `psa` and
   `ad` groups, conversion outcomes, ad exposures, and exposure timing.

The Day 3 and Day 4 notebooks require these local CSVs. The Streamlit calculator
does not: it accepts summary counts/statistics or a continuous-observation CSV
through its UI. Raw data and generated analysis outputs are excluded from Git
by `.gitignore`.

## Methodology and features

- **Planning:** two-sided sample-size calculations for binary outcomes using
  Cohen's h and for continuous outcomes using a common-SD Cohen's d model.
  Supports selected alpha, power, unequal traffic allocation, relative or
  absolute binary MDEs, and an optional duration estimate. A power/sample-size
  curve is displayed with the plan.
- **Data quality and SRM:** schema, missingness, duplicate-ID, assignment,
  binary-outcome, and range checks for the project datasets. SRM is only
  interpretable against the allocation specified by the experiment design;
  the Marketing A/B source does not document that ratio.
- **Frequentist analysis:** pooled two-proportion z-tests with Wilson
  per-variant intervals and Newcombe score intervals for rate differences;
  Welch's t-test for independent continuous outcomes; and Pearson chi-square
  tests for categorical distributions. Relative-lift intervals use a
  first-order delta method and can be unstable for small baselines.
- **Bootstrap:** seeded empirical resampling and percentile intervals for
  means, rates, and lift. Summary-only continuous inputs use a clearly labelled
  parametric Normal approximation.
- **Bayesian inference:** Beta-Binomial models for conversion rates and
  Bayesian bootstrap or Normal-Inverse-Gamma models for continuous outcomes.
  Reports posterior intervals, `P(treatment > control)`, and expected loss;
  results depend on the stated priors/model assumptions.
- **Segments:** binary segment comparisons include Benjamini-Hochberg adjusted
  p-values. Adjustment covers only the tested family; exploratory,
  exposure-derived groups do not establish causal subgroup effects.
- **Streamlit calculator:** a Sample Size & Power Planner and a Result Analyzer
  with SRM feedback, frequentist results, optional bootstrap/Bayesian analyses,
  and Plotly uncertainty charts.
- **Verification:** the binary planner is compared with Evan Miller's
  calculator in [docs/calculator_verification.md](docs/calculator_verification.md).
  Differences are documented rather than hidden.

## Decision memos and key findings

The recommendations below are based on the saved notebook outputs and local
CSV audits. They are illustrative learning memos, not production launch
approvals. No product-specific minimum practical effect, costs, or revenue
thresholds were supplied.

### Dataset 1 — Cookie Cats

**Recommendation: Do Not Ship `gate_40` based on these results.** Day-1
retention, the preselected planning metric, did not improve: `gate_40` was
0.59 percentage points lower than `gate_30` (95% Newcombe CI −1.24 to +0.06
pp; p = 0.074). The Beta(1,1) posterior gives about a 3.6% probability that
`gate_40` improves day-1 retention. Day-7 retention was also lower by 0.82 pp
(95% CI −1.33 to −0.31 pp; p = 0.0016), which is a cautionary secondary
finding.

The 90,189-row audit found no missing required fields, duplicate IDs, or
invalid outcomes. Under the assumed 50/50 allocation, SRM p = 0.00861: this is
above the notebook's 0.001 alert threshold, but low enough to investigate
before interpreting causal effects. The illustrative 44% baseline / 2 pp MDE
plan required 9,712 users per arm; the observed arms were larger, but that
planning assumption is not a business-defined success threshold.

### Dataset 2 — Marketing A/B

**Recommendation: Do Not Ship on this evidence alone; verify the experiment
design first.** The ad group converted at 2.555% versus 1.785% for PSA, an
observed lift of +0.769 pp (+43.1% relative; 95% Newcombe CI +0.587 to +0.936
pp; p = 1.7 × 10⁻¹³). With a Beta(1,1) prior, the posterior lift interval is
about +0.589 to +0.937 pp, and all 30,000 posterior draws favored ads. This is
strong evidence of an association in this file, but the expected PSA/control
allocation is undocumented, so SRM is unevaluable and causal interpretation
is not yet justified.

Secondary mean ad exposure was essentially unchanged (+0.062 ads; 95% Welch
CI −0.497 to +0.622; p = 0.827). Five of seven exploratory `most ads day`
segments had BH-adjusted p < 0.05, but these exposure-derived slices are not
causal subgroup evidence. See [docs/decision_memos.md](docs/decision_memos.md)
for full metric tables, uncertainty, limitations, and follow-up actions.

## Run locally

From the repository root, use Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run streamlit_app.py
```

If the Python launcher is unavailable, create the environment with the
Python 3.12 executable selected on your machine, then run the same `pip`,
test, and Streamlit commands. The root entry point delegates to
`app/streamlit_app.py`; keep commands at the repository root so imports from
`src/` resolve.

To run the dataset analyses, download both CSVs to `data/raw/`, then execute
the Day 3 and Day 4 notebooks from the repository root. They write generated
tables and figures under ignored `outputs/` folders.

## Deploy to Streamlit Community Cloud

The repository is prepared for [Streamlit Community
Cloud](https://share.streamlit.io/), but no live app has been published yet.
The entry point is the root `streamlit_app.py`; dependencies are declared in
the root `requirements.txt`. Follow [docs/deployment.md](docs/deployment.md)
to publish it. The public dataset CSVs are not needed to run the app.

## Limitations and next steps

- Confirm randomization, allocation, instrumentation, and analysis windows
  before using any dataset result as a causal estimate. The Marketing A/B file
  does not specify its planned allocation.
- Define the primary metric, minimum practically important effect, stopping
  rule, and multiplicity plan before an experiment starts. These analyses do
  not implement sequential-testing corrections; repeated peeking can inflate
  false-positive rates.
- Interpret retention and exposure-derived segment findings as exploratory
  where applicable. BH adjustment covers only the selected seven-day segment
  family in the notebook, not all outcomes or all possible slices.
- Highly skewed outcomes can make mean-based t-tests sensitive to tails.
  Bootstrap/Bayesian results also rely on their stated sampling assumptions.
- Relative lifts can be unstable for small control rates; inspect absolute
  effects and intervals as well.
- Add experiment-specific cost/benefit thresholds, assignment metadata,
  pre-treatment covariates, and a decision log before operational use.
- After deployment and recording, replace both placeholders above with the
  live app and demo links.

## Demo walkthrough

Use the timed narration and on-screen actions in
[docs/demo_script.md](docs/demo_script.md) for a 2–3 minute project demo.
