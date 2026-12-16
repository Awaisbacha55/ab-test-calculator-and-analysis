"""Streamlit experiment calculator for planning and analyzing A/B tests."""

import math
import sys
from pathlib import Path
from typing import Optional, Tuple

_REPOSITORY_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, _REPOSITORY_ROOT)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.bootstrap_bayesian import (
    NormalInverseGammaPrior,
    bayesian_bootstrap_mean_comparison,
    beta_binomial_analysis,
    bootstrap_mean_comparison,
    bootstrap_proportion_comparison,
    normal_bootstrap_mean_comparison,
    normal_inverse_gamma_analysis_from_summary,
)
from src.frequentist import (
    WelchTResult,
    welch_t_test,
    welch_t_test_from_summary,
    two_proportion_test,
)
from src.power_analysis import (
    SampleSizePlan,
    plan_continuous_sample_size,
    plan_proportion_sample_size,
)
from src.stats_engine import check_srm


def _format_interval(lower: Optional[float], upper: Optional[float]) -> str:
    if lower is None or upper is None:
        return "Undefined"
    return f"[{lower:.4g}, {upper:.4g}]"


def _render_sample_size_result(
    plan: SampleSizePlan,
    control_fraction: float,
    daily_traffic: int,
) -> None:
    control_col, treatment_col, total_col = st.columns(3)
    control_col.metric("Required control", f"{plan.control_n:,}")
    treatment_col.metric("Required treatment", f"{plan.treatment_n:,}")
    total_col.metric("Total required", f"{plan.total_n:,}")
    st.caption(
        f"Planned split: {control_fraction:.0%} control / "
        f"{1.0 - control_fraction:.0%} treatment. "
        "Numbers are rounded up to whole participants."
    )
    if daily_traffic > 0:
        duration_days = math.ceil(plan.total_n / daily_traffic)
        st.info(
            f"At {daily_traffic:,} eligible visitors per day across both arms: "
            f"about {duration_days:,} days ({duration_days / 7.0:.1f} weeks)."
        )


def _render_sample_size_curve(
    x_values: np.ndarray,
    control_sizes: list[int],
    treatment_sizes: list[int],
    x_title: str,
) -> None:
    figure = go.Figure()
    figure.add_scatter(
        x=x_values,
        y=control_sizes,
        mode="lines+markers",
        name="Control",
    )
    figure.add_scatter(
        x=x_values,
        y=treatment_sizes,
        mode="lines+markers",
        name="Treatment",
    )
    figure.add_scatter(
        x=x_values,
        y=np.asarray(control_sizes) + np.asarray(treatment_sizes),
        mode="lines+markers",
        name="Total",
    )
    figure.update_layout(
        title="Required sample size by minimum detectable effect",
        xaxis_title=x_title,
        yaxis_title="Required participants",
        legend_title="Variant",
    )
    st.plotly_chart(figure, width="stretch")


def _render_planner() -> None:
    st.header("Sample Size & Power Planner")
    metric_type = st.radio(
        "Metric type",
        ("Binary conversion / retention", "Continuous mean"),
        horizontal=True,
        key="planner_metric_type",
    )
    alpha = st.slider(
        "Significance level (alpha)",
        min_value=0.01,
        max_value=0.10,
        value=0.05,
        step=0.01,
        key="planner_alpha",
    )
    target_power = st.slider(
        "Target power (1 - beta)",
        min_value=0.60,
        max_value=0.95,
        value=0.80,
        step=0.05,
        key="planner_power",
    )
    control_percent = st.slider(
        "Share of traffic assigned to control",
        min_value=5,
        max_value=95,
        value=50,
        step=5,
        format="%d%%",
        key="planner_control_fraction",
    )
    control_fraction = control_percent / 100.0
    daily_traffic = st.number_input(
        "Eligible visitors available per day across both variants (0 = omit)",
        min_value=0,
        value=0,
        step=100,
        key="planner_daily_traffic",
    )

    if metric_type == "Binary conversion / retention":
        baseline_percent = st.number_input(
            "Baseline conversion / retention rate (%)",
            min_value=0.01,
            max_value=99.99,
            value=10.0,
            step=0.5,
            key="planner_baseline_rate",
        )
        mde_type = st.radio(
            "MDE interpretation",
            ("Absolute percentage points", "Relative percent lift"),
            horizontal=True,
            key="planner_mde_type",
        )
        mde_value = st.number_input(
            "Minimum detectable effect",
            min_value=0.01,
            value=1.0,
            step=0.25,
            help="For example, enter 1 for a 1 percentage-point absolute change or a 1% relative change.",
            key="planner_binary_mde",
        )
        direction = st.selectbox(
            "Direction of the planned effect",
            ("Increase", "Decrease"),
            key="planner_binary_direction",
        )

        baseline_rate = baseline_percent / 100.0
        absolute_mde = (
            mde_value / 100.0
            if mde_type == "Absolute percentage points"
            else baseline_rate * mde_value / 100.0
        )
        treatment_rate = (
            baseline_rate + absolute_mde
            if direction == "Increase"
            else baseline_rate - absolute_mde
        )
        with st.expander("Planning method"):
            st.write(
                "Two-sided NormalIndPower with statsmodels Cohen's h "
                "(arcsine effect size), independent variants, and the selected "
                "allocation ratio. This differs slightly from some calculators "
                "that use a pooled-variance normal approximation."
            )
        try:
            plan = plan_proportion_sample_size(
                baseline_rate=baseline_rate,
                treatment_rate=treatment_rate,
                alpha=alpha,
                power=target_power,
                control_fraction=control_fraction,
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        _render_sample_size_result(plan, control_fraction, daily_traffic)
        available_delta = (
            1.0 - baseline_rate if direction == "Increase" else baseline_rate
        ) * 0.95
        max_mde_display = (
            available_delta * 100.0
            if mde_type == "Absolute percentage points"
            else available_delta / baseline_rate * 100.0
        )
        low = max(0.01, min(mde_value * 0.25, max_mde_display))
        high = min(max(mde_value * 2.0, mde_value + 0.25), max_mde_display)
        mde_grid = (
            np.asarray([mde_value])
            if high <= low
            else np.linspace(low, high, 20)
        )
        control_sizes = []
        treatment_sizes = []
        valid_mde_values = []
        for value in mde_grid:
            delta = (
                value / 100.0
                if mde_type == "Absolute percentage points"
                else baseline_rate * value / 100.0
            )
            target_rate = (
                baseline_rate + delta
                if direction == "Increase"
                else baseline_rate - delta
            )
            if 0.0 < target_rate < 1.0:
                curve_plan = plan_proportion_sample_size(
                    baseline_rate,
                    target_rate,
                    alpha=alpha,
                    power=target_power,
                    control_fraction=control_fraction,
                )
                valid_mde_values.append(float(value))
                control_sizes.append(curve_plan.control_n)
                treatment_sizes.append(curve_plan.treatment_n)
        _render_sample_size_curve(
            np.asarray(valid_mde_values),
            control_sizes,
            treatment_sizes,
            f"MDE ({'pp' if mde_type == 'Absolute percentage points' else '%'})",
        )
        return

    baseline_mean = st.number_input(
        "Baseline metric mean",
        value=10.0,
        step=1.0,
        key="planner_baseline_mean",
    )
    standard_deviation = st.number_input(
        "Assumed common standard deviation",
        min_value=0.0001,
        value=5.0,
        step=0.5,
        key="planner_standard_deviation",
    )
    mean_mde = st.number_input(
        "Absolute MDE in metric units",
        min_value=0.0001,
        value=1.0,
        step=0.25,
        key="planner_continuous_mde",
    )
    st.caption(
        "The continuous planner uses a two-sided independent-samples t-test "
        "power calculation with a common SD. The baseline mean is contextual; "
        "the required effect is the absolute MDE."
    )
    try:
        plan = plan_continuous_sample_size(
            mean_difference=mean_mde,
            standard_deviation=standard_deviation,
            alpha=alpha,
            power=target_power,
            control_fraction=control_fraction,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    _render_sample_size_result(plan, control_fraction, daily_traffic)
    mde_grid = np.linspace(max(mean_mde * 0.25, 0.0001), mean_mde * 2.0, 20)
    curve_plans = [
        plan_continuous_sample_size(
            mean_difference=float(value),
            standard_deviation=standard_deviation,
            alpha=alpha,
            power=target_power,
            control_fraction=control_fraction,
        )
        for value in mde_grid
    ]
    _render_sample_size_curve(
        mde_grid,
        [sample.control_n for sample in curve_plans],
        [sample.treatment_n for sample in curve_plans],
        "Absolute MDE (metric units)",
    )
    st.caption(f"Baseline mean entered: {baseline_mean:g}")


def _render_srm(control_n: int, treatment_n: int, expected_control_fraction: float) -> None:
    srm = check_srm(
        control_count=control_n,
        treatment_count=treatment_n,
        expected_ratio=expected_control_fraction,
    )
    expected_control = (control_n + treatment_n) * expected_control_fraction
    expected_treatment = control_n + treatment_n - expected_control
    if srm["p_value"] < 0.001:
        st.error(
            f"SRM warning: chi-square p={srm['p_value']:.4g} under the configured "
            f"{expected_control_fraction:.0%}/{1.0 - expected_control_fraction:.0%} "
            "control/treatment allocation. Investigate assignment and logging."
        )
    else:
        st.success(
            f"No SRM flag at the 0.001 threshold (p={srm['p_value']:.4g}) "
            "under the configured allocation."
        )
    st.caption(
        f"Observed counts: {control_n:,} / {treatment_n:,}; expected counts: "
        f"{expected_control:,.1f} / {expected_treatment:,.1f}. "
        "This check is only valid if the planned allocation entered above is correct."
    )


def _render_binary_results(
    control_successes: int,
    control_n: int,
    treatment_successes: int,
    treatment_n: int,
    alpha: float,
    expected_control_fraction: float,
    compute_bootstrap: bool,
    n_resamples: int,
    compute_bayesian: bool,
    prior: Tuple[float, float],
    n_draws: int,
    seed: int,
) -> None:
    try:
        result = two_proportion_test(
            control_successes,
            control_n,
            treatment_successes,
            treatment_n,
            alpha=alpha,
        )
        _render_srm(control_n, treatment_n, expected_control_fraction)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.subheader("Frequentist result")
    metrics = st.columns(4)
    metrics[0].metric("Control rate", f"{result.control_rate:.3%}")
    metrics[1].metric("Treatment rate", f"{result.treatment_rate:.3%}")
    metrics[2].metric("Absolute lift", f"{result.absolute_lift:+.3%}")
    relative_text = (
        "Undefined"
        if result.relative_lift is None
        else f"{result.relative_lift:+.1%}"
    )
    metrics[3].metric("Relative lift", relative_text)
    st.write(
        f"Pooled two-proportion z-test: z={result.z_statistic:.3f}, "
        f"two-sided p={result.p_value:.5g}; "
        f"{1.0 - alpha:.0%} Newcombe CI for absolute lift "
        f"{_format_interval(result.ci_lower, result.ci_upper)}."
    )
    if result.p_value < alpha:
        st.info(
            "The result is statistically significant at the selected alpha. "
            "Assess the effect size, confidence interval, experiment quality, "
            "and pre-defined practical threshold before making a product decision."
        )
    else:
        st.info(
            "The data do not provide evidence of a difference at the selected "
            "alpha. This does not establish that the variants are equivalent."
        )

    bootstrap_result = None
    if compute_bootstrap:
        bootstrap_result = bootstrap_proportion_comparison(
            control_successes,
            control_n,
            treatment_successes,
            treatment_n,
            n_resamples=n_resamples,
            alpha=alpha,
            seed=seed,
        )
        st.write(
            f"Seeded empirical bootstrap ({n_resamples:,} resamples) absolute "
            f"lift CI: {_format_interval(bootstrap_result.absolute_lift_ci_lower, bootstrap_result.absolute_lift_ci_upper)}; "
            f"relative lift CI: {_format_interval(bootstrap_result.relative_lift_ci_lower, bootstrap_result.relative_lift_ci_upper)}."
        )

    bayesian_result = None
    if compute_bayesian:
        bayesian_result = beta_binomial_analysis(
            control_successes,
            control_n,
            treatment_successes,
            treatment_n,
            prior=prior,
            n_draws=n_draws,
            alpha=alpha,
            seed=seed,
        )
        st.write(
            f"Beta-Binomial posterior (Beta{prior} prior): "
            f"P(treatment > control)={bayesian_result.probability_treatment_better:.3%}; "
            f"lift credible interval "
            f"{_format_interval(bayesian_result.absolute_lift_ci_lower, bayesian_result.absolute_lift_ci_upper)}. "
            f"Expected loss choosing control="
            f"{bayesian_result.expected_loss_control:.4%}; choosing treatment="
            f"{bayesian_result.expected_loss_treatment:.4%}."
        )

    rate_figure = go.Figure()
    rate_figure.add_bar(
        x=["Control", "Treatment"],
        y=[result.control_rate, result.treatment_rate],
        error_y={
            "type": "data",
            "symmetric": False,
            "array": [
                result.control_rate_ci_upper - result.control_rate,
                result.treatment_rate_ci_upper - result.treatment_rate,
            ],
            "arrayminus": [
                result.control_rate - result.control_rate_ci_lower,
                result.treatment_rate - result.treatment_rate_ci_lower,
            ],
        },
    )
    rate_figure.update_layout(
        title="Observed conversion rates with Wilson intervals",
        yaxis_title="Conversion rate",
        yaxis_tickformat=".1%",
    )
    st.plotly_chart(rate_figure, width="stretch")

    method_names = ["Frequentist"]
    lift_values = [result.absolute_lift]
    lift_lowers = [result.ci_lower]
    lift_uppers = [result.ci_upper]
    if bootstrap_result is not None:
        method_names.append("Bootstrap")
        lift_values.append(bootstrap_result.absolute_lift)
        lift_lowers.append(bootstrap_result.absolute_lift_ci_lower)
        lift_uppers.append(bootstrap_result.absolute_lift_ci_upper)
    if bayesian_result is not None:
        method_names.append("Bayesian")
        lift_values.append(bayesian_result.absolute_lift_posterior_mean)
        lift_lowers.append(bayesian_result.absolute_lift_ci_lower)
        lift_uppers.append(bayesian_result.absolute_lift_ci_upper)
    lift_figure = go.Figure()
    lift_figure.add_scatter(
        x=method_names,
        y=lift_values,
        mode="markers",
        error_y={
            "type": "data",
            "symmetric": False,
            "array": np.asarray(lift_uppers) - np.asarray(lift_values),
            "arrayminus": np.asarray(lift_values) - np.asarray(lift_lowers),
        },
    )
    lift_figure.add_hline(y=0.0, line_dash="dash", line_color="gray")
    lift_figure.update_layout(
        title="Treatment minus control lift and uncertainty",
        yaxis_title="Absolute lift",
    )
    st.plotly_chart(lift_figure, width="stretch")
    if bayesian_result is not None:
        posterior_figure = go.Figure()
        posterior_figure.add_histogram(
            x=bayesian_result.absolute_lift_draws,
            histnorm="probability density",
            nbinsx=50,
            name="Posterior lift",
        )
        posterior_figure.add_vline(
            x=0.0, line_dash="dash", line_color="gray"
        )
        posterior_figure.update_layout(
            title="Posterior distribution of conversion-rate lift",
            xaxis_title="Treatment minus control",
            yaxis_title="Density",
        )
        st.plotly_chart(posterior_figure, width="stretch")


def _render_continuous_result(
    result: WelchTResult,
    control_values: Optional[np.ndarray],
    treatment_values: Optional[np.ndarray],
    alpha: float,
    compute_bootstrap: bool,
    n_resamples: int,
    compute_bayesian: bool,
    n_draws: int,
    seed: int,
    expected_control_fraction: float,
) -> None:
    try:
        _render_srm(result.control_n, result.treatment_n, expected_control_fraction)
    except ValueError as exc:
        st.error(str(exc))
        return

    metrics = st.columns(4)
    metrics[0].metric("Control mean", f"{result.control_mean:.5g}")
    metrics[1].metric("Treatment mean", f"{result.treatment_mean:.5g}")
    metrics[2].metric("Mean difference", f"{result.absolute_lift:+.5g}")
    relative_text = (
        "Undefined"
        if result.relative_lift is None
        else f"{result.relative_lift:+.2%}"
    )
    metrics[3].metric("Relative lift", relative_text)
    st.write(
        f"Welch's t-test: t={result.t_statistic:.3f}, "
        f"df={result.degrees_of_freedom:.1f}, p={result.p_value:.5g}; "
        f"{1.0 - alpha:.0%} CI for mean difference "
        f"{_format_interval(result.ci_lower, result.ci_upper)}."
    )
    st.caption(
        "A p-value does not quantify the probability that a variant is better. "
        "Review the interval, practical threshold, distribution shape, and "
        "whether the selected allocation matches the experiment plan."
    )

    bootstrap_result = None
    if compute_bootstrap:
        if control_values is not None and treatment_values is not None:
            bootstrap_result = bootstrap_mean_comparison(
                control_values,
                treatment_values,
                n_resamples=n_resamples,
                alpha=alpha,
                seed=seed,
            )
            bootstrap_label = "Empirical"
        else:
            bootstrap_result = normal_bootstrap_mean_comparison(
                result.control_n,
                result.control_mean,
                result.control_std,
                result.treatment_n,
                result.treatment_mean,
                result.treatment_std,
                n_resamples=n_resamples,
                alpha=alpha,
                seed=seed,
            )
            bootstrap_label = "Parametric Normal"
        st.write(
            f"{bootstrap_label} bootstrap mean-difference CI: "
            f"{_format_interval(bootstrap_result.absolute_lift_ci_lower, bootstrap_result.absolute_lift_ci_upper)}. "
            + (
                "This is an empirical row bootstrap."
                if control_values is not None
                else "This uses a Normal model for the sampling distribution because only summary statistics were supplied."
            )
        )

    bayesian_result = None
    if compute_bayesian:
        if control_values is not None and treatment_values is not None:
            bayesian_result = bayesian_bootstrap_mean_comparison(
                control_values,
                treatment_values,
                n_draws=n_draws,
                alpha=alpha,
                seed=seed,
            )
            bayes_label = "Bayesian bootstrap"
        else:
            prior = NormalInverseGammaPrior()
            bayesian_result = normal_inverse_gamma_analysis_from_summary(
                result.control_n,
                result.control_mean,
                result.control_std,
                result.treatment_n,
                result.treatment_mean,
                result.treatment_std,
                prior=prior,
                n_draws=n_draws,
                alpha=alpha,
                seed=seed,
            )
            bayes_label = "Normal-Inverse-Gamma model"
        st.write(
            f"{bayes_label}: P(treatment mean > control mean)="
            f"{bayesian_result.probability_treatment_better:.3%}; "
            f"95% credible interval for difference "
            f"{_format_interval(bayesian_result.absolute_lift_ci_lower, bayesian_result.absolute_lift_ci_upper)}; "
            f"expected loss choosing control="
            f"{bayesian_result.expected_loss_control:.5g}, choosing treatment="
            f"{bayesian_result.expected_loss_treatment:.5g}."
        )
        if control_values is None:
            st.caption(
                "Summary-statistic Bayesian model: independent Normal-Inverse-Gamma "
                "posteriors with prior (mu0=0, kappa0=0.001, alpha0=2, beta0=1). "
                "Prior scale is in metric units; review it for your use case."
            )

    variant_figure = go.Figure()
    variant_figure.add_scatter(
        x=["Control", "Treatment"],
        y=[result.control_mean, result.treatment_mean],
        mode="markers",
        error_y={
            "type": "data",
            "symmetric": False,
            "array": [
                result.control_mean_ci_upper - result.control_mean,
                result.treatment_mean_ci_upper - result.treatment_mean,
            ],
            "arrayminus": [
                result.control_mean - result.control_mean_ci_lower,
                result.treatment_mean - result.treatment_mean_ci_lower,
            ],
        },
    )
    variant_figure.update_layout(
        title="Variant means with 95% confidence intervals",
        yaxis_title="Metric mean",
    )
    st.plotly_chart(variant_figure, width="stretch")

    method_names = ["Welch"]
    lifts = [result.absolute_lift]
    lower_bounds = [result.ci_lower]
    upper_bounds = [result.ci_upper]
    if bootstrap_result is not None:
        method_names.append("Bootstrap")
        lifts.append(bootstrap_result.absolute_lift)
        lower_bounds.append(bootstrap_result.absolute_lift_ci_lower)
        upper_bounds.append(bootstrap_result.absolute_lift_ci_upper)
    if bayesian_result is not None:
        method_names.append("Bayesian")
        lifts.append(bayesian_result.absolute_lift_posterior_mean)
        lower_bounds.append(bayesian_result.absolute_lift_ci_lower)
        upper_bounds.append(bayesian_result.absolute_lift_ci_upper)
    lift_figure = go.Figure()
    lift_figure.add_scatter(
        x=method_names,
        y=lifts,
        mode="markers",
        error_y={
            "type": "data",
            "symmetric": False,
            "array": np.asarray(upper_bounds) - np.asarray(lifts),
            "arrayminus": np.asarray(lifts) - np.asarray(lower_bounds),
        },
    )
    lift_figure.add_hline(y=0.0, line_dash="dash", line_color="gray")
    lift_figure.update_layout(
        title="Treatment minus control mean difference",
        yaxis_title="Mean difference",
    )
    st.plotly_chart(lift_figure, width="stretch")
    if bayesian_result is not None:
        posterior_figure = go.Figure()
        posterior_figure.add_histogram(
            x=bayesian_result.absolute_lift_draws,
            histnorm="probability density",
            nbinsx=50,
            name="Posterior lift",
        )
        posterior_figure.add_vline(
            x=0.0, line_dash="dash", line_color="gray"
        )
        posterior_figure.update_layout(
            title="Posterior distribution of mean difference",
            xaxis_title="Treatment minus control",
            yaxis_title="Density",
        )
        st.plotly_chart(posterior_figure, width="stretch")


def _render_continuous_analyzer(
    alpha: float,
    expected_control_fraction: float,
    compute_bootstrap: bool,
    n_resamples: int,
    compute_bayesian: bool,
    n_draws: int,
    seed: int,
) -> None:
    input_mode = st.radio(
        "Continuous data input",
        ("Summary statistics", "Raw observations CSV"),
        horizontal=True,
        key="continuous_input_mode",
    )
    if input_mode == "Summary statistics":
        left, right = st.columns(2)
        with left:
            control_n = st.number_input(
                "Control sample size",
                min_value=2,
                value=100,
                step=10,
                key="continuous_control_n",
            )
            control_mean = st.number_input(
                "Control mean", value=10.0, step=0.5, key="continuous_control_mean"
            )
            control_std = st.number_input(
                "Control sample SD",
                min_value=0.0,
                value=2.0,
                step=0.25,
                key="continuous_control_std",
            )
        with right:
            treatment_n = st.number_input(
                "Treatment sample size",
                min_value=2,
                value=100,
                step=10,
                key="continuous_treatment_n",
            )
            treatment_mean = st.number_input(
                "Treatment mean",
                value=10.5,
                step=0.5,
                key="continuous_treatment_mean",
            )
            treatment_std = st.number_input(
                "Treatment sample SD",
                min_value=0.0,
                value=2.0,
                step=0.25,
                key="continuous_treatment_std",
            )
        try:
            result = welch_t_test_from_summary(
                int(control_n),
                control_mean,
                control_std,
                int(treatment_n),
                treatment_mean,
                treatment_std,
                alpha=alpha,
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        _render_continuous_result(
            result,
            control_values=None,
            treatment_values=None,
            alpha=alpha,
            compute_bootstrap=compute_bootstrap,
            n_resamples=n_resamples,
            compute_bayesian=compute_bayesian,
            n_draws=n_draws,
            seed=seed,
            expected_control_fraction=expected_control_fraction,
        )
        return

    uploaded_file = st.file_uploader(
        "CSV with one row per experimental unit",
        type=["csv"],
        key="continuous_csv_upload",
    )
    if uploaded_file is None:
        st.info(
            "Upload a CSV with a variant column and a numeric metric column. "
            "Missing selected values are rejected rather than silently removed."
        )
        return
    try:
        frame = pd.read_csv(uploaded_file)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return
    if frame.empty:
        st.error("The uploaded CSV contains no observations.")
        return
    columns = frame.columns.tolist()
    numeric_columns = frame.select_dtypes(include=np.number).columns.tolist()
    if len(columns) < 2 or not numeric_columns:
        st.error("The CSV must include a variant column and a numeric metric column.")
        return

    left, right = st.columns(2)
    with left:
        variant_column = st.selectbox(
            "Variant column", columns, key="uploaded_variant_column"
        )
    with right:
        metric_column = st.selectbox(
            "Numeric metric column",
            numeric_columns,
            key="uploaded_metric_column",
        )
    variant_values = frame[variant_column].dropna().unique().tolist()
    variant_values.sort(key=str)
    if len(variant_values) < 2:
        st.error("The selected variant column must contain at least two groups.")
        return
    left, right = st.columns(2)
    with left:
        control_value = st.selectbox(
            "Control label", variant_values, key="uploaded_control_label"
        )
    treatment_options = [value for value in variant_values if value != control_value]
    with right:
        treatment_value = st.selectbox(
            "Treatment label",
            treatment_options,
            key="uploaded_treatment_label",
        )
    selected = frame.loc[
        frame[variant_column].isin((control_value, treatment_value)),
        [variant_column, metric_column],
    ]
    if selected.isna().any().any():
        st.error("Selected CSV rows contain missing variants or metric values.")
        return
    metric_values = pd.to_numeric(selected[metric_column], errors="coerce")
    if not np.all(np.isfinite(metric_values.to_numpy(dtype=float))):
        st.error("The selected metric must contain only finite numeric values.")
        return
    excluded = len(frame) - len(selected)
    if excluded:
        st.warning(
            f"{excluded:,} rows outside the selected control/treatment groups "
            "are excluded from this comparison."
        )
    control_values = selected.loc[
        selected[variant_column] == control_value, metric_column
    ].to_numpy(dtype=float)
    treatment_values = selected.loc[
        selected[variant_column] == treatment_value, metric_column
    ].to_numpy(dtype=float)
    try:
        result = welch_t_test(
            control_values,
            treatment_values,
            alpha=alpha,
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    _render_continuous_result(
        result,
        control_values=control_values,
        treatment_values=treatment_values,
        alpha=alpha,
        compute_bootstrap=compute_bootstrap,
        n_resamples=n_resamples,
        compute_bayesian=compute_bayesian,
        n_draws=n_draws,
        seed=seed,
        expected_control_fraction=expected_control_fraction,
    )


def _render_analyzer() -> None:
    st.header("Experiment Result Analyzer")
    metric_type = st.radio(
        "Metric type",
        ("Binary conversion", "Continuous mean"),
        horizontal=True,
        key="analyzer_metric_type",
    )
    alpha = st.slider(
        "Significance level (alpha)",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
        key="analyzer_alpha",
    )
    expected_control_percent = st.slider(
        "Expected control allocation (for SRM)",
        min_value=1,
        max_value=99,
        value=50,
        step=1,
        format="%d%%",
        key="analyzer_control_fraction",
    )
    expected_control_fraction = expected_control_percent / 100.0
    compute_bootstrap = st.checkbox(
        "Calculate bootstrap interval",
        value=True,
        key="analyzer_compute_bootstrap",
    )
    n_resamples = st.slider(
        "Bootstrap resamples",
        min_value=500,
        max_value=10_000,
        value=2_000,
        step=500,
        key="analyzer_bootstrap_resamples",
        disabled=not compute_bootstrap,
    )
    compute_bayesian = st.checkbox(
        "Calculate Bayesian result",
        value=True,
        key="analyzer_compute_bayesian",
    )
    n_draws = st.slider(
        "Posterior draws",
        min_value=1_000,
        max_value=50_000,
        value=10_000,
        step=1_000,
        key="analyzer_posterior_draws",
        disabled=not compute_bayesian,
    )
    seed = st.number_input(
        "Random seed",
        min_value=0,
        value=42,
        step=1,
        key="analyzer_seed",
    )

    if metric_type == "Binary conversion":
        input_mode = st.selectbox(
            "Binary input",
            ("Enter counts", "Illustrative preset"),
            key="binary_input_mode",
        )
        if input_mode == "Illustrative preset":
            control_n, control_successes = 1_000, 100
            treatment_n, treatment_successes = 1_000, 110
            st.caption(
                "Illustrative balanced example only: 100/1,000 vs. 110/1,000. "
                "Use your observed counts for a real experiment."
            )
        else:
            left, right = st.columns(2)
            with left:
                control_n = st.number_input(
                    "Control visitors / trials",
                    min_value=1,
                    value=1_000,
                    step=100,
                    key="binary_control_n",
                )
                control_successes = st.number_input(
                    "Control conversions / events",
                    min_value=0,
                    value=100,
                    step=1,
                    key="binary_control_successes",
                )
            with right:
                treatment_n = st.number_input(
                    "Treatment visitors / trials",
                    min_value=1,
                    value=1_000,
                    step=100,
                    key="binary_treatment_n",
                )
                treatment_successes = st.number_input(
                    "Treatment conversions / events",
                    min_value=0,
                    value=110,
                    step=1,
                    key="binary_treatment_successes",
                )
        prior_label = st.selectbox(
            "Beta prior for each variant",
            ("Uniform Beta(1, 1)", "Jeffreys Beta(0.5, 0.5)"),
            key="binary_beta_prior",
        )
        prior = (1.0, 1.0) if prior_label.startswith("Uniform") else (0.5, 0.5)
        _render_binary_results(
            int(control_successes),
            int(control_n),
            int(treatment_successes),
            int(treatment_n),
            alpha,
            expected_control_fraction,
            compute_bootstrap,
            int(n_resamples),
            compute_bayesian,
            prior,
            int(n_draws),
            int(seed),
        )
        return

    _render_continuous_analyzer(
        alpha=alpha,
        expected_control_fraction=expected_control_fraction,
        compute_bootstrap=compute_bootstrap,
        n_resamples=int(n_resamples),
        compute_bayesian=compute_bayesian,
        n_draws=int(n_draws),
        seed=int(seed),
    )


def main() -> None:
    """Render the planning and result-analysis workflows."""
    st.set_page_config(
        page_title="A/B Test Experiment Calculator",
        page_icon="📊",
        layout="wide",
    )
    st.title("A/B Test Experiment Calculator")
    st.write(
        "Plan a test before launch, then assess observed results with "
        "uncertainty—not a p-value alone."
    )
    planner_tab, analyzer_tab = st.tabs(
        ["Sample Size & Power Planner", "Result Analyzer"]
    )
    with planner_tab:
        _render_planner()
    with analyzer_tab:
        _render_analyzer()


if __name__ == "__main__":
    main()
