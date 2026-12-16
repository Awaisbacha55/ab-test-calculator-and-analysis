"""Frequentist tests and effect estimates for two-variant experiments."""

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chi2_contingency, norm, t
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportions_ztest,
)

Alternative = Literal["two-sided", "larger", "smaller"]


@dataclass(frozen=True)
class ProportionResult:
    """Two-proportion test, Wilson rate intervals, and lift intervals."""

    control_conversions: int
    control_total: int
    treatment_conversions: int
    treatment_total: int
    control_rate: float
    treatment_rate: float
    control_rate_ci_lower: float
    control_rate_ci_upper: float
    treatment_rate_ci_lower: float
    treatment_rate_ci_upper: float
    absolute_lift: float
    relative_lift: Optional[float]
    relative_lift_ci_lower: Optional[float]
    relative_lift_ci_upper: Optional[float]
    z_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    alternative: Alternative


@dataclass(frozen=True)
class WelchTResult:
    """Welch's independent-samples t-test and mean/lift intervals."""

    control_n: int
    treatment_n: int
    control_mean: float
    treatment_mean: float
    control_std: float
    treatment_std: float
    control_mean_ci_lower: float
    control_mean_ci_upper: float
    treatment_mean_ci_lower: float
    treatment_mean_ci_upper: float
    absolute_lift: float
    relative_lift: Optional[float]
    relative_lift_ci_lower: Optional[float]
    relative_lift_ci_upper: Optional[float]
    t_statistic: float
    degrees_of_freedom: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    alternative: Alternative


@dataclass(frozen=True)
class ChiSquareResult:
    """Pearson chi-square test of independence and Cramér's V effect size."""

    observed_counts: Tuple[Tuple[int, ...], ...]
    expected_counts: Tuple[Tuple[float, ...], ...]
    chi2_statistic: float
    degrees_of_freedom: int
    p_value: float
    cramers_v: float
    minimum_expected_count: float


def _validate_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")


def _validate_alternative(alternative: str) -> None:
    if alternative not in ("two-sided", "larger", "smaller"):
        raise ValueError(
            "alternative must be 'two-sided', 'larger', or 'smaller'."
        )


def _validate_counts(conversions: int, total: int, label: str) -> None:
    for value, name in ((conversions, "conversions"), (total, "total")):
        if not isinstance(value, (int, np.integer)) or isinstance(
            value, (bool, np.bool_)
        ):
            raise ValueError(f"{label} {name} must be an integer.")
    if total <= 0:
        raise ValueError(f"{label} total must be greater than zero.")
    if conversions < 0 or conversions > total:
        raise ValueError(
            f"{label} conversions must be between zero and total."
        )


def two_proportion_test(
    control_conversions: int,
    control_total: int,
    treatment_conversions: int,
    treatment_total: int,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> ProportionResult:
    """Compare independent conversion rates and estimate treatment lift.

    The z-test uses the pooled standard error. Per-variant rate intervals are
    Wilson score intervals; the treatment-minus-control interval uses Newcombe's
    method from the two Wilson intervals. Relative-lift intervals use the delta
    method and can be unstable when the observed control rate is small. A zero
    control rate makes relative lift undefined, so its estimate and interval
    are ``None``.
    """
    _validate_counts(control_conversions, control_total, "Control")
    _validate_counts(treatment_conversions, treatment_total, "Treatment")
    _validate_alpha(alpha)
    _validate_alternative(alternative)

    control_rate = control_conversions / control_total
    treatment_rate = treatment_conversions / treatment_total
    absolute_lift = treatment_rate - control_rate

    control_ci = proportion_confint(
        control_conversions, control_total, alpha=alpha, method="wilson"
    )
    treatment_ci = proportion_confint(
        treatment_conversions, treatment_total, alpha=alpha, method="wilson"
    )
    ci_lower, ci_upper = confint_proportions_2indep(
        treatment_conversions,
        treatment_total,
        control_conversions,
        control_total,
        method="newcombe",
        compare="diff",
        alpha=alpha,
    )

    if control_rate == 0.0:
        relative_lift = None
        relative_ci_lower = None
        relative_ci_upper = None
    else:
        relative_lift = absolute_lift / control_rate
        variance_control = control_rate * (1.0 - control_rate) / control_total
        variance_treatment = (
            treatment_rate * (1.0 - treatment_rate) / treatment_total
        )
        relative_se = np.sqrt(
            (treatment_rate / control_rate**2) ** 2 * variance_control
            + (1.0 / control_rate) ** 2 * variance_treatment
        )
        relative_critical = norm.ppf(1.0 - alpha / 2.0)
        relative_ci_lower = relative_lift - relative_critical * relative_se
        relative_ci_upper = relative_lift + relative_critical * relative_se

    pooled_rate = (control_conversions + treatment_conversions) / (
        control_total + treatment_total
    )
    pooled_se = np.sqrt(
        pooled_rate
        * (1.0 - pooled_rate)
        * (1.0 / control_total + 1.0 / treatment_total)
    )
    if pooled_se == 0.0:
        z_statistic = 0.0
        p_value = 1.0
    else:
        z_statistic, p_value = proportions_ztest(
            count=[treatment_conversions, control_conversions],
            nobs=[treatment_total, control_total],
            alternative=alternative,
        )

    return ProportionResult(
        control_conversions=control_conversions,
        control_total=control_total,
        treatment_conversions=treatment_conversions,
        treatment_total=treatment_total,
        control_rate=float(control_rate),
        treatment_rate=float(treatment_rate),
        control_rate_ci_lower=float(control_ci[0]),
        control_rate_ci_upper=float(control_ci[1]),
        treatment_rate_ci_lower=float(treatment_ci[0]),
        treatment_rate_ci_upper=float(treatment_ci[1]),
        absolute_lift=float(absolute_lift),
        relative_lift=(
            float(relative_lift) if relative_lift is not None else None
        ),
        relative_lift_ci_lower=(
            float(relative_ci_lower)
            if relative_ci_lower is not None
            else None
        ),
        relative_lift_ci_upper=(
            float(relative_ci_upper)
            if relative_ci_upper is not None
            else None
        ),
        z_statistic=float(z_statistic),
        p_value=float(p_value),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        alpha=alpha,
        alternative=alternative,
    )


def _validate_sample(sample: ArrayLike, label: str) -> np.ndarray:
    values = np.asarray(sample, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"{label} sample must be one-dimensional.")
    if values.size < 2:
        raise ValueError(f"{label} sample must contain at least two values.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} sample must contain only finite values.")
    return values


def _mean_interval(
    mean: float, standard_error: float, degrees_of_freedom: float, alpha: float
) -> Tuple[float, float]:
    critical = t.ppf(1.0 - alpha / 2.0, degrees_of_freedom)
    return (
        float(mean - critical * standard_error),
        float(mean + critical * standard_error),
    )


def welch_t_test(
    control_sample: ArrayLike,
    treatment_sample: ArrayLike,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> WelchTResult:
    """Compare independent numeric samples using Welch's t-test.

    The treatment-minus-control mean interval uses Welch-Satterthwaite degrees
    of freedom. Per-variant intervals are standard t intervals. Relative-lift
    intervals use a first-order delta-method approximation, which may be
    misleading when the control mean is near zero.
    """
    _validate_alpha(alpha)
    _validate_alternative(alternative)
    control = _validate_sample(control_sample, "Control")
    treatment = _validate_sample(treatment_sample, "Treatment")

    return welch_t_test_from_summary(
        control_n=int(control.size),
        control_mean=float(np.mean(control)),
        control_std=float(np.std(control, ddof=1)),
        treatment_n=int(treatment.size),
        treatment_mean=float(np.mean(treatment)),
        treatment_std=float(np.std(treatment, ddof=1)),
        alpha=alpha,
        alternative=alternative,
    )


def welch_t_test_from_summary(
    control_n: int,
    control_mean: float,
    control_std: float,
    treatment_n: int,
    treatment_mean: float,
    treatment_std: float,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> WelchTResult:
    """Run Welch's t-test from per-variant sample sizes, means, and SDs."""
    _validate_alpha(alpha)
    _validate_alternative(alternative)
    for sample_size, label in (
        (control_n, "Control"),
        (treatment_n, "Treatment"),
    ):
        if not isinstance(sample_size, (int, np.integer)) or isinstance(
            sample_size, (bool, np.bool_)
        ):
            raise ValueError(f"{label} sample size must be an integer.")
        if sample_size < 2:
            raise ValueError(f"{label} sample size must be at least two.")
    for value, label in (
        (control_mean, "Control mean"),
        (treatment_mean, "Treatment mean"),
        (control_std, "Control standard deviation"),
        (treatment_std, "Treatment standard deviation"),
    ):
        if not np.isfinite(value):
            raise ValueError(f"{label} must be finite.")
    if control_std < 0.0 or treatment_std < 0.0:
        raise ValueError("Standard deviations cannot be negative.")

    control_mean = float(control_mean)
    treatment_mean = float(treatment_mean)
    control_variance = float(control_std**2)
    treatment_variance = float(treatment_std**2)
    control_se = np.sqrt(control_variance / control_n)
    treatment_se = np.sqrt(treatment_variance / treatment_n)
    standard_error = float(np.sqrt(control_se**2 + treatment_se**2))
    difference = treatment_mean - control_mean

    term_control = control_se**2
    term_treatment = treatment_se**2
    denominator = (
        term_control**2 / (control_n - 1)
        + term_treatment**2 / (treatment_n - 1)
    )
    if denominator == 0.0:
        degrees_of_freedom = float("inf")
    else:
        degrees_of_freedom = float(
            (term_control + term_treatment) ** 2 / denominator
        )

    if standard_error == 0.0:
        statistic = 0.0 if difference == 0.0 else float(np.sign(difference) * np.inf)
        if difference == 0.0 or alternative == "two-sided":
            p_value = 1.0 if difference == 0.0 else 0.0
        elif alternative == "larger":
            p_value = 0.0 if difference > 0.0 else 1.0
        else:
            p_value = 0.0 if difference < 0.0 else 1.0
    else:
        statistic = difference / standard_error
        if alternative == "two-sided":
            p_value = 2.0 * t.sf(abs(statistic), degrees_of_freedom)
        elif alternative == "larger":
            p_value = t.sf(statistic, degrees_of_freedom)
        else:
            p_value = t.cdf(statistic, degrees_of_freedom)

    critical = (
        norm.ppf(1.0 - alpha / 2.0)
        if np.isinf(degrees_of_freedom)
        else t.ppf(1.0 - alpha / 2.0, degrees_of_freedom)
    )
    ci_lower = difference - critical * standard_error
    ci_upper = difference + critical * standard_error
    control_ci = _mean_interval(
        control_mean, control_se, control_n - 1, alpha
    )
    treatment_ci = _mean_interval(
        treatment_mean, treatment_se, treatment_n - 1, alpha
    )

    if control_mean == 0.0:
        relative_lift = None
        relative_ci_lower = None
        relative_ci_upper = None
    else:
        relative_lift = difference / control_mean
        relative_se = np.sqrt(
            (treatment_mean / control_mean**2) ** 2 * control_se**2
            + (1.0 / control_mean) ** 2 * treatment_se**2
        )
        relative_critical = norm.ppf(1.0 - alpha / 2.0)
        relative_ci_lower = relative_lift - relative_critical * relative_se
        relative_ci_upper = relative_lift + relative_critical * relative_se

    return WelchTResult(
        control_n=control_n,
        treatment_n=treatment_n,
        control_mean=control_mean,
        treatment_mean=treatment_mean,
        control_std=float(control_std),
        treatment_std=float(treatment_std),
        control_mean_ci_lower=control_ci[0],
        control_mean_ci_upper=control_ci[1],
        treatment_mean_ci_lower=treatment_ci[0],
        treatment_mean_ci_upper=treatment_ci[1],
        absolute_lift=float(difference),
        relative_lift=(
            float(relative_lift) if relative_lift is not None else None
        ),
        relative_lift_ci_lower=(
            float(relative_ci_lower)
            if relative_ci_lower is not None
            else None
        ),
        relative_lift_ci_upper=(
            float(relative_ci_upper)
            if relative_ci_upper is not None
            else None
        ),
        t_statistic=float(statistic),
        degrees_of_freedom=degrees_of_freedom,
        p_value=float(p_value),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        alpha=alpha,
        alternative=alternative,
    )


def chi_square_test(contingency_table: ArrayLike) -> ChiSquareResult:
    """Test independence for a table of nonnegative categorical counts.

    Pearson's chi-square statistic is used without Yates' continuity correction.
    Use mutually exclusive categories and inspect the returned minimum expected
    count when assessing the large-sample approximation.
    """
    raw_table = np.asarray(contingency_table)
    if raw_table.dtype.kind == "b":
        raise ValueError("Contingency counts must be nonnegative integers.")
    table = np.asarray(contingency_table, dtype=float)
    if table.ndim != 2 or min(table.shape) < 2:
        raise ValueError("Contingency table must have at least two rows and columns.")
    if not np.all(np.isfinite(table)):
        raise ValueError("Contingency counts must be finite.")
    if np.any(table < 0.0) or not np.all(table == np.floor(table)):
        raise ValueError("Contingency counts must be nonnegative integers.")
    if np.any(table.sum(axis=0) == 0.0) or np.any(table.sum(axis=1) == 0.0):
        raise ValueError("Every row and column must have a positive total.")

    statistic, p_value, degrees_of_freedom, expected = chi2_contingency(
        table, correction=False
    )
    total = float(table.sum())
    cramers_v = np.sqrt(
        statistic / (total * min(table.shape[0] - 1, table.shape[1] - 1))
    )
    return ChiSquareResult(
        observed_counts=tuple(
            tuple(int(value) for value in row) for row in table
        ),
        expected_counts=tuple(
            tuple(float(value) for value in row) for row in expected
        ),
        chi2_statistic=float(statistic),
        degrees_of_freedom=int(degrees_of_freedom),
        p_value=float(p_value),
        cramers_v=float(cramers_v),
        minimum_expected_count=float(np.min(expected)),
    )
