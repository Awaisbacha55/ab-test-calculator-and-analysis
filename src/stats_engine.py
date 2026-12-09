"""Statistical methods for analyzing A/B experiments."""

from typing import Optional, TypedDict

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chisquare, norm


class SRMResult(TypedDict):
    """Chi-square sample ratio mismatch test results."""

    chi2_statistic: float
    p_value: float
    control_expected: float
    treatment_expected: float


class TwoProportionResult(TypedDict):
    """Frequentist comparison of two independent conversion proportions."""

    rate_a: float
    rate_b: float
    absolute_lift: float
    relative_lift: Optional[float]
    z_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float


class BootstrapCIResult(TypedDict):
    """Bootstrap estimate and percentile confidence interval for mean B - A."""

    difference_estimate: float
    ci_lower: float
    ci_upper: float


class BayesianABResult(TypedDict):
    """Posterior comparison and expected conversion-rate losses."""

    probability_b_beats_a: float
    expected_loss_a: float
    expected_loss_b: float


def _validate_binomial_counts(conversions: int, total: int, label: str) -> None:
    """Validate a conversion count and its corresponding sample size."""
    if not isinstance(conversions, (int, np.integer)) or isinstance(
        conversions, (bool, np.bool_)
    ):
        raise ValueError(f"{label} conversions must be an integer.")
    if not isinstance(total, (int, np.integer)) or isinstance(total, (bool, np.bool_)):
        raise ValueError(f"{label} sample size must be an integer.")
    if total <= 0:
        raise ValueError(f"{label} sample size must be greater than zero.")
    if conversions < 0 or conversions > total:
        raise ValueError(f"{label} conversions must be between zero and sample size.")


def _validate_alpha(alpha: float) -> None:
    """Validate a significance level used for confidence intervals."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")


def check_srm(
    control_count: int,
    treatment_count: int,
    expected_ratio: float = 0.5,
) -> SRMResult:
    """Check sample ratio mismatch with a chi-square goodness-of-fit test.

    Args:
        control_count: Number of participants assigned to control.
        treatment_count: Number of participants assigned to treatment.
        expected_ratio: Expected fraction assigned to control, from zero to one.

    Returns:
        The chi-square statistic, p-value, and expected counts for both variants.
    """
    for label, count in (
        ("control_count", control_count),
        ("treatment_count", treatment_count),
    ):
        if not isinstance(count, (int, np.integer)) or isinstance(
            count, (bool, np.bool_)
        ):
            raise ValueError(f"{label} must be an integer.")
    if control_count < 0 or treatment_count < 0:
        raise ValueError("Variant counts cannot be negative.")
    if control_count + treatment_count == 0:
        raise ValueError("At least one participant is required.")
    if not 0.0 < expected_ratio < 1.0:
        raise ValueError("expected_ratio must be between zero and one.")

    total = control_count + treatment_count
    expected = [total * expected_ratio, total * (1.0 - expected_ratio)]
    statistic, p_value = chisquare(
        f_obs=[control_count, treatment_count],
        f_exp=expected,
    )
    return {
        "chi2_statistic": float(statistic),
        "p_value": float(p_value),
        "control_expected": float(expected[0]),
        "treatment_expected": float(expected[1]),
    }


def two_proportion_ztest_analysis(
    conv_a: int,
    n_a: int,
    conv_b: int,
    n_b: int,
    alpha: float = 0.05,
) -> TwoProportionResult:
    """Compare two conversion rates with a pooled two-proportion z-test.

    The confidence interval is an unpooled Wald interval for rate B minus
    rate A, using confidence level ``1 - alpha``. Relative lift is ``None``
    when rate A is zero because that ratio is undefined.

    Args:
        conv_a: Conversions observed in variant A.
        n_a: Participants observed in variant A.
        conv_b: Conversions observed in variant B.
        n_b: Participants observed in variant B.
        alpha: Two-sided significance level and confidence-interval complement.

    Returns:
        Rates, lifts, z-statistic, two-sided p-value, and interval bounds.
    """
    _validate_binomial_counts(conv_a, n_a, "Variant A")
    _validate_binomial_counts(conv_b, n_b, "Variant B")
    _validate_alpha(alpha)

    rate_a = conv_a / n_a
    rate_b = conv_b / n_b
    absolute_lift = rate_b - rate_a
    relative_lift = absolute_lift / rate_a if rate_a > 0 else None

    pooled_rate = (conv_a + conv_b) / (n_a + n_b)
    pooled_se = np.sqrt(pooled_rate * (1.0 - pooled_rate) * (1.0 / n_a + 1.0 / n_b))
    if pooled_se == 0.0:
        z_statistic = 0.0
        p_value = 1.0
    else:
        z_statistic = absolute_lift / pooled_se
        p_value = 2.0 * norm.sf(abs(z_statistic))

    unpooled_se = np.sqrt(
        rate_a * (1.0 - rate_a) / n_a + rate_b * (1.0 - rate_b) / n_b
    )
    critical_value = norm.ppf(1.0 - alpha / 2.0)
    return {
        "rate_a": float(rate_a),
        "rate_b": float(rate_b),
        "absolute_lift": float(absolute_lift),
        "relative_lift": (
            float(relative_lift) if relative_lift is not None else None
        ),
        "z_statistic": float(z_statistic),
        "p_value": float(p_value),
        "ci_lower": float(absolute_lift - critical_value * unpooled_se),
        "ci_upper": float(absolute_lift + critical_value * unpooled_se),
    }


def bootstrap_diff_ci(
    sample_a: ArrayLike,
    sample_b: ArrayLike,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCIResult:
    """Estimate the mean difference (B - A) and percentile bootstrap interval.

    Resampling is with replacement and vectorized in bounded batches to avoid
    allocating an unnecessarily large bootstrap-by-observation matrix.

    Args:
        sample_a: Numeric observations from variant A.
        sample_b: Numeric observations from variant B.
        n_boot: Number of bootstrap resamples.
        alpha: Two-sided interval significance level.
        seed: Seed for reproducible NumPy resampling.

    Returns:
        The observed mean difference and percentile confidence-interval bounds.
    """
    _validate_alpha(alpha)
    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, bool):
        raise ValueError("n_boot must be a positive integer.")
    if n_boot <= 0:
        raise ValueError("n_boot must be a positive integer.")

    values_a = np.asarray(sample_a, dtype=float)
    values_b = np.asarray(sample_b, dtype=float)
    if values_a.ndim != 1 or values_b.ndim != 1:
        raise ValueError("Each sample must be one-dimensional.")
    if values_a.size == 0 or values_b.size == 0:
        raise ValueError("Each sample must contain at least one observation.")
    if not np.all(np.isfinite(values_a)) or not np.all(np.isfinite(values_b)):
        raise ValueError("Samples must contain only finite numeric observations.")

    rng = np.random.default_rng(seed)
    bootstrap_differences = np.empty(n_boot, dtype=float)
    batch_size = min(n_boot, 512)
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        batch_count = stop - start
        indices_a = rng.integers(0, values_a.size, size=(batch_count, values_a.size))
        indices_b = rng.integers(0, values_b.size, size=(batch_count, values_b.size))
        bootstrap_differences[start:stop] = (
            values_b[indices_b].mean(axis=1) - values_a[indices_a].mean(axis=1)
        )

    lower, upper = np.quantile(
        bootstrap_differences,
        [alpha / 2.0, 1.0 - alpha / 2.0],
    )
    return {
        "difference_estimate": float(values_b.mean() - values_a.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
    }


def bayesian_ab_test(
    conv_a: int,
    n_a: int,
    conv_b: int,
    n_b: int,
    n_samples: int = 50000,
    seed: int = 42,
) -> BayesianABResult:
    """Compare conversion rates using independent Beta-Binomial posteriors.

    A uniform Beta(1, 1) prior is used for each variant. Expected loss for a
    variant is the posterior mean of the positive rate advantage of the other
    variant, measured in absolute conversion-rate points.

    Args:
        conv_a: Conversions observed in variant A.
        n_a: Participants observed in variant A.
        conv_b: Conversions observed in variant B.
        n_b: Participants observed in variant B.
        n_samples: Number of posterior draws.
        seed: Seed for reproducible posterior simulation.

    Returns:
        Probability B's rate exceeds A's, plus expected losses for choosing A
        or B.
    """
    _validate_binomial_counts(conv_a, n_a, "Variant A")
    _validate_binomial_counts(conv_b, n_b, "Variant B")
    if not isinstance(n_samples, (int, np.integer)) or isinstance(n_samples, bool):
        raise ValueError("n_samples must be a positive integer.")
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")

    rng = np.random.default_rng(seed)
    draws_a = rng.beta(conv_a + 1, n_a - conv_a + 1, size=n_samples)
    draws_b = rng.beta(conv_b + 1, n_b - conv_b + 1, size=n_samples)
    differences = draws_b - draws_a
    return {
        "probability_b_beats_a": float(np.mean(differences > 0.0)),
        "expected_loss_a": float(np.mean(np.maximum(differences, 0.0))),
        "expected_loss_b": float(np.mean(np.maximum(-differences, 0.0))),
    }
