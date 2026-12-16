"""Sample-size calculations for two-variant A/B experiments."""

import math
from dataclasses import dataclass

from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize


@dataclass(frozen=True)
class SampleSizePlan:
    """Whole-number sample allocation for a two-variant test."""

    control_n: int
    treatment_n: int
    total_n: int
    control_fraction: float
    effect_size: float


def _validate_plan_inputs(
    alpha: float,
    power: float,
    control_fraction: float,
) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")
    if not 0.0 < power < 1.0:
        raise ValueError("power must be between zero and one.")
    if not 0.0 < control_fraction < 1.0:
        raise ValueError("control_fraction must be between zero and one.")


def _allocation_from_effect_size(
    effect_size: float,
    alpha: float,
    power: float,
    control_fraction: float,
    power_model: NormalIndPower,
) -> SampleSizePlan:
    ratio = (1.0 - control_fraction) / control_fraction
    control_size = power_model.solve_power(
        effect_size=effect_size,
        nobs1=None,
        alpha=alpha,
        power=power,
        ratio=ratio,
        alternative="two-sided",
    )
    control_n = math.ceil(control_size)
    treatment_n = math.ceil(control_n * ratio)
    return SampleSizePlan(
        control_n=control_n,
        treatment_n=treatment_n,
        total_n=control_n + treatment_n,
        control_fraction=control_fraction,
        effect_size=float(effect_size),
    )


def plan_proportion_sample_size(
    baseline_rate: float,
    treatment_rate: float,
    alpha: float = 0.05,
    power: float = 0.80,
    control_fraction: float = 0.5,
) -> SampleSizePlan:
    """Plan a two-sided two-proportion test for an arbitrary allocation split.

    ``control_fraction`` is the planned share of all participants assigned to
    control. The treatment/control sample-size ratio is passed to
    ``NormalIndPower``. This implementation uses statsmodels' Cohen's h
    (arcsine) effect size, not Evan Miller's pooled-variance approximation.
    """
    _validate_plan_inputs(alpha, power, control_fraction)
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError("baseline_rate must be strictly between zero and one.")
    if not 0.0 < treatment_rate < 1.0:
        raise ValueError("treatment_rate must be strictly between zero and one.")
    if baseline_rate == treatment_rate:
        raise ValueError("treatment_rate must differ from baseline_rate.")

    effect_size = proportion_effectsize(baseline_rate, treatment_rate)
    return _allocation_from_effect_size(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        control_fraction=control_fraction,
        power_model=NormalIndPower(),
    )


def plan_continuous_sample_size(
    mean_difference: float,
    standard_deviation: float,
    alpha: float = 0.05,
    power: float = 0.80,
    control_fraction: float = 0.5,
) -> SampleSizePlan:
    """Plan a two-sided independent-samples t-test with common SD.

    ``mean_difference`` is an absolute MDE in the metric's units.
    ``standard_deviation`` is the assumed common within-variant standard
    deviation. The power calculation uses Cohen's d and statsmodels'
    ``TTestIndPower``.
    """
    _validate_plan_inputs(alpha, power, control_fraction)
    if not math.isfinite(mean_difference) or mean_difference == 0.0:
        raise ValueError("mean_difference must be finite and nonzero.")
    if not math.isfinite(standard_deviation) or standard_deviation <= 0.0:
        raise ValueError("standard_deviation must be finite and greater than zero.")

    effect_size = abs(mean_difference) / standard_deviation
    ratio = (1.0 - control_fraction) / control_fraction
    control_size = TTestIndPower().solve_power(
        effect_size=effect_size,
        nobs1=None,
        alpha=alpha,
        power=power,
        ratio=ratio,
        alternative="two-sided",
    )
    control_n = math.ceil(control_size)
    treatment_n = math.ceil(control_n * ratio)
    return SampleSizePlan(
        control_n=control_n,
        treatment_n=treatment_n,
        total_n=control_n + treatment_n,
        control_fraction=control_fraction,
        effect_size=float(effect_size),
    )


def required_sample_size_per_variant(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Calculate equal sample size per variant for a two-proportion test.

    ``mde`` is an absolute difference in conversion-rate units (for example,
    0.02 means a two-percentage-point increase), not a relative percentage.
    The calculation assumes a two-sided test and equal-sized variants.

    Args:
        baseline_rate: Expected control conversion rate, strictly between zero
            and one.
        mde: Positive absolute change from the baseline rate.
        alpha: Two-sided significance level.
        power: Desired statistical power.

    Returns:
        The required whole-number sample size for each variant.
    """
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError("baseline_rate must be strictly between zero and one.")
    if mde <= 0.0 or not 0.0 < baseline_rate + mde < 1.0:
        raise ValueError("mde must be positive and keep the treatment rate below one.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")
    if not 0.0 < power < 1.0:
        raise ValueError("power must be between zero and one.")

    treatment_rate = baseline_rate + mde
    effect_size = proportion_effectsize(baseline_rate, treatment_rate)
    sample_size = NormalIndPower().solve_power(
        effect_size=effect_size,
        nobs1=None,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )
    return math.ceil(sample_size)
