"""Sample-size calculations for two-variant A/B experiments."""

import math

from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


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
