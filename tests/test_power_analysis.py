import pytest

from src.power_analysis import (
    plan_continuous_sample_size,
    plan_proportion_sample_size,
    required_sample_size_per_variant,
)


def test_sample_size_increases_for_smaller_effect_and_higher_power():
    base = required_sample_size_per_variant(0.44, 0.02)
    smaller_effect = required_sample_size_per_variant(0.44, 0.01)
    higher_power = required_sample_size_per_variant(0.44, 0.02, power=0.9)

    assert base > 0
    assert smaller_effect > base
    assert higher_power > base


@pytest.mark.parametrize(
    "baseline_rate,mde",
    [
        (0.0, 0.02),
        (1.0, 0.02),
        (0.44, 0.0),
        (0.99, 0.02),
    ],
)
def test_sample_size_rejects_invalid_baseline_or_effect(baseline_rate, mde):
    with pytest.raises(ValueError):
        required_sample_size_per_variant(baseline_rate, mde)


def test_planners_support_unequal_allocation_and_continuous_metrics():
    proportion_plan = plan_proportion_sample_size(
        0.20, 0.25, control_fraction=0.40
    )
    continuous_plan = plan_continuous_sample_size(
        mean_difference=1.0,
        standard_deviation=5.0,
        control_fraction=0.40,
    )

    assert proportion_plan.control_n > 0
    assert proportion_plan.treatment_n > proportion_plan.control_n
    assert proportion_plan.total_n == (
        proportion_plan.control_n + proportion_plan.treatment_n
    )
    assert continuous_plan.control_n > 0
    assert continuous_plan.treatment_n > continuous_plan.control_n


def test_planners_reject_invalid_effects_and_allocation():
    with pytest.raises(ValueError):
        plan_proportion_sample_size(0.20, 0.20)
    with pytest.raises(ValueError):
        plan_proportion_sample_size(0.20, 0.25, control_fraction=0.0)
    with pytest.raises(ValueError):
        plan_continuous_sample_size(1.0, 0.0)
