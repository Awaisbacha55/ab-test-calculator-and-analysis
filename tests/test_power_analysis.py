import pytest

from src.power_analysis import required_sample_size_per_variant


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
