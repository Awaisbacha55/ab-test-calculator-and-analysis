import numpy as np
import pytest

from src.frequentist import (
    chi_square_test,
    two_proportion_test,
    welch_t_test,
    welch_t_test_from_summary,
)


def test_two_proportion_test_reports_direction_and_newcombe_interval():
    result = two_proportion_test(20, 200, 30, 200)
    reverse = two_proportion_test(30, 200, 20, 200)

    assert result.absolute_lift == pytest.approx(0.05)
    assert result.relative_lift == pytest.approx(0.5)
    assert result.ci_lower < result.absolute_lift < result.ci_upper
    assert result.relative_lift_ci_lower < result.relative_lift < result.relative_lift_ci_upper
    assert result.z_statistic == pytest.approx(-reverse.z_statistic)
    assert result.p_value == pytest.approx(reverse.p_value)
    assert result.ci_lower == pytest.approx(-reverse.ci_upper)
    assert result.ci_upper == pytest.approx(-reverse.ci_lower)
    assert 0.0 <= result.control_rate_ci_lower < result.control_rate_ci_upper <= 1.0


def test_two_proportion_zero_baseline_and_invalid_counts():
    result = two_proportion_test(0, 100, 4, 100)
    assert result.relative_lift is None
    assert result.relative_lift_ci_lower is None
    assert result.ci_lower < result.ci_upper

    with pytest.raises(ValueError, match="total"):
        two_proportion_test(0, 0, 1, 10)
    with pytest.raises(ValueError, match="between"):
        two_proportion_test(11, 10, 1, 10)


def test_one_sided_proportion_test_uses_treatment_greater_alternative():
    two_sided = two_proportion_test(20, 200, 30, 200)
    one_sided = two_proportion_test(
        20, 200, 30, 200, alternative="larger"
    )
    assert one_sided.z_statistic == pytest.approx(two_sided.z_statistic)
    assert one_sided.p_value == pytest.approx(two_sided.p_value / 2.0)


def test_welch_test_direction_ci_and_nan_validation():
    control = np.array([1.0, 2.0, 3.0, 4.0])
    treatment = np.array([3.0, 4.0, 5.0, 6.0])
    result = welch_t_test(control, treatment)
    reverse = welch_t_test(treatment, control)

    assert result.absolute_lift == pytest.approx(2.0)
    assert result.ci_lower == pytest.approx(-reverse.ci_upper)
    assert result.ci_upper == pytest.approx(-reverse.ci_lower)
    assert result.p_value == pytest.approx(reverse.p_value)
    assert result.control_mean_ci_lower < result.control_mean
    assert result.control_mean_ci_upper > result.control_mean

    with pytest.raises(ValueError, match="finite"):
        welch_t_test([1.0, np.nan], [2.0, 3.0])
    with pytest.raises(ValueError, match="at least two"):
        welch_t_test([1.0], [2.0, 3.0])


def test_welch_degenerate_equal_samples_have_neutral_test_result():
    result = welch_t_test([2.0, 2.0], [2.0, 2.0])
    assert result.t_statistic == 0.0
    assert result.p_value == 1.0
    assert result.ci_lower == result.ci_upper == 0.0


def test_welch_summary_api_matches_raw_sample_api():
    control = [1.0, 2.0, 3.0, 4.0]
    treatment = [3.0, 4.0, 5.0, 6.0]
    result = welch_t_test(control, treatment)
    summary_result = welch_t_test_from_summary(
        len(control),
        np.mean(control),
        np.std(control, ddof=1),
        len(treatment),
        np.mean(treatment),
        np.std(treatment, ddof=1),
    )

    assert summary_result.t_statistic == pytest.approx(result.t_statistic)
    assert summary_result.p_value == pytest.approx(result.p_value)
    assert summary_result.ci_lower == pytest.approx(result.ci_lower)
    assert summary_result.ci_upper == pytest.approx(result.ci_upper)


def test_chi_square_returns_effect_size_and_checks_counts():
    result = chi_square_test([[20, 30], [40, 10]])
    assert result.degrees_of_freedom == 1
    assert result.chi2_statistic > 0.0
    assert 0.0 < result.cramers_v <= 1.0
    assert result.minimum_expected_count > 0.0
    assert len(result.expected_counts) == 2

    with pytest.raises(ValueError, match="nonnegative integers"):
        chi_square_test([[1, -1], [2, 3]])
    with pytest.raises(ValueError, match="row and column"):
        chi_square_test([[1, 0], [2, 0]])
