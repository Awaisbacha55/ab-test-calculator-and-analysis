import numpy as np
import pytest

from src.bootstrap_bayesian import (
    bayesian_bootstrap_mean_comparison,
    beta_binomial_analysis,
    bootstrap_proportion_comparison,
    bootstrap_mean_comparison,
    normal_bootstrap_mean_comparison,
    normal_inverse_gamma_analysis_from_summary,
)


def test_bootstrap_is_seeded_and_reports_mean_and_lift_intervals():
    control = [0, 0, 1, 1] * 20
    treatment = [0, 1, 1, 1] * 20
    result = bootstrap_mean_comparison(
        control, treatment, n_resamples=500, seed=18
    )
    repeated = bootstrap_mean_comparison(
        control, treatment, n_resamples=500, seed=18
    )

    assert np.array_equal(result.absolute_lift_draws, repeated.absolute_lift_draws)
    assert result.absolute_lift == pytest.approx(0.25)
    assert result.absolute_lift_ci_lower <= result.absolute_lift
    assert result.absolute_lift_ci_upper >= result.absolute_lift
    assert result.relative_lift is not None
    assert result.relative_lift_ci_lower <= result.relative_lift
    assert result.relative_lift_ci_upper >= result.relative_lift


def test_bootstrap_relative_lift_is_undefined_for_zero_control_baseline():
    result = bootstrap_mean_comparison(
        [0, 0], [1, 1], n_resamples=100, seed=2
    )
    assert result.relative_lift is None
    assert result.relative_lift_ci_lower is None
    assert result.relative_lift_draws is None


def test_proportion_bootstrap_is_reproducible_and_handles_zero_baseline():
    result = bootstrap_proportion_comparison(
        0, 100, 4, 100, n_resamples=500, seed=3
    )
    assert 0.0 <= result.control_ci_lower <= result.control_ci_upper
    assert result.relative_lift is None
    assert result.relative_lift_ci_lower is None
    assert result.relative_lift_draws is None


def test_beta_binomial_posterior_is_reproducible_and_probabilities_are_bounded():
    result = beta_binomial_analysis(
        20, 500, 35, 500, n_draws=10_000, seed=9
    )
    repeated = beta_binomial_analysis(
        20, 500, 35, 500, n_draws=10_000, seed=9
    )

    assert np.array_equal(
        result.absolute_lift_draws, repeated.absolute_lift_draws
    )
    assert 0.0 <= result.probability_treatment_better <= 1.0
    assert 0.0 <= result.probability_treatment_better <= 1.0
    assert result.absolute_lift_ci_lower < result.absolute_lift_ci_upper
    assert result.absolute_lift_ci_lower < result.absolute_lift_ci_upper
    assert result.expected_loss_control >= 0.0
    assert result.expected_loss_treatment >= 0.0


def test_bayesian_bootstrap_handles_skewed_means_and_zero_baseline():
    result = bayesian_bootstrap_mean_comparison(
        [1, 2, 2, 100], [3, 4, 5, 200], n_draws=2_000, seed=31
    )
    repeated = bayesian_bootstrap_mean_comparison(
        [1, 2, 2, 100], [3, 4, 5, 200], n_draws=2_000, seed=31
    )
    zero_baseline = bayesian_bootstrap_mean_comparison(
        [-1, 1], [1, 2], n_draws=200, seed=4
    )

    assert np.array_equal(
        result.absolute_lift_draws, repeated.absolute_lift_draws
    )
    assert 0.0 <= result.probability_treatment_better <= 1.0
    assert result.absolute_lift_ci_lower < result.absolute_lift_ci_upper
    assert result.expected_loss_control >= 0.0
    assert zero_baseline.relative_lift_posterior_mean is None
    assert zero_baseline.relative_lift_draws is None


def test_bootstrap_and_bayesian_inputs_reject_invalid_values():
    with pytest.raises(ValueError, match="finite"):
        bootstrap_mean_comparison([1, np.nan], [2, 3])
    with pytest.raises(ValueError, match="greater than zero"):
        beta_binomial_analysis(0, 0, 1, 10)
    with pytest.raises(ValueError, match="positive"):
        bayesian_bootstrap_mean_comparison([1], [2], n_draws=0)


def test_summary_normal_models_return_finite_uncertainty_intervals():
    bootstrap = normal_bootstrap_mean_comparison(
        100, 10.0, 2.0, 120, 10.5, 2.5, n_resamples=2_000, seed=6
    )
    posterior = normal_inverse_gamma_analysis_from_summary(
        100, 10.0, 2.0, 120, 10.5, 2.5, n_draws=2_000, seed=6
    )

    assert bootstrap.absolute_lift_ci_lower < bootstrap.absolute_lift_ci_upper
    assert posterior.absolute_lift_ci_lower < posterior.absolute_lift_ci_upper
    assert 0.0 <= posterior.probability_treatment_better <= 1.0
    assert posterior.expected_loss_control >= 0.0
    assert posterior.expected_loss_treatment >= 0.0
