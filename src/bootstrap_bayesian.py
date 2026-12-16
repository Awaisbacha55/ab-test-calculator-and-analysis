"""Bootstrap and Bayesian comparisons for independent A/B metrics."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class BootstrapMeanResult:
    """Nonparametric bootstrap draws and percentile intervals for means."""

    control_mean: float
    control_ci_lower: float
    control_ci_upper: float
    treatment_mean: float
    treatment_ci_lower: float
    treatment_ci_upper: float
    absolute_lift: float
    absolute_lift_ci_lower: float
    absolute_lift_ci_upper: float
    relative_lift: Optional[float]
    relative_lift_ci_lower: Optional[float]
    relative_lift_ci_upper: Optional[float]
    control_draws: np.ndarray
    treatment_draws: np.ndarray
    absolute_lift_draws: np.ndarray
    relative_lift_draws: Optional[np.ndarray]


@dataclass(frozen=True)
class BootstrapProportionResult:
    """Empirical-bootstrap draws and percentile intervals for two rates."""

    control_rate: float
    control_ci_lower: float
    control_ci_upper: float
    treatment_rate: float
    treatment_ci_lower: float
    treatment_ci_upper: float
    absolute_lift: float
    absolute_lift_ci_lower: float
    absolute_lift_ci_upper: float
    relative_lift: Optional[float]
    relative_lift_ci_lower: Optional[float]
    relative_lift_ci_upper: Optional[float]
    control_draws: np.ndarray
    treatment_draws: np.ndarray
    absolute_lift_draws: np.ndarray
    relative_lift_draws: Optional[np.ndarray]


@dataclass(frozen=True)
class BayesianProportionResult:
    """Beta-Binomial posterior summaries for two conversion proportions."""

    control_posterior_mean: float
    control_ci_lower: float
    control_ci_upper: float
    treatment_posterior_mean: float
    treatment_ci_lower: float
    treatment_ci_upper: float
    absolute_lift_posterior_mean: float
    absolute_lift_ci_lower: float
    absolute_lift_ci_upper: float
    relative_lift_posterior_mean: float
    relative_lift_ci_lower: float
    relative_lift_ci_upper: float
    probability_treatment_better: float
    expected_loss_control: float
    expected_loss_treatment: float
    control_draws: np.ndarray
    treatment_draws: np.ndarray
    absolute_lift_draws: np.ndarray
    relative_lift_draws: np.ndarray


@dataclass(frozen=True)
class BayesianMeanResult:
    """Bayesian-bootstrap posterior summaries for independent sample means."""

    control_posterior_mean: float
    control_ci_lower: float
    control_ci_upper: float
    treatment_posterior_mean: float
    treatment_ci_lower: float
    treatment_ci_upper: float
    absolute_lift_posterior_mean: float
    absolute_lift_ci_lower: float
    absolute_lift_ci_upper: float
    relative_lift_posterior_mean: Optional[float]
    relative_lift_ci_lower: Optional[float]
    relative_lift_ci_upper: Optional[float]
    probability_treatment_better: float
    expected_loss_control: float
    expected_loss_treatment: float
    control_draws: np.ndarray
    treatment_draws: np.ndarray
    absolute_lift_draws: np.ndarray
    relative_lift_draws: Optional[np.ndarray]


@dataclass(frozen=True)
class NormalInverseGammaPrior:
    """Prior parameters for an unknown Normal mean and variance."""

    mean: float = 0.0
    mean_strength: float = 0.001
    variance_shape: float = 2.0
    variance_scale: float = 1.0


def _validate_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")


def _validate_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, (int, np.integer)) or isinstance(
        value, (bool, np.bool_)
    ):
        raise ValueError(f"{name} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_sample(sample: ArrayLike, label: str) -> np.ndarray:
    values = np.asarray(sample, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"{label} sample must be one-dimensional.")
    if values.size == 0:
        raise ValueError(f"{label} sample must not be empty.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} sample must contain only finite values.")
    return values


def _validate_binomial_counts(
    successes: int,
    total: int,
    label: str,
) -> None:
    for value, name in ((successes, "successes"), (total, "total")):
        if not isinstance(value, (int, np.integer)) or isinstance(
            value, (bool, np.bool_)
        ):
            raise ValueError(f"{label} {name} must be an integer.")
    if total <= 0:
        raise ValueError(f"{label} total must be greater than zero.")
    if successes < 0 or successes > total:
        raise ValueError(f"{label} successes must be between zero and total.")


def _interval(draws: np.ndarray, alpha: float) -> Tuple[float, float]:
    lower, upper = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lower), float(upper)


def bootstrap_proportion_comparison(
    control_successes: int,
    control_total: int,
    treatment_successes: int,
    treatment_total: int,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapProportionResult:
    """Bootstrap conversion rates directly from binomial summary counts.

    For a binary outcome, the empirical bootstrap count is distributed as a
    Binomial sample with the observed rate, so this avoids constructing
    per-participant arrays. Intervals are percentile intervals. Relative lift
    is undefined if any control resample has a zero rate.
    """
    _validate_binomial_counts(control_successes, control_total, "Control")
    _validate_binomial_counts(
        treatment_successes, treatment_total, "Treatment"
    )
    _validate_positive_integer(n_resamples, "n_resamples")
    _validate_alpha(alpha)

    control_rate = control_successes / control_total
    treatment_rate = treatment_successes / treatment_total
    rng = np.random.default_rng(seed)
    control_draws = rng.binomial(
        control_total, control_rate, size=n_resamples
    ) / control_total
    treatment_draws = rng.binomial(
        treatment_total, treatment_rate, size=n_resamples
    ) / treatment_total
    lift_draws = treatment_draws - control_draws
    control_ci = _interval(control_draws, alpha)
    treatment_ci = _interval(treatment_draws, alpha)
    lift_ci = _interval(lift_draws, alpha)

    if control_rate == 0.0 or np.any(control_draws == 0.0):
        relative_lift = None
        relative_draws = None
        relative_ci = (None, None)
    else:
        relative_lift = (treatment_rate - control_rate) / control_rate
        relative_draws = lift_draws / control_draws
        relative_ci = _interval(relative_draws, alpha)

    return BootstrapProportionResult(
        control_rate=float(control_rate),
        control_ci_lower=control_ci[0],
        control_ci_upper=control_ci[1],
        treatment_rate=float(treatment_rate),
        treatment_ci_lower=treatment_ci[0],
        treatment_ci_upper=treatment_ci[1],
        absolute_lift=float(treatment_rate - control_rate),
        absolute_lift_ci_lower=lift_ci[0],
        absolute_lift_ci_upper=lift_ci[1],
        relative_lift=(
            float(relative_lift) if relative_lift is not None else None
        ),
        relative_lift_ci_lower=relative_ci[0],
        relative_lift_ci_upper=relative_ci[1],
        control_draws=control_draws,
        treatment_draws=treatment_draws,
        absolute_lift_draws=lift_draws,
        relative_lift_draws=relative_draws,
    )


def _bootstrap_means(
    values: np.ndarray,
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact empirical-bootstrap means using multinomial frequencies."""
    support, counts = np.unique(values, return_counts=True)
    probabilities = counts / values.size
    draws = np.empty(n_resamples, dtype=float)
    batch_size = max(1, min(256, 1_000_000 // support.size))

    for start in range(0, n_resamples, batch_size):
        stop = min(start + batch_size, n_resamples)
        frequencies = rng.multinomial(
            values.size,
            probabilities,
            size=stop - start,
        )
        draws[start:stop] = frequencies @ support / values.size
    return draws


def bootstrap_mean_comparison(
    control_sample: ArrayLike,
    treatment_sample: ArrayLike,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapMeanResult:
    """Bootstrap variant means and treatment-minus-control lift.

    For a mean, drawing category frequencies from the empirical multinomial
    distribution is exactly equivalent to resampling the original observations
    with replacement, while avoiding a large bootstrap-by-row index matrix.
    All confidence intervals are percentile intervals. Relative-lift intervals
    are undefined if any control bootstrap mean is zero, or if the observed
    control mean is zero.
    """
    _validate_positive_integer(n_resamples, "n_resamples")
    _validate_alpha(alpha)
    control = _validate_sample(control_sample, "Control")
    treatment = _validate_sample(treatment_sample, "Treatment")

    rng = np.random.default_rng(seed)
    control_draws = _bootstrap_means(control, n_resamples, rng)
    treatment_draws = _bootstrap_means(treatment, n_resamples, rng)
    lift_draws = treatment_draws - control_draws
    control_mean = float(np.mean(control))
    treatment_mean = float(np.mean(treatment))
    absolute_lift = treatment_mean - control_mean

    control_ci = _interval(control_draws, alpha)
    treatment_ci = _interval(treatment_draws, alpha)
    lift_ci = _interval(lift_draws, alpha)
    if control_mean == 0.0 or np.any(control_draws == 0.0):
        relative_lift = None
        relative_draws = None
        relative_ci = (None, None)
    else:
        relative_lift = absolute_lift / control_mean
        relative_draws = lift_draws / control_draws
        relative_ci = _interval(relative_draws, alpha)

    return BootstrapMeanResult(
        control_mean=control_mean,
        control_ci_lower=control_ci[0],
        control_ci_upper=control_ci[1],
        treatment_mean=treatment_mean,
        treatment_ci_lower=treatment_ci[0],
        treatment_ci_upper=treatment_ci[1],
        absolute_lift=float(absolute_lift),
        absolute_lift_ci_lower=lift_ci[0],
        absolute_lift_ci_upper=lift_ci[1],
        relative_lift=(
            float(relative_lift) if relative_lift is not None else None
        ),
        relative_lift_ci_lower=relative_ci[0],
        relative_lift_ci_upper=relative_ci[1],
        control_draws=control_draws,
        treatment_draws=treatment_draws,
        absolute_lift_draws=lift_draws,
        relative_lift_draws=relative_draws,
    )


def normal_bootstrap_mean_comparison(
    control_n: int,
    control_mean: float,
    control_std: float,
    treatment_n: int,
    treatment_mean: float,
    treatment_std: float,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapMeanResult:
    """Parametric bootstrap for sample means using Normal summary models.

    This is available when only means, SDs, and sample sizes are known. It
    samples the distribution of each sample mean using its reported standard
    error, rather than claiming to reproduce a nonparametric row bootstrap.
    """
    _validate_positive_integer(n_resamples, "n_resamples")
    _validate_alpha(alpha)
    _validate_normal_summary(control_n, control_mean, control_std, "Control")
    _validate_normal_summary(
        treatment_n, treatment_mean, treatment_std, "Treatment"
    )

    rng = np.random.default_rng(seed)
    control_draws = rng.normal(
        control_mean, control_std / np.sqrt(control_n), size=n_resamples
    )
    treatment_draws = rng.normal(
        treatment_mean, treatment_std / np.sqrt(treatment_n), size=n_resamples
    )
    lift_draws = treatment_draws - control_draws
    control_ci = _interval(control_draws, alpha)
    treatment_ci = _interval(treatment_draws, alpha)
    lift_ci = _interval(lift_draws, alpha)
    if control_mean == 0.0 or np.any(control_draws == 0.0):
        relative_lift = None
        relative_draws = None
        relative_ci = (None, None)
    else:
        relative_lift = (treatment_mean - control_mean) / control_mean
        relative_draws = lift_draws / control_draws
        relative_ci = _interval(relative_draws, alpha)

    return BootstrapMeanResult(
        control_mean=float(control_mean),
        control_ci_lower=control_ci[0],
        control_ci_upper=control_ci[1],
        treatment_mean=float(treatment_mean),
        treatment_ci_lower=treatment_ci[0],
        treatment_ci_upper=treatment_ci[1],
        absolute_lift=float(treatment_mean - control_mean),
        absolute_lift_ci_lower=lift_ci[0],
        absolute_lift_ci_upper=lift_ci[1],
        relative_lift=(
            float(relative_lift) if relative_lift is not None else None
        ),
        relative_lift_ci_lower=relative_ci[0],
        relative_lift_ci_upper=relative_ci[1],
        control_draws=control_draws,
        treatment_draws=treatment_draws,
        absolute_lift_draws=lift_draws,
        relative_lift_draws=relative_draws,
    )


def beta_binomial_analysis(
    control_successes: int,
    control_total: int,
    treatment_successes: int,
    treatment_total: int,
    prior: Tuple[float, float] = (1.0, 1.0),
    n_draws: int = 50_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BayesianProportionResult:
    """Compare conversion rates with independent Beta-Binomial posteriors.

    ``prior`` is the shared ``(a, b)`` Beta prior for each variant; the default
    is uniform Beta(1, 1). The returned expected loss is in absolute rate units:
    choosing control incurs ``E[max(treatment-control, 0)]`` and choosing
    treatment incurs ``E[max(control-treatment, 0)]``. Relative-lift summaries
    are ratio-of-posterior-draw estimates and can be unstable for a very small
    control rate.
    """
    _validate_binomial_counts(control_successes, control_total, "Control")
    _validate_binomial_counts(
        treatment_successes, treatment_total, "Treatment"
    )
    _validate_positive_integer(n_draws, "n_draws")
    _validate_alpha(alpha)
    if len(prior) != 2:
        raise ValueError("prior must contain positive (a, b) shape parameters.")
    prior_a, prior_b = map(float, prior)
    if (
        not np.isfinite(prior_a)
        or not np.isfinite(prior_b)
        or prior_a <= 0.0
        or prior_b <= 0.0
    ):
        raise ValueError("prior must contain positive finite shape parameters.")

    rng = np.random.default_rng(seed)
    control_draws = rng.beta(
        control_successes + prior_a,
        control_total - control_successes + prior_b,
        size=n_draws,
    )
    treatment_draws = rng.beta(
        treatment_successes + prior_a,
        treatment_total - treatment_successes + prior_b,
        size=n_draws,
    )
    lift_draws = treatment_draws - control_draws
    relative_draws = lift_draws / control_draws
    control_ci = _interval(control_draws, alpha)
    treatment_ci = _interval(treatment_draws, alpha)
    lift_ci = _interval(lift_draws, alpha)
    relative_ci = _interval(relative_draws, alpha)

    return BayesianProportionResult(
        control_posterior_mean=float(np.mean(control_draws)),
        control_ci_lower=control_ci[0],
        control_ci_upper=control_ci[1],
        treatment_posterior_mean=float(np.mean(treatment_draws)),
        treatment_ci_lower=treatment_ci[0],
        treatment_ci_upper=treatment_ci[1],
        absolute_lift_posterior_mean=float(np.mean(lift_draws)),
        absolute_lift_ci_lower=lift_ci[0],
        absolute_lift_ci_upper=lift_ci[1],
        relative_lift_posterior_mean=float(np.mean(relative_draws)),
        relative_lift_ci_lower=relative_ci[0],
        relative_lift_ci_upper=relative_ci[1],
        probability_treatment_better=float(np.mean(lift_draws > 0.0)),
        expected_loss_control=float(np.mean(np.maximum(lift_draws, 0.0))),
        expected_loss_treatment=float(np.mean(np.maximum(-lift_draws, 0.0))),
        control_draws=control_draws,
        treatment_draws=treatment_draws,
        absolute_lift_draws=lift_draws,
        relative_lift_draws=relative_draws,
    )


def _bayesian_bootstrap_means(
    values: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample posterior means with Dirichlet weights on empirical outcomes."""
    support, counts = np.unique(values, return_counts=True)
    draws = np.empty(n_draws, dtype=float)
    batch_size = max(1, min(256, 1_000_000 // support.size))

    for start in range(0, n_draws, batch_size):
        stop = min(start + batch_size, n_draws)
        weights = rng.dirichlet(counts, size=stop - start)
        draws[start:stop] = weights @ support
    return draws


def _validate_normal_summary(
    sample_size: int,
    mean: float,
    standard_deviation: float,
    label: str,
) -> None:
    _validate_positive_integer(sample_size, f"{label} sample size")
    if sample_size < 2:
        raise ValueError(f"{label} sample size must be at least two.")
    if not np.isfinite(mean):
        raise ValueError(f"{label} mean must be finite.")
    if not np.isfinite(standard_deviation) or standard_deviation < 0.0:
        raise ValueError(
            f"{label} standard deviation must be finite and nonnegative."
        )


def _summarize_bayesian_mean_draws(
    control_draws: np.ndarray,
    treatment_draws: np.ndarray,
    alpha: float,
) -> BayesianMeanResult:
    lift_draws = treatment_draws - control_draws
    control_ci = _interval(control_draws, alpha)
    treatment_ci = _interval(treatment_draws, alpha)
    lift_ci = _interval(lift_draws, alpha)
    relative_is_defined = (
        float(np.mean(control_draws)) > 0.0 and np.all(control_draws > 0.0)
    )
    if relative_is_defined:
        relative_draws = lift_draws / control_draws
        relative_ci = _interval(relative_draws, alpha)
        relative_mean: Optional[float] = float(np.mean(relative_draws))
        relative_lift_draws: Optional[np.ndarray] = relative_draws
        relative_lower: Optional[float] = relative_ci[0]
        relative_upper: Optional[float] = relative_ci[1]
    else:
        relative_mean = None
        relative_lift_draws = None
        relative_lower = None
        relative_upper = None

    return BayesianMeanResult(
        control_posterior_mean=float(np.mean(control_draws)),
        control_ci_lower=control_ci[0],
        control_ci_upper=control_ci[1],
        treatment_posterior_mean=float(np.mean(treatment_draws)),
        treatment_ci_lower=treatment_ci[0],
        treatment_ci_upper=treatment_ci[1],
        absolute_lift_posterior_mean=float(np.mean(lift_draws)),
        absolute_lift_ci_lower=lift_ci[0],
        absolute_lift_ci_upper=lift_ci[1],
        relative_lift_posterior_mean=relative_mean,
        relative_lift_ci_lower=relative_lower,
        relative_lift_ci_upper=relative_upper,
        probability_treatment_better=float(np.mean(lift_draws > 0.0)),
        expected_loss_control=float(np.mean(np.maximum(lift_draws, 0.0))),
        expected_loss_treatment=float(np.mean(np.maximum(-lift_draws, 0.0))),
        control_draws=control_draws,
        treatment_draws=treatment_draws,
        absolute_lift_draws=lift_draws,
        relative_lift_draws=relative_lift_draws,
    )


def bayesian_bootstrap_mean_comparison(
    control_sample: ArrayLike,
    treatment_sample: ArrayLike,
    n_draws: int = 20_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BayesianMeanResult:
    """Compare means with a Bayesian bootstrap over observed outcomes.

    Posterior draws use Dirichlet weights on the empirical observations
    (aggregated over duplicate values for efficiency). This avoids a Normal
    likelihood assumption for skewed metrics, but it does not extrapolate
    beyond observed values and assumes independent, exchangeable observations.
    """
    _validate_positive_integer(n_draws, "n_draws")
    _validate_alpha(alpha)
    control = _validate_sample(control_sample, "Control")
    treatment = _validate_sample(treatment_sample, "Treatment")

    rng = np.random.default_rng(seed)
    control_draws = _bayesian_bootstrap_means(control, n_draws, rng)
    treatment_draws = _bayesian_bootstrap_means(treatment, n_draws, rng)
    return _summarize_bayesian_mean_draws(
        control_draws, treatment_draws, alpha
    )


def normal_inverse_gamma_analysis_from_summary(
    control_n: int,
    control_mean: float,
    control_std: float,
    treatment_n: int,
    treatment_mean: float,
    treatment_std: float,
    prior: NormalInverseGammaPrior = NormalInverseGammaPrior(),
    n_draws: int = 20_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BayesianMeanResult:
    """Sample Normal-Inverse-Gamma posteriors from continuous summary stats.

    The likelihood assumes independent Normal observations within each arm.
    The proper default prior is weak but not scale-free; review it in the
    metric's units. With only means/SDs/N available, this parametric model
    provides posterior uncertainty without fabricating raw observations.
    """
    _validate_positive_integer(n_draws, "n_draws")
    _validate_alpha(alpha)
    _validate_normal_summary(control_n, control_mean, control_std, "Control")
    _validate_normal_summary(
        treatment_n, treatment_mean, treatment_std, "Treatment"
    )
    prior_values = (
        prior.mean,
        prior.mean_strength,
        prior.variance_shape,
        prior.variance_scale,
    )
    if not all(np.isfinite(value) for value in prior_values):
        raise ValueError("Normal-Inverse-Gamma prior parameters must be finite.")
    if (
        prior.mean_strength <= 0.0
        or prior.variance_shape <= 0.0
        or prior.variance_scale <= 0.0
    ):
        raise ValueError("Normal-Inverse-Gamma scale parameters must be positive.")

    rng = np.random.default_rng(seed)

    def draw_group_posterior(
        sample_size: int,
        sample_mean: float,
        sample_std: float,
    ) -> np.ndarray:
        posterior_strength = prior.mean_strength + sample_size
        posterior_mean = (
            prior.mean_strength * prior.mean + sample_size * sample_mean
        ) / posterior_strength
        posterior_shape = prior.variance_shape + sample_size / 2.0
        posterior_scale = (
            prior.variance_scale
            + 0.5 * (sample_size - 1) * sample_std**2
            + (
                prior.mean_strength
                * sample_size
                * (sample_mean - prior.mean) ** 2
                / (2.0 * posterior_strength)
            )
        )
        precision = rng.gamma(
            shape=posterior_shape,
            scale=1.0 / posterior_scale,
            size=n_draws,
        )
        variance = 1.0 / precision
        return rng.normal(
            loc=posterior_mean,
            scale=np.sqrt(variance / posterior_strength),
        )

    control_draws = draw_group_posterior(
        control_n, control_mean, control_std
    )
    treatment_draws = draw_group_posterior(
        treatment_n, treatment_mean, treatment_std
    )
    return _summarize_bayesian_mean_draws(
        control_draws, treatment_draws, alpha
    )
