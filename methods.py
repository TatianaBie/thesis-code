"""E-processes and confidence sequences used in the final analysis."""

from __future__ import annotations

import numpy as np
from scipy.special import hyp1f1


def log_scale_invariant_eprocess(observations, null_mean=0.0, precision=2.0):
    """Wang--Ramdas scale-invariant Gaussian-mixture log e-process."""
    centered = np.asarray(observations, dtype=float) - null_mean
    n = np.arange(1, centered.shape[-1] + 1, dtype=float)
    total = np.cumsum(centered, axis=-1)
    squares = np.cumsum(centered * centered, axis=-1)
    denominator = (n + precision**2) * squares - total**2
    return (
        0.5 * np.log(precision**2 / (n + precision**2))
        + n / 2.0
        * (
            np.log((n + precision**2) * squares)
            - np.log(np.maximum(denominator, np.finfo(float).tiny))
        )
    )


def log_universal_inference_eprocess(observations, null_mean=0.0, burn_in=10):
    """MLE plug-in universal-inference log e-process."""
    x = np.asarray(observations, dtype=float)
    log_e = np.zeros_like(x)
    if x.shape[-1] <= burn_in:
        return log_e
    total = np.cumsum(x, axis=-1)
    squares = np.cumsum(x * x, axis=-1)
    indices = np.arange(burn_in, x.shape[-1])
    past_n = indices.astype(float)
    past_mean = total[..., indices - 1] / past_n
    past_variance = squares[..., indices - 1] / past_n - past_mean**2
    if np.any(past_variance <= 0):
        raise ValueError("The burn-in sample has zero variance.")
    post = x[..., burn_in:]
    alternative = np.cumsum(
        -0.5 * np.log(past_variance)
        - 0.5 * (post - past_mean) ** 2 / past_variance,
        axis=-1,
    )
    count = np.arange(1, post.shape[-1] + 1, dtype=float)
    null_variance = np.cumsum((post - null_mean) ** 2, axis=-1) / count
    log_e[..., burn_in:] = (
        0.5 * count * np.log(null_variance) + 0.5 * count + alternative
    )
    return log_e


def log_nig_universal_inference_eprocess(
    observations, null_mean=0.0, burn_in=20
):
    """Empirical normal-inverse-gamma plug-in UI log e-process."""
    x = np.asarray(observations, dtype=float)
    log_e = np.zeros_like(x)
    if x.shape[-1] <= burn_in:
        return log_e
    initial = x[..., :burn_in]
    prior_mean = initial.mean(axis=-1, keepdims=True)
    prior_strength = float(burn_in)
    prior_shape = burn_in / 2.0
    prior_scale = 0.5 * np.square(initial - prior_mean).sum(
        axis=-1, keepdims=True
    )
    if np.any(prior_scale <= 0):
        raise ValueError("The burn-in sample has zero variance.")
    updating = x[..., burn_in:]
    count = np.arange(updating.shape[-1], dtype=float)
    zeros = np.zeros(x.shape[:-1] + (1,))
    prefix = np.concatenate(
        (zeros, np.cumsum(updating, axis=-1)[..., :-1]), axis=-1
    )
    prefix_squares = np.concatenate(
        (zeros, np.cumsum(updating**2, axis=-1)[..., :-1]), axis=-1
    )
    sample_mean = np.divide(
        prefix, count, out=np.zeros_like(prefix), where=count > 0
    )
    sum_squares = np.where(count > 0, prefix_squares - count * sample_mean**2, 0)
    posterior_strength = prior_strength + count
    posterior_mean = (
        prior_strength * prior_mean + count * sample_mean
    ) / posterior_strength
    posterior_shape = prior_shape + count / 2.0
    posterior_scale = (
        prior_scale
        + 0.5 * sum_squares
        + prior_strength * count * (sample_mean - prior_mean) ** 2
        / (2.0 * posterior_strength)
    )
    variances = posterior_scale / (posterior_shape + 1.5)
    alternative = np.cumsum(
        -0.5 * np.log(variances)
        - 0.5 * (updating - posterior_mean) ** 2 / variances,
        axis=-1,
    )
    post_count = np.arange(1, updating.shape[-1] + 1)
    null_variance = (
        np.cumsum((updating - null_mean) ** 2, axis=-1) / post_count
    )
    log_e[..., burn_in:] = (
        0.5 * post_count * np.log(null_variance)
        + 0.5 * post_count
        + alternative
    )
    return log_e


def safestats_evalue(t_statistic, n, delta):
    """Two-sided safe t-test e-value used by safestats::safeTTestStat."""
    t_statistic = np.asarray(t_statistic, dtype=float)
    n = np.asarray(n, dtype=float)
    degrees_freedom = n - 1.0
    a = t_statistic**2 / (degrees_freedom + t_statistic**2)
    return (
        np.exp((a - 1.0) * n * delta**2 / 2.0)
        * hyp1f1(-degrees_freedom / 2.0, 0.5, -a * n * delta**2 / 2.0)
    )


def scale_invariant_cs(observations, precision, alpha):
    """Closed-form Wang--Ramdas confidence-sequence bounds."""
    x = np.asarray(observations, dtype=float)
    n = np.arange(1, x.shape[-1] + 1, dtype=float)
    total = np.cumsum(x, axis=-1)
    squares = np.cumsum(x * x, axis=-1)
    estimate = total / n
    variance = np.maximum(squares / n - estimate**2, 0.0)
    k = (alpha**2 * precision**2 / (n + precision**2)) ** (1.0 / n)
    numerator = (n + precision**2) * (1.0 - k)
    denominator = k * (n + precision**2) - precision**2
    radius = np.full_like(x, np.inf)
    valid = denominator > 0
    radius[..., valid] = np.sqrt(
        numerator[valid] / denominator[valid] * variance[..., valid]
    )
    return estimate, estimate - radius, estimate + radius


def universal_inference_cs(observations, alpha, burn_in=10):
    """Closed-form confidence sequence dual to MLE universal inference."""
    x = np.asarray(observations, dtype=float)
    estimate = np.cumsum(x) / np.arange(1, len(x) + 1)
    lower = np.full(len(x), -np.inf)
    upper = np.full(len(x), np.inf)
    if len(x) <= burn_in:
        return estimate, lower, upper
    total = np.cumsum(x)
    squares = np.cumsum(x * x)
    indices = np.arange(burn_in, len(x))
    past_n = indices.astype(float)
    past_mean = total[indices - 1] / past_n
    past_variance = squares[indices - 1] / past_n - past_mean**2
    post = x[burn_in:]
    count = np.arange(1, len(post) + 1)
    post_mean = np.cumsum(post) / count
    post_variance = np.maximum(np.cumsum(post**2) / count - post_mean**2, 0.0)
    cumulative = np.cumsum(
        np.log(past_variance) + (post - past_mean) ** 2 / past_variance
    )
    radius_squared = (
        np.exp(cumulative / count - 1.0) / alpha ** (2.0 / count)
        - post_variance
    )
    valid = radius_squared >= 0
    estimate[burn_in:] = post_mean
    radius = np.sqrt(np.maximum(radius_squared, 0.0))
    lower[burn_in:] = np.where(valid, post_mean - radius, np.nan)
    upper[burn_in:] = np.where(valid, post_mean + radius, np.nan)
    return estimate, lower, upper


def nig_universal_inference_cs(observations, alpha, burn_in=20):
    """Confidence sequence dual to empirical-NIG universal inference."""
    x = np.asarray(observations, dtype=float)
    estimate = np.cumsum(x) / np.arange(1, len(x) + 1)
    lower = np.full(len(x), -np.inf)
    upper = np.full(len(x), np.inf)
    if len(x) <= burn_in:
        return estimate, lower, upper
    initial = x[:burn_in]
    prior_mean = initial.mean()
    prior_strength = float(burn_in)
    prior_shape = burn_in / 2.0
    prior_scale = 0.5 * np.square(initial - prior_mean).sum()
    if prior_scale <= 0:
        raise ValueError("The burn-in sample has zero variance.")
    updating = x[burn_in:]
    past_count = np.arange(len(updating), dtype=float)
    prefix = np.r_[0.0, np.cumsum(updating)[:-1]]
    prefix_squares = np.r_[0.0, np.cumsum(updating**2)[:-1]]
    sample_mean = np.divide(
        prefix, past_count, out=np.zeros_like(past_count), where=past_count > 0
    )
    sum_squares = np.where(
        past_count > 0, prefix_squares - past_count * sample_mean**2, 0.0
    )
    posterior_strength = prior_strength + past_count
    posterior_mean = (
        prior_strength * prior_mean + past_count * sample_mean
    ) / posterior_strength
    posterior_shape = prior_shape + past_count / 2.0
    posterior_scale = (
        prior_scale
        + 0.5 * sum_squares
        + prior_strength * past_count * (sample_mean - prior_mean) ** 2
        / (2.0 * posterior_strength)
    )
    variances = posterior_scale / (posterior_shape + 1.5)
    count = np.arange(1, len(updating) + 1)
    post_mean = np.cumsum(updating) / count
    post_variance = np.maximum(
        np.cumsum(updating**2) / count - post_mean**2, 0.0
    )
    cumulative = np.cumsum(
        np.log(variances) + (updating - posterior_mean) ** 2 / variances
    )
    radius_squared = (
        np.exp(cumulative / count - 1.0) / alpha ** (2.0 / count)
        - post_variance
    )
    valid = radius_squared >= 0
    estimate[burn_in:] = post_mean
    radius = np.sqrt(np.maximum(radius_squared, 0.0))
    lower[burn_in:] = np.where(valid, post_mean - radius, np.nan)
    upper[burn_in:] = np.where(valid, post_mean + radius, np.nan)
    return estimate, lower, upper
