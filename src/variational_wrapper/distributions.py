"""Small distribution utilities for weighted atoms and Gaussian mixtures."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def check_levels(levels) -> np.ndarray:
    levels = np.atleast_1d(np.asarray(levels, dtype=float))
    if levels.ndim != 1 or np.any(~(levels > 0)) or np.any(~(levels < 1)):
        raise ValueError("probability levels must lie strictly between 0 and 1")
    return levels


def weighted_quantile(x, weights, levels) -> np.ndarray:
    """Lower weighted quantile of atoms x (..., A) with weights (A,): the smallest atom whose cumulative weight reaches the
    level (inverted CDF, relative tolerance 1e-12 for rounding). Returns (..., L)."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(weights, dtype=float)
    levels = check_levels(levels)
    order = np.argsort(x, axis=-1, kind="stable")
    xs = np.take_along_axis(x, order, axis=-1)
    cw = np.cumsum(w[order], axis=-1)
    total = cw[..., -1:]
    target = levels * total - 1e-12 * total                       # (..., L)
    idx = (cw[..., None, :] < target[..., :, None]).sum(axis=-1)  # searchsorted(cw, target, side="left")
    idx = np.minimum(idx, x.shape[-1] - 1)
    return np.take_along_axis(xs, idx, axis=-1)


def gaussian_mixture_cdf(y, means, precisions, weights) -> np.ndarray:
    """CDF of sum_a w_a N(means_a, 1/precisions_a) at y. means, precisions (..., A); y (..., L) -> (..., L)."""
    m = np.asarray(means, dtype=float)[..., None, :]
    s = np.sqrt(np.asarray(precisions, dtype=float))[..., None, :]
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    return np.sum(w * ndtr((np.asarray(y, dtype=float)[..., :, None] - m) * s), axis=-1)


def gaussian_mixture_quantiles(means, precisions, weights, levels, iterations: int = 200) -> np.ndarray:
    """Quantiles of the Gaussian mixture by bisection on its CDF. means, precisions (Q, A) -> (Q, L)."""
    levels = check_levels(levels)
    means = np.asarray(means, dtype=float)
    sd = 1.0 / np.sqrt(np.asarray(precisions, dtype=float))
    lo = np.repeat(np.min(means - 40.0 * sd, axis=-1)[:, None], levels.size, axis=1)
    hi = np.repeat(np.max(means + 40.0 * sd, axis=-1)[:, None], levels.size, axis=1)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = gaussian_mixture_cdf(mid, means, precisions, weights) < levels
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)
