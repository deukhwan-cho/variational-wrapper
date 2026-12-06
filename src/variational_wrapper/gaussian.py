"""Gaussian family: wrapper Q = N(m, 1/kappa) with natural parameter lambda = (h, -kappa/2), h = kappa m.

The wrapper starts at the forecaster's initial prediction N(mu_0, r_0): h_0 = mu_0 / r_0, kappa_0 = 1 / r_0. At update j the
forecaster's predictive at the query is N(mu_j, r_j) (mean and VARIANCE), an auxiliary outcome Y = mu_j + sqrt(r_j) xi with
xi ~ N(0, 1) is drawn (it never enters the forecaster's context), and

* projection:         lambda <- Proj(lambda + gamma_j Lambda_j S_j), S_j = T(Y) - E[T(Y)], T(y) = (y, y^2); the projection
                      onto {kappa >= floor * kappa_0} clips only the precision (h is left unchanged);
* domain-preserving:  kappa stays at kappa_0 and h <- h + gamma_j xi / sqrt(r_j).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scaling import unit_step_sizes

UPDATES = ("projection", "domain-preserving")


@dataclass(frozen=True)
class Gaussian:
    """Gaussian predictive family. The forecaster returns ``(mean, variance)`` arrays, one entry per input.

    update: ``"projection"`` (default) or ``"domain-preserving"``.
    precision_floor: projection floor as a fraction of the initial precision kappa_0 (default 0.5); used by
    ``"projection"`` only.
    """

    update: str = "projection"
    precision_floor: float = 0.5

    name = "gaussian"

    def __post_init__(self):
        if self.update not in UPDATES:
            raise ValueError(f"Gaussian.update must be one of {UPDATES}")
        floor = float(self.precision_floor)
        if not 0.0 < floor <= 1.0:
            raise ValueError("Gaussian.precision_floor must lie in (0, 1]")
        object.__setattr__(self, "precision_floor", floor)

    def check_prediction(self, prediction, num_inputs: int) -> np.ndarray:
        """Validate a forecaster output and return it as an array (num_inputs, 2) of [mean, variance]."""
        try:
            mean, variance = prediction
        except (TypeError, ValueError):
            raise TypeError("a Gaussian forecaster must return a pair (mean, variance)") from None
        mean = np.asarray(mean, dtype=float)
        variance = np.asarray(variance, dtype=float)
        if mean.shape != (num_inputs,) or variance.shape != (num_inputs,):
            raise ValueError(f"forecaster returned mean {mean.shape} and variance {variance.shape}; "
                             f"expected ({num_inputs},) each (one entry per input)")
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(variance))):
            raise ValueError("forecaster returned non-finite mean or variance")
        if np.any(variance <= 0):
            raise ValueError("forecaster returned a non-positive variance (return the variance, not the standard deviation, "
                             "and keep it strictly positive)")
        return np.stack([mean, variance], axis=-1)

    def sample_outcome(self, row: np.ndarray, rng: np.random.Generator):
        """Continuation outcome drawn from the forecaster's predictive N(mean, variance) at the new input."""
        return float(row[0] + np.sqrt(row[1]) * rng.standard_normal())


def natural_parameters(mean, variance):
    """lambda = (h, -kappa/2) = (mean / variance, -1 / (2 variance))."""
    mean = np.asarray(mean, dtype=float)
    variance = np.asarray(variance, dtype=float)
    return mean / variance, -0.5 / variance


def fisher_inverse(mean, variance) -> np.ndarray:
    """Inverse Fisher information Lambda of N(mean, variance) in the natural coordinates (h, -kappa/2): (..., 2, 2)."""
    mean = np.asarray(mean, dtype=float)
    r = np.asarray(variance, dtype=float)
    a = 1.0 / r + 2.0 * mean * mean / (r * r)
    b = -mean / (r * r)
    d = 0.5 / (r * r)
    return np.stack([np.stack([a, b], -1), np.stack([b, d], -1)], -2)


def fisher_trace(mean, variance):
    """tr(Lambda) = 1/r + (2 mu^2 + 1/2) / r^2."""
    mean = np.asarray(mean, dtype=float)
    r = np.asarray(variance, dtype=float)
    return 1.0 / r + (2.0 * mean * mean + 0.5) / (r * r)


def projection_step(h, kappa, mean, variance, xi, gamma, kappa_min):
    """One projected update. Returns (h, kappa, projection_active).

    Before projection this is lambda + gamma Lambda S with the centred score S of N(mean, variance) at
    Y = mean + sqrt(variance) xi; the projection keeps h and sets kappa = max(kappa_raw, kappa_min).
    """
    z = xi * xi - 1.0
    h_new = h + gamma * (xi / np.sqrt(variance) - mean * z / variance)
    kappa_raw = kappa - gamma * z / variance
    return h_new, np.maximum(kappa_raw, kappa_min), kappa_raw < kappa_min


def domain_preserving_step(h, mean, variance, xi, gamma):
    """One domain-preserving update: h <- h + gamma xi / sqrt(variance); the precision stays at kappa_0."""
    return h + gamma * xi / np.sqrt(variance)


def run(mean, variance, xi, n: int, c: float, family: Gaussian, b_shift: int = 1):
    """Run the wrapper along recorded readouts.

    mean, variance: (..., J) forecaster predictive at the query (index 0 = initial prediction); xi: (..., J, M) auxiliary
    N(0, 1) draws (M draws per path). Returns terminal (h, kappa) of shape (..., M) and the number of projection activations.
    """
    mean = np.asarray(mean, dtype=float)
    variance = np.asarray(variance, dtype=float)
    xi = np.asarray(xi, dtype=float)
    kappa0 = 1.0 / variance[..., 0]
    h = np.repeat((kappa0 * mean[..., 0])[..., None], xi.shape[-1], axis=-1)
    kappa = np.repeat(kappa0[..., None], xi.shape[-1], axis=-1)
    kappa_min = (family.precision_floor * kappa0)[..., None]
    steps = unit_step_sizes(n, fisher_trace(mean, variance), b_shift)
    hits = 0
    for j in range(mean.shape[-1]):
        mu, r = mean[..., j, None], variance[..., j, None]
        gamma = c * steps[..., j, None]
        if family.update == "projection":
            h, kappa, active = projection_step(h, kappa, mu, r, xi[..., j, :], gamma, kappa_min)
            hits += int(active.sum())
        else:
            h = domain_preserving_step(h, mu, r, xi[..., j, :], gamma)
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(kappa)) and np.all(kappa > 0)):
        raise FloatingPointError("non-finite Gaussian wrapper state; check the forecaster's readouts and the scale")
    return h, kappa, hits
