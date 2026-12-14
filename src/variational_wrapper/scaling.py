"""Step sizes and scale configuration.

Every wrapper update uses the step size

    gamma_j = c * a_j,    a_j = min(1, sqrt(b_j / tr(Lambda_j))) / (n + j + 1),    b_j = log(e + n + j + b_shift),

where n is the observed context size, j = 0, 1, ..., J - 1 indexes the wrapper updates (readouts), Lambda_j is the
inverse Fisher information of the forecaster's predictive at readout j, and c >= 0 is the scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def unit_step_sizes(n: int, traces, b_shift: int = 0) -> np.ndarray:
    """Return a_j = gamma_j / c for traces tr(Lambda_j) laid out along the last axis (j = 0, 1, ...).

    ``b_shift=0`` gives b_j = log(e + n + j), the schedule of the paper; ``b_shift=1`` gives b_j = log(e + n + j + 1),
    the same schedule with b_j shifted by one step.
    """
    traces = np.asarray(traces, dtype=float)
    j = np.arange(traces.shape[-1], dtype=float)
    clock = n + j + 1.0
    b = np.log(np.e + (n + j + float(b_shift)))
    return np.minimum(1.0, np.sqrt(b / traces)) / clock


@dataclass(frozen=True)
class FixedScale:
    """A scale c fixed before the run (for example chosen on held-out calibration data).

    c = 0 returns the initial forecaster prediction unchanged. There is no universally good value of c.
    """

    c: float

    def __post_init__(self):
        c = float(self.c)
        if not np.isfinite(c) or c < 0:
            raise ValueError("FixedScale.c must be finite and non-negative")
        object.__setattr__(self, "c", c)


@dataclass(frozen=True)
class RelativeDispersionScale:
    """Per-query scale chosen so that the wrapper's parameter law has ``rho`` times the dispersion of the forecaster's
    terminal natural parameters under predictive resampling (categorical family only).

    For each query, c = sqrt(rho * D_eta / D_U), where D_eta is the mean squared deviation (trace of the covariance,
    ddof 0) of the terminal forecaster natural parameters across continuation paths, and D_U is the weighted mean
    squared deviation of the wrapper's unit-scale increments U (lambda_J = lambda_0 + c U).

    The rule is bank-dependent: c is computed from the query's own continuation paths and from the realized dispersion
    of the same unscaled increments U it multiplies, so it is not fixed before the run. U is centered conditional on the
    readout bank, but the final rescaled law is not guaranteed to remain exactly centered, and the martingale and
    asymptotic guarantees of the predictable-step recursion are not claimed for it. To keep the scale fixed on new
    data, compute c on calibration data and pass it as ``FixedScale(c)`` (see docs/method.md). ``rho`` has no
    universal default.
    """

    rho: float

    def __post_init__(self):
        rho = float(self.rho)
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("RelativeDispersionScale.rho must be finite and positive")
        object.__setattr__(self, "rho", rho)


def as_scale(scale):
    if isinstance(scale, (FixedScale, RelativeDispersionScale)):
        return scale
    if isinstance(scale, (int, float, np.integer, np.floating)) and not isinstance(scale, bool):
        return FixedScale(float(scale))
    raise TypeError("scale must be a number, FixedScale(c) or RelativeDispersionScale(rho)")


def mean_squared_deviation(x, weights=None) -> np.ndarray:
    """Weighted mean squared deviation of vectors x (..., A, d) across the atom axis -2 (trace of the covariance, ddof 0)."""
    x = np.asarray(x, dtype=float)
    if weights is None:
        weights = np.full(x.shape[-2], 1.0 / x.shape[-2])
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    center = np.einsum("a,...ad->...d", w, x)
    return np.einsum("a,...a->...", w, np.sum((x - center[..., None, :]) ** 2, axis=-1))


def relative_dispersion_scale(unit_atoms, weights, terminal_natural, rho: float):
    """c per query for RelativeDispersionScale. unit_atoms (Q, A, d), weights (A,), terminal_natural (Q, P, d)."""
    d_u = mean_squared_deviation(unit_atoms, weights)
    d_eta = mean_squared_deviation(terminal_natural)
    bad_u = ~np.isfinite(d_u) | (d_u <= np.finfo(float).tiny)
    bad_eta = ~np.isfinite(d_eta) | (d_eta <= 0)
    if np.any(bad_u):
        raise ValueError(f"wrapper increments have zero dispersion for queries {np.flatnonzero(bad_u).tolist()}: "
                         "rescaling cannot create uncertainty")
    if np.any(bad_eta):
        raise ValueError(f"terminal forecaster natural parameters have zero dispersion for queries "
                         f"{np.flatnonzero(bad_eta).tolist()}: the relative-dispersion rule is undefined "
                         "(use more paths, a longer horizon, or a FixedScale)")
    return np.sqrt(rho * d_eta / d_u), d_eta, d_u
