"""Categorical family: minimal exponential-family parameterisation with an explicit reference class.

For K classes in a fixed order and reference class `ref`, the natural parameter is eta_k = log(p_k / p_ref) for the K - 1
non-reference classes k (in class order) and T(y) is the one-hot indicator of the non-reference classes. With r the
non-reference probabilities, the Fisher information is Psi = diag(r) - r r^T and its inverse is

    Lambda = Psi^{-1} = diag(1 / r) + 1 1^T / p_ref,    tr(Lambda) = sum_k 1 / r_k + (K - 1) / p_ref.

At update j an auxiliary class Z ~ Cat(p_j) is drawn from the forecaster's (floored) readout p_j (it never enters the
forecaster's context) and lambda <- lambda + gamma_j Lambda_j (T(Z) - r_j). No projection is needed: every lambda in
R^(K-1) is a valid categorical distribution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scaling import unit_step_sizes

NORMALIZATION_TOL = 1e-6


@dataclass(frozen=True)
class Categorical:
    """Categorical predictive family over an explicit, fixed class support.

    classes: the class labels, in the order of the forecaster's probability vectors.
    reference: the reference class of the minimal parameterisation (default: the last class). The step-size cap
    depends on this choice (see docs/limitations.md).
    prob_floor: readout probability floor; wrapper readouts use p <- max(p, floor) / sum(max(p, floor)).
    """

    classes: tuple
    reference: object = None
    prob_floor: float = 1e-12

    name = "categorical"

    def __post_init__(self):
        classes = tuple(self.classes)
        if len(classes) < 2:
            raise ValueError("Categorical needs at least two classes")
        if len(set(classes)) != len(classes):
            raise ValueError("Categorical classes must be distinct")
        reference = classes[-1] if self.reference is None else self.reference
        if reference not in classes:
            raise ValueError("Categorical.reference must be one of the classes")
        floor = float(self.prob_floor)
        if not 0.0 < floor < 1.0 / len(classes):
            raise ValueError("Categorical.prob_floor must lie in (0, 1/K)")
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "prob_floor", floor)

    @property
    def reference_index(self) -> int:
        return self.classes.index(self.reference)

    def check_prediction(self, prediction, num_inputs: int) -> np.ndarray:
        """Validate a forecaster output (num_inputs, K) of probabilities in class order; return it renormalised."""
        p = np.asarray(prediction, dtype=float)
        K = len(self.classes)
        if p.shape != (num_inputs, K):
            raise ValueError(f"forecaster returned probabilities of shape {p.shape}; expected ({num_inputs}, {K}) "
                             "(one row per input, columns in the order of `classes`)")
        if not np.all(np.isfinite(p)) or np.any(p < 0):
            raise ValueError("forecaster returned negative or non-finite probabilities")
        s = p.sum(axis=-1)
        if np.any(np.abs(s - 1.0) > NORMALIZATION_TOL):
            raise ValueError(f"forecaster probabilities must sum to 1 (got row sums {s.min():.8g}..{s.max():.8g}); "
                             "renormalise in your forecaster if the service rounds its outputs")
        return p / s[:, None]

    def sample_outcome(self, row: np.ndarray, rng: np.random.Generator):
        """Continuation outcome: a class label drawn from the forecaster's probabilities at the new input."""
        return self.classes[int(rng.choice(len(row), p=row))]


def floor_probabilities(p, floor: float) -> np.ndarray:
    p = np.maximum(np.asarray(p, dtype=float), floor)
    return p / p.sum(axis=-1, keepdims=True)


def non_reference(K: int, ref: int) -> np.ndarray:
    return np.delete(np.arange(K), ref)


def natural_parameters(p, ref: int) -> np.ndarray:
    """eta = log(p[non-reference]) - log(p[ref]) for strictly positive probabilities p (..., K) -> (..., K - 1)."""
    p = np.asarray(p, dtype=float)
    return np.log(p[..., non_reference(p.shape[-1], ref)]) - np.log(p[..., ref:ref + 1])


def probabilities(lam, ref: int) -> np.ndarray:
    """Numerically stable inverse map: softmax of the logits with 0 at the reference class. (..., K - 1) -> (..., K)."""
    lam = np.asarray(lam, dtype=float)
    K = lam.shape[-1] + 1
    logits = np.zeros(lam.shape[:-1] + (K,))
    logits[..., non_reference(K, ref)] = lam
    logits -= logits.max(axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=-1, keepdims=True)


def fisher_inverse(p, ref: int) -> np.ndarray:
    """Lambda = diag(1 / r) + 1 1^T / p_ref for one probability vector p (K,)."""
    p = np.asarray(p, dtype=float)
    r = p[non_reference(p.size, ref)]
    return np.diag(1.0 / r) + np.ones((r.size, r.size)) / p[ref]


def fisher_trace(p, ref: int):
    """tr(Lambda) = sum_k 1 / r_k + (K - 1) / p_ref, vectorised over leading axes."""
    p = np.asarray(p, dtype=float)
    K = p.shape[-1]
    return (1.0 / p[..., non_reference(K, ref)]).sum(axis=-1) + (K - 1) / p[..., ref]


def sample_classes(p, u) -> np.ndarray:
    """Inverse-CDF class draws: p (..., J, K) probabilities, u (..., J, M) uniforms -> (..., J, M) class indices."""
    cdf = np.cumsum(p, axis=-1)
    z = (u[..., :, None] >= cdf[..., None, :]).sum(axis=-1)
    return np.minimum(z, p.shape[-1] - 1)


def unit_increments(p, z, n: int, ref: int, b_shift: int = 1) -> np.ndarray:
    """U = sum_j a_j Lambda_j (T(z_j) - r_j), so that lambda_J = lambda_0 + c U.

    p: (..., J, K) floored readouts; z: (..., J, M) auxiliary class indices. Returns (..., M, K - 1).
    """
    p = np.asarray(p, dtype=float)
    K = p.shape[-1]
    idx = non_reference(K, ref)
    steps = unit_step_sizes(n, fisher_trace(p, ref), b_shift)
    U = np.zeros(z.shape[:-2] + (z.shape[-1], K - 1))
    for j in range(p.shape[-2]):
        r = p[..., j, idx][..., None, :]                         # (..., 1, K-1)
        p_ref = p[..., j, ref][..., None, None]                  # (..., 1, 1)
        v = (z[..., j, :, None] == idx).astype(float) - r        # T(z) - r: (..., M, K-1)
        direction = v / r + v.sum(axis=-1, keepdims=True) / p_ref
        U += steps[..., j, None, None] * direction
    return U
