"""Result objects. Every array has the query axis first.

Three different objects are kept apart:
* the initial forecaster prediction (one distribution per query);
* the resampling terminal predictives: the forecaster's own predictive at the last readout of each continuation path;
* the wrapper law: weighted atoms of terminal wrapper parameters. Its predictive mixture sum_a w_a q_a is a distribution
  over a future outcome; quantiles of the parameter atoms describe uncertainty about the predictive parameters.
Parameter intervals and outcome (predictive) intervals answer different questions and are never interchangeable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import categorical as cat
from .distributions import gaussian_mixture_quantiles, weighted_quantile


def _central(level: float) -> tuple:
    level = float(level)
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return (0.5 * (1.0 - level), 0.5 * (1.0 + level))


@dataclass(frozen=True)
class GaussianResult:
    """Wrapper output for a Gaussian forecaster. Q queries, P paths, A = P * aux_draws atoms.

    initial_mean, initial_variance (Q,): the forecaster's prediction on the observed context.
    resampling_mean, resampling_variance (Q, P): forecaster predictive at the last readout of each path.
    mean_samples, precision_samples (Q, A): terminal wrapper parameters (m, kappa) of each atom N(m, 1/kappa).
    weights (A,): atom weights (sum to 1).
    metadata: run configuration (see the README).
    """

    initial_mean: np.ndarray
    initial_variance: np.ndarray
    resampling_mean: np.ndarray
    resampling_variance: np.ndarray
    mean_samples: np.ndarray
    precision_samples: np.ndarray
    weights: np.ndarray
    metadata: dict = field(repr=False)

    family = "gaussian"

    @property
    def predictive_mean(self) -> np.ndarray:
        """Mean of the predictive mixture sum_a w_a N(m_a, 1/kappa_a), per query."""
        return self.mean_samples @ self.weights

    @property
    def predictive_variance(self) -> np.ndarray:
        """Variance of the predictive mixture: E_w[1/kappa] + Var_w[m], per query."""
        centered = self.mean_samples - self.predictive_mean[:, None]
        return (1.0 / self.precision_samples) @ self.weights + (centered ** 2) @ self.weights

    def predictive_quantiles(self, levels) -> np.ndarray:
        """Quantiles of the predictive mixture (a distribution over a future outcome): (Q, len(levels))."""
        return gaussian_mixture_quantiles(self.mean_samples, self.precision_samples, self.weights, levels)

    def predictive_interval(self, level: float = 0.9) -> np.ndarray:
        """Central interval for a future outcome under the predictive mixture: (Q, 2)."""
        return self.predictive_quantiles(_central(level))

    def parameter_interval(self, level: float = 0.9) -> np.ndarray:
        """Central interval of the wrapper's MEAN PARAMETER m under the parameter law (weighted atoms): (Q, 2)."""
        return weighted_quantile(self.mean_samples, self.weights, _central(level))


@dataclass(frozen=True)
class CategoricalResult:
    """Wrapper output for a categorical forecaster. Q queries, P paths, K classes, A = P * aux_draws atoms.

    classes, reference: the class support (column order of every probability array) and the reference class.
    initial_probs (Q, K): the forecaster's prediction on the observed context.
    resampling_probs (Q, P, K): forecaster predictive at the last readout of each path.
    natural_samples (Q, A, K - 1): terminal wrapper natural parameters (log-ratios to the reference class) of each atom.
    weights (A,): atom weights (sum to 1).
    metadata: run configuration (see the README).
    """

    classes: tuple
    reference: object
    initial_probs: np.ndarray
    resampling_probs: np.ndarray
    natural_samples: np.ndarray
    weights: np.ndarray
    metadata: dict = field(repr=False)

    family = "categorical"

    @property
    def probability_samples(self) -> np.ndarray:
        """Class-probability vector of each wrapper atom: (Q, A, K)."""
        return cat.probabilities(self.natural_samples, self.classes.index(self.reference))

    @property
    def predictive_probs(self) -> np.ndarray:
        """Predictive mixture sum_a w_a q_a over classes (not the softmax of the mean parameter): (Q, K)."""
        return np.einsum("a,qak->qk", self.weights, self.probability_samples)

    def parameter_intervals(self, level: float = 0.9) -> np.ndarray:
        """Central interval of each class probability under the parameter law: (Q, K, 2).

        These are marginal (component-wise) intervals, not a joint region for the probability vector.
        """
        P = np.moveaxis(self.probability_samples, -1, 1)          # (Q, K, A)
        return weighted_quantile(P, self.weights, _central(level))


__all__ = ["GaussianResult", "CategoricalResult"]
