"""Variational Wrapper: uncertainty distributions around the predictions of a frozen probabilistic forecaster,
constructed by predictive resampling and auxiliary natural-parameter (variational) updates."""
from .adapters import tabular_continuation
from .categorical import Categorical
from .core import VERSION as __version__
from .core import wrap, wrap_readouts
from .gaussian import Gaussian
from .resampling import Continuation
from .results import CategoricalResult, GaussianResult
from .scaling import FixedScale, RelativeDispersionScale

__all__ = [
    "wrap",
    "wrap_readouts",
    "Gaussian",
    "Categorical",
    "Continuation",
    "tabular_continuation",
    "FixedScale",
    "RelativeDispersionScale",
    "GaussianResult",
    "CategoricalResult",
    "__version__",
]
