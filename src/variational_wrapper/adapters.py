"""Ready-made continuation policy for tabular contexts."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .resampling import Continuation


def tabular_continuation(input_sampler: Callable[[np.random.Generator], object] | None = None) -> Continuation:
    """Continuation for a context ``(X, y)`` with X of shape (n,) or (n, d) and y of shape (n,).

    Next input: by default a uniformly chosen row of the current X, i.e. the empirical distribution of the observed and
    already imputed inputs; pass ``input_sampler(rng) -> x`` to use another input law (for example uniform on a known
    input domain). ``append_observation`` returns new arrays and never modifies the context it receives.
    """

    def sample_next_input(context, rng):
        if input_sampler is not None:
            return input_sampler(rng)
        X = np.asarray(context[0])
        return X[rng.integers(0, len(X))]

    def append_observation(context, x, y):
        X, Y = np.asarray(context[0]), np.asarray(context[1])
        return np.concatenate([X, np.asarray(x)[None, ...]], axis=0), np.concatenate([Y, np.asarray([y])], axis=0)

    def context_size(context):
        return len(context[1])

    return Continuation(sample_next_input, append_observation, context_size)
