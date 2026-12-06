"""Predictive resampling: continuation paths of a frozen forecaster.

One continuation step from context C_s: draw a new input X ~ sample_next_input(C_s, rng_input), draw its outcome Y from the
forecaster's own predictive at X (rng_outcome), and form C_{s+1} = append_observation(C_s, X, Y). The forecaster is
re-evaluated on the augmented context at every step. The queries are read out at steps 0, e, 2e, ..., H (e = readout_every);
each readout is one wrapper update, so J = H / e + 1 updates follow from a horizon of H continuation steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class Continuation:
    """The continuation policy required by the full wrapper.

    sample_next_input(context, rng) -> x
        Draw the next input of the continuation (the continuation input law).
    append_observation(context, x, y) -> new_context
        Return a NEW context with (x, y) appended. It must not modify ``context`` in place.
    context_size(context) -> int
        Number of observations in a context; the step-size schedule uses the size n of the observed context.
    """

    sample_next_input: Callable[[Any, np.random.Generator], Any]
    append_observation: Callable[[Any, Any, Any], Any]
    context_size: Callable[[Any], int]


def path_streams(seed, num_paths: int):
    """Independent generators per path: (input, outcome, auxiliary), spawned from one SeedSequence.

    Returns the root SeedSequence (its ``entropy`` reproduces a run started with ``seed=None``) and a list of
    ``num_paths`` triples of numpy Generators.
    """
    root = np.random.SeedSequence(seed)
    streams = [tuple(np.random.default_rng(s) for s in child.spawn(3)) for child in root.spawn(num_paths)]
    return root, streams


def simulate_path(predict, family, context, queries, continuation, horizon: int, readout_every: int,
                  rng_input, rng_outcome) -> list:
    """Run one continuation path; return the query readouts at steps e, 2e, ..., H (the step-0 readout is shared).

    ``predict(context, inputs)`` returns the family's validated array (one row per input). Continuation outcomes are drawn
    from the forecaster's predictive at the new input; wrapper (auxiliary) outcomes are drawn elsewhere and never appended.
    """
    readouts = []
    ctx = context
    for step in range(horizon):
        x = continuation.sample_next_input(ctx, rng_input)
        read = step > 0 and step % readout_every == 0
        out = predict(ctx, [x] + queries if read else [x])
        if read:
            readouts.append(out[1:])
        y = family.sample_outcome(out[0], rng_outcome)
        ctx = continuation.append_observation(ctx, x, y)
    if horizon > 0:
        readouts.append(predict(ctx, queries))
    return readouts
