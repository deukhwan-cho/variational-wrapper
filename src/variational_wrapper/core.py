"""Public entry points.

* ``wrap`` runs predictive resampling with your forecaster and continuation policy, then the wrapper along each path.
* ``wrap_readouts`` runs the wrapper on forecaster readouts you recorded yourself (no model calls).
"""
from __future__ import annotations

import numpy as np

from . import categorical as cat
from . import gaussian as gau
from .categorical import Categorical
from .gaussian import Gaussian
from .resampling import path_streams, simulate_path
from .results import CategoricalResult, GaussianResult
from .scaling import RelativeDispersionScale, as_scale, relative_dispersion_scale

VERSION = "0.1.0"


def _as_family(family):
    if isinstance(family, (Gaussian, Categorical)):
        return family
    if family == "gaussian":
        return Gaussian()
    if family == "categorical":
        raise ValueError("pass family=Categorical(classes=[...]) so that the class support and order are explicit")
    raise TypeError("family must be 'gaussian', Gaussian(...) or Categorical(classes=[...])")


def _int(name: str, value, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def wrap(forecaster, context, queries, *, family, continuation, scale, horizon: int, num_paths: int, seed=None,
         readout_every: int = 1, aux_draws: int = 1, b_shift: int = 0):
    """Wrap a frozen forecaster's predictions at ``queries`` with a Variational Wrapper uncertainty distribution.

    Parameters
    ----------
    forecaster : callable ``forecaster(context, inputs)``
        Returns the predictive distribution at each input of the list ``inputs`` given ``context``:
        Gaussian family -> ``(mean, variance)`` arrays of shape (len(inputs),); categorical family -> an array
        (len(inputs), K) of probabilities in the order of ``family.classes``. It is never trained or modified here.
    context : any
        The observed context, passed unchanged to ``forecaster`` and ``continuation``. It is never modified.
    queries : sequence
        Query inputs. Results have the query axis first.
    family : "gaussian" | Gaussian(...) | Categorical(classes=[...])
    continuation : Continuation
        Continuation input law and context augmentation (required for the full wrapper).
    scale : float | FixedScale | RelativeDispersionScale
        Scale c of the step sizes. A float means FixedScale(c). There is no universal default.
    horizon : int
        Number of continuation steps H per path.
    num_paths : int
        Number of independent continuation paths P.
    seed : int or None
        Seed of the wrapper's random streams. With a stochastic forecaster the seed alone does not make a run reproducible.
    readout_every : int
        Read the queries out (= one wrapper update) at steps 0, e, 2e, ..., H; H must be a multiple of e. J = H / e + 1.
    aux_draws : int
        Independent auxiliary-outcome sequences per path (no extra model calls); the wrapper law has P * aux_draws atoms.
    b_shift : 0 or 1
        Step-size schedule term b_j = log(e + n + j + b_shift); 0 = the schedule of the paper (default), 1 = b_j shifted by
        one step. A convention switch, not a tuning parameter.
    """
    fam = _as_family(family)
    sc = as_scale(scale)
    horizon = _int("horizon", horizon, 0)
    num_paths = _int("num_paths", num_paths, 1)
    readout_every = _int("readout_every", readout_every, 1)
    aux_draws = _int("aux_draws", aux_draws, 1)
    if b_shift not in (0, 1):
        raise ValueError("b_shift must be 0 or 1")
    if horizon % readout_every:
        raise ValueError("horizon must be a multiple of readout_every")
    queries = list(queries)
    if not queries:
        raise ValueError("queries must contain at least one input")
    n = _int("context_size(context)", continuation.context_size(context), 0)

    calls = 0

    def predict(ctx, inputs):
        nonlocal calls
        calls += 1
        return fam.check_prediction(forecaster(ctx, inputs), len(inputs))

    initial = predict(context, queries)
    root, streams = path_streams(seed, num_paths)
    paths = [np.stack([initial] + simulate_path(predict, fam, context, queries, continuation, horizon, readout_every,
                                                rng_input, rng_outcome))
             for rng_input, rng_outcome, _ in streams]
    readouts = np.moveaxis(np.stack(paths), 2, 0)                      # (Q, P, J, ...)
    schedule = {"horizon": horizon, "readout_every": readout_every,
                "readout_steps": list(range(0, horizon + 1, readout_every)), "num_model_evaluations": calls}
    return _finish(fam, sc, readouts, n, root, [s[2] for s in streams], aux_draws, b_shift, schedule)


def wrap_readouts(readouts, *, family, n: int, scale, seed=None, aux_draws: int = 1, b_shift: int = 0):
    """Run the wrapper on recorded forecaster readouts (no model calls).

    readouts : Gaussian -> ``(mean, variance)`` arrays of shape (Q, P, J); categorical -> probabilities (Q, P, J, K).
        Index j = 0 must be the shared initial prediction (identical across paths); index J - 1 is the terminal readout.
    n : size of the observed context. The other arguments are as in :func:`wrap`. With the same seed and the readouts that
    :func:`wrap` produced, the result is identical to that of :func:`wrap`.
    """
    fam = _as_family(family)
    sc = as_scale(scale)
    n = _int("n", n, 0)
    aux_draws = _int("aux_draws", aux_draws, 1)
    if b_shift not in (0, 1):
        raise ValueError("b_shift must be 0 or 1")
    if isinstance(fam, Gaussian):
        mean, variance = (np.asarray(a, dtype=float) for a in readouts)
        if mean.ndim != 3 or mean.shape != variance.shape:
            raise ValueError("Gaussian readouts must be (mean, variance) arrays of the same shape (Q, P, J)")
        arr = fam.check_prediction((mean.ravel(), variance.ravel()), mean.size).reshape(mean.shape + (2,))
    else:
        p = np.asarray(readouts, dtype=float)
        if p.ndim != 4:
            raise ValueError("categorical readouts must have shape (Q, P, J, K)")
        arr = fam.check_prediction(p.reshape(-1, p.shape[-1]), p.size // p.shape[-1]).reshape(p.shape)
    if not np.array_equal(arr[:, :, 0], np.broadcast_to(arr[:, :1, 0], arr[:, :, 0].shape)):
        raise ValueError("readout j = 0 must be the shared initial prediction (identical across paths)")
    root, streams = path_streams(seed, arr.shape[1])
    schedule = {"horizon": None, "readout_every": None, "readout_steps": None, "num_model_evaluations": None}
    return _finish(fam, sc, arr, n, root, [s[2] for s in streams], aux_draws, b_shift, schedule)


def _finish(fam, sc, readouts, n, root, aux_streams, M, b_shift, schedule):
    Q, P, J = readouts.shape[:3]
    weights = np.full(P * M, 1.0 / (P * M))
    meta = {"family": fam.name, **schedule, "num_updates": J, "num_paths": P, "aux_draws": M, "num_atoms": P * M,
            "context_size": n, "step_size": "gamma_j = c * min(1, sqrt(b_j / tr Lambda_j)) / (n + j + 1)",
            "b_shift": b_shift, "seed": root.entropy,
            "random_streams": "SeedSequence(seed).spawn(num_paths); each path spawns (input, outcome, auxiliary)",
            "version": VERSION}
    if isinstance(fam, Gaussian):
        if isinstance(sc, RelativeDispersionScale):
            raise ValueError("RelativeDispersionScale is defined for the categorical family only; use FixedScale")
        mean, variance = readouts[..., 0], readouts[..., 1]
        xi = np.stack([g.standard_normal((Q, J, M)) for g in aux_streams], axis=1)     # (Q, P, J, M)
        h, kappa, hits = gau.run(mean, variance, xi, n, sc.c, fam, b_shift)
        meta.update(gaussian_update=fam.update, scale={"rule": "fixed", "c": sc.c})
        if fam.update == "projection":
            meta.update(precision_floor=fam.precision_floor, projection_activations=hits,
                        projection_opportunities=Q * P * J * M)
        return GaussianResult(initial_mean=mean[:, 0, 0], initial_variance=variance[:, 0, 0],
                              resampling_mean=mean[:, :, -1], resampling_variance=variance[:, :, -1],
                              mean_samples=(h / kappa).reshape(Q, P * M), precision_samples=kappa.reshape(Q, P * M),
                              weights=weights, metadata=meta)
    ref = fam.reference_index
    floored = cat.floor_probabilities(readouts, fam.prob_floor)
    u = np.stack([g.random((Q, J, M)) for g in aux_streams], axis=1)                 # (Q, P, J, M)
    z = cat.sample_classes(floored, u)
    U = cat.unit_increments(floored, z, n, ref, b_shift).reshape(Q, P * M, -1)
    lam0 = cat.natural_parameters(floored[:, 0, 0], ref)
    if isinstance(sc, RelativeDispersionScale):
        terminal = cat.natural_parameters(floored[:, :, -1], ref)
        c, d_eta, d_u = relative_dispersion_scale(U, weights, terminal, sc.rho)
        scale_meta = {"rule": "relative-dispersion", "rho": sc.rho, "c": c.tolist(),
                      "terminal_dispersion": d_eta.tolist(), "unit_dispersion": d_u.tolist()}
    else:
        c = np.full(Q, sc.c)
        scale_meta = {"rule": "fixed", "c": sc.c}
    meta.update(classes=list(fam.classes), reference=fam.reference, prob_floor=fam.prob_floor, scale=scale_meta)
    return CategoricalResult(classes=fam.classes, reference=fam.reference, initial_probs=readouts[:, 0, 0],
                             resampling_probs=readouts[:, :, -1], natural_samples=lam0[:, None, :] + c[:, None, None] * U,
                             weights=weights, metadata=meta)
