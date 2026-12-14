# Connecting your own forecaster

`vw.wrap` needs three things from you: a forecaster callable, a continuation policy and a family. Nothing in the
package has to be modified.

## Forecaster

```text
forecaster(context, inputs) -> (mean, variance)      # Gaussian family
forecaster(context, inputs) -> probabilities         # Categorical family, shape (len(inputs), K)
```

- `context`: whatever object your model conditions on (arrays, a tuple of pairs, a prompt state, ...). It is passed
  through unchanged.
- `inputs`: a Python list of inputs (the package prepends the continuation input to the queries when both are needed).
- Return value
  - Gaussian family: a pair `(mean, variance)` of arrays with shape `(len(inputs),)`. Return the **variance**; if your
    model outputs a standard deviation, square it. Variances must be strictly positive.
  - Categorical family: an array `(len(inputs), K)` of probabilities whose columns follow `Categorical(classes=...)`.
    Rows must be finite, non-negative and sum to 1 within 1e-6 (renormalize inside your forecaster if the model rounds
    its outputs). Map classes that your model does not output to probability 0; the readout floor handles them.
- The prediction for an input must not depend on which other inputs are in the same call.
- The callable must not train or modify the model. If your model object stores the context when called (for example
  `fit(X, y)` in an in-context learner such as TabPFN), that stored state is overwritten on every call; the weights are
  not changed.

## Continuation policy

```text
vw.Continuation(sample_next_input, append_observation, context_size)
```

- `sample_next_input(context, rng)` draws the next input of a continuation. This is a modeling choice: the empirical
  distribution of observed inputs (`vw.tabular_continuation()`), a known input domain
  (`vw.tabular_continuation(input_sampler=...)`), or a pool of unlabelled inputs you consider representative. Use only
  the provided `rng` so that runs are reproducible.
- `append_observation(context, x, y)` returns a **new** context containing `(x, y)`. Never modify `context` in place.
  The outcome `y` is drawn from the forecaster's own predictive at `x` (a class label from `classes`, or a real number).
- `context_size(context)` returns the number of observations; the step-size schedule uses the observed size n.

The continuation outcomes are forecaster-generated pseudo-observations, not data. The auxiliary outcomes used by the
wrapper updates are drawn separately and are never appended.

## Family and scale

- `family="gaussian"` (or `vw.Gaussian(update=...)`) for `(mean, variance)` outputs; `vw.Categorical(classes,
  reference=None)` for probability vectors. The class order you pass is the column order your forecaster must return.
- `scale` is required and has no default. Pass a number (or `vw.FixedScale(c)`) chosen before the run, for example on
  held-out data; `scale=0` returns the initial prediction unchanged. `vw.RelativeDispersionScale(rho)` is a
  bank-dependent alternative for categorical outputs, computed per query from its own continuation paths (see
  [method.md](method.md), Section 4).

## Reading the result

`result.predictive_*` describe the predictive mixture (a future outcome); `result.parameter_interval(s)` and the atom
arrays describe the distribution over the forecaster's predictive parameters; `result.initial_*` is the forecaster's
own prediction on the observed context. See the table in the README.

## Cost

A run with `horizon >= 1` makes `1 + num_paths * (horizon + 1)` forecaster calls: one on the observed context, then per
path one call per continuation step (which also reads the queries at readout steps) and one final readout. With
`horizon = 0` only the initial call is made. `readout_every` reduces the
number of wrapper updates, not the number of calls. `aux_draws` adds atoms without extra calls. The number is known
before the run, so a budget can be checked up front. If each forecaster call is one request to a paid service, this is
the number of requests; the number of inputs per call varies (one continuation input, the queries, or both), so a
service that bills per question needs its own count (see `examples/jev_example.py`, which enforces a hard request cap).

## Recorded readouts

If you produce continuation paths yourself, pass the query readouts to `vw.wrap_readouts`:

```text
vw.wrap_readouts((means, variances), family="gaussian", n=n_observed, scale=c, seed=0)   # (Q, P, J) each
vw.wrap_readouts(probabilities, family=vw.Categorical(classes), n=n_observed, scale=c)  # (Q, P, J, K)
```

Readout `j = 0` must be the shared prediction on the observed context.

## Reproducibility

With a deterministic forecaster, the same `seed` gives the same result. If the forecaster is itself random (sampling,
ensembling with random seeds, a remote service), the wrapper's seed controls only the wrapper's own randomness.
