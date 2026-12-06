# Connecting your own forecaster

`vw.wrap` needs three things from you: a forecaster callable, a continuation policy and a family. Nothing in the
package has to be modified.

## Forecaster

```python
def forecaster(context, inputs):
    ...
```

- `context`: whatever object your model conditions on (arrays, a tuple of pairs, a prompt state, ...). It is passed
  through unchanged.
- `inputs`: a Python list of inputs (the package prepends the continuation input to the queries when both are needed).
- Return value
  - Gaussian family: a pair `(mean, variance)` of arrays with shape `(len(inputs),)`. Return the **variance**; if your
    model outputs a standard deviation, square it. Variances must be strictly positive.
  - Categorical family: an array `(len(inputs), K)` of probabilities whose columns follow `Categorical(classes=...)`.
    Rows must be finite, non-negative and sum to 1 within 1e-6 (renormalise inside your forecaster if the model rounds
    its outputs). Map classes that your model does not output to probability 0; the readout floor handles them.
- The prediction for an input must not depend on which other inputs are in the same call.
- The callable must not train or modify the model. If your model object stores the context when called (for example
  `fit(X, y)` in an in-context learner such as TabPFN), that stored state is overwritten on every call; the weights are
  not changed.

## Continuation policy

```python
vw.Continuation(sample_next_input, append_observation, context_size)
```

- `sample_next_input(context, rng)` draws the next input of a continuation. This is a modelling choice: the empirical
  distribution of observed inputs (`vw.tabular_continuation()`), a known input domain
  (`vw.tabular_continuation(input_sampler=...)`), or a pool of unlabelled inputs you consider representative. Use only
  the provided `rng` so that runs are reproducible.
- `append_observation(context, x, y)` returns a **new** context containing `(x, y)`. Never modify `context` in place.
  The outcome `y` is drawn from the forecaster's own predictive at `x` (a class label from `classes`, or a real number).
- `context_size(context)` returns the number of observations; the step-size schedule uses the observed size n.

The continuation outcomes are forecaster-generated pseudo-observations, not data. The auxiliary outcomes used by the
wrapper updates are drawn separately and are never appended.

## Cost

A run makes `1 + num_paths * (horizon + 1)` forecaster calls: one on the observed context, then per path one call per
continuation step (which also reads the queries at readout steps) and one final readout. `readout_every` reduces the
number of wrapper updates, not the number of calls. `aux_draws` adds atoms without extra calls.

## Recorded readouts

If you produce continuation paths yourself, pass the query readouts to `vw.wrap_readouts`:

```python
result = vw.wrap_readouts((means, variances), family="gaussian", n=len(observed), scale=1.0, seed=0)   # (Q, P, J) each
result = vw.wrap_readouts(probabilities, family=vw.Categorical(classes), n=len(observed), scale=1.0)  # (Q, P, J, K)
```

Readout `j = 0` must be the shared prediction on the observed context.

## Reproducibility

With a deterministic forecaster, the same `seed` gives the same result. If the forecaster is itself random (sampling,
ensembling with random seeds, a remote service), the wrapper's seed controls only the wrapper's own randomness.
