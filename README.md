# Variational Wrapper

A lightweight Python library for uncertainty quantification with frozen probabilistic forecasters.

Variational Wrapper constructs query-specific uncertainty distributions through predictive resampling and auxiliary
variational updates. It only evaluates the wrapped forecaster; the forecaster is not retrained during inference.
This package implements the method of the paper *Variational Wrapper for Predictive Resampling* (Deukhwan Cho,
Yejoon Yoon, Mohammad Emtiyaz Khan and Juho Lee, 2026, [arXiv:2612.26240](https://arxiv.org/abs/2612.26240)); see
[Citation](#citation).

**Why use it?**

- Your model already returns a predictive distribution (a Gaussian mean and variance, or class probabilities), and you
  want to know how much that prediction itself could change as more data arrives.
- The model is a black box to the package: a neural process, a tabular in-context learner, or a remote probability
  service can be plugged in through one callback, without changing its weights or the package's source.
- You get both a predictive distribution for future outcomes and a distribution over the predictive parameters.

## What is Variational Wrapper?

Many forecasters (neural processes, prior-fitted networks such as TabPFN, LLM-based probability services) return a
single predictive distribution for a query, for example a Gaussian mean and variance or a vector of class
probabilities. Variational Wrapper turns that single prediction into a *distribution over predictive distributions*:

1. **Predictive resampling.** The forecaster is rolled forward on its own predictions: a new input is drawn from a
   continuation law you choose, its outcome is drawn from the forecaster's predictive, the context is extended, and the
   forecaster is evaluated again. This is repeated for a finite horizon along many independent paths.
2. **Auxiliary variational updates.** Along each path, a wrapper distribution in the same exponential family as the
   forecaster's output starts at the forecaster's initial prediction and is updated with Fisher-preconditioned,
   conditionally centered score steps computed from the forecaster's readouts at the query. The auxiliary outcomes used
   for these updates are never fed back to the forecaster.

The result is a weighted set of terminal wrapper distributions (the parameter law) and their mixture (a predictive
distribution for a future outcome).

**What models can I use?** Any forecaster you can call as `forecaster(context, inputs)` that returns, for each input,
either a Gaussian `(mean, variance)` or a probability vector over a fixed set of classes, and that can be re-evaluated
on an extended context. You also need a continuation policy (how to draw future inputs and append observations). The
wrapped forecaster receives no additional training during wrapper execution, and its weights and your context are
never modified.

## Installation

The package is not on PyPI. Install from a clone of the repository (Python >= 3.10; dependencies: NumPy and SciPy):

```bash
git clone https://github.com/deukhwan-cho/variational-wrapper.git
cd variational-wrapper
python -m pip install .
python examples/quickstart.py
```

To run the tests: `python -m pip install ".[test]"` and `python -m pytest`.

Tested on Linux with Python 3.10, 3.11, 3.12 and 3.13 (NumPy 1.23.5, 2.2.6, 2.4.6 and 2.5.5; SciPy 1.9.3, 1.15.3, 1.17.1 and 1.18.1).
Other operating systems have not been tested.

## Quickstart

This example runs on a CPU in about a second and needs no weights, downloads, training or API keys
(it is `examples/quickstart.py`). It makes 217 forecaster calls; the small horizon and path count are for
illustration, not tuned for accuracy.

```python
import numpy as np

import variational_wrapper as vw


# 1. A small frozen forecaster: predictive mean and VARIANCE at each input, given the context (X, y).
def forecaster(context, inputs):
    X, y = context
    x = np.asarray(inputs, dtype=float)
    w = np.exp(-0.5 * ((x[:, None] - X[None, :]) / 0.3) ** 2)
    mean = (w @ y) / (1.0 + w.sum(axis=1))
    variance = 0.05 + 1.0 / (1.0 + w.sum(axis=1))
    return mean, variance


rng = np.random.default_rng(0)
X = rng.uniform(-2.0, 2.0, size=20)
y = np.sin(X) + 0.2 * rng.standard_normal(20)

# 2. A continuation policy: future inputs are resampled from the observed (and imputed) inputs, and each
#    simulated (x, y) pair is appended to a copy of the context. The original (X, y) is never modified.
continuation = vw.tabular_continuation()

# 3. Wrapper configuration and 4. run.
result = vw.wrap(
    forecaster,
    context=(X, y),
    queries=[0.0, 1.5, 3.0],
    family="gaussian",
    continuation=continuation,
    scale=1.0,       # step-size multiplier c; choose it on held-out data for real use
    horizon=8,       # continuation steps per path
    num_paths=24,    # independent continuation paths
    seed=0,
)

# 5. Predictive mixture: uncertainty about a future outcome at each query.
print("initial mean        ", result.initial_mean.round(3) + 0.0)
print("predictive mean     ", result.predictive_mean.round(3) + 0.0)
print("predictive std      ", np.sqrt(result.predictive_variance).round(3))
print("90% outcome interval\n", result.predictive_interval(0.9).round(3))

# 6. Parameter law: uncertainty about the forecaster's predictive mean parameter.
print("90% interval for the mean parameter\n", result.parameter_interval(0.9).round(3))
print("model evaluations   ", result.metadata["num_model_evaluations"])
```

### What does the result mean?

Every array has the query axis first.

| Field / method | Meaning |
|---|---|
| `initial_mean`, `initial_variance` (Gaussian); `initial_probs` (categorical) | the forecaster's prediction on the observed context |
| `resampling_mean`, `resampling_variance`; `resampling_probs` | the forecaster's own predictive at the end of each continuation path (plain predictive resampling) |
| `mean_samples`, `precision_samples`; `natural_samples`, `probability_samples` | terminal wrapper parameters, one per atom (the parameter law) |
| `weights` | atom weights (they sum to 1) |
| `predictive_mean`, `predictive_variance`, `predictive_quantiles()`, `predictive_interval()`; `predictive_probs` | the predictive mixture of the wrapper atoms: uncertainty about a **future outcome** |
| `parameter_interval()` (Gaussian mean parameter); `parameter_intervals()` (each class probability) | uncertainty about the **predictive parameters** |
| `metadata` | horizon, readout steps, number of updates, paths, model evaluations, scale configuration, seed, family, classes |

Parameter intervals and outcome intervals answer different questions. Categorical `parameter_intervals` are marginal,
per-class intervals, not a joint region for the probability vector. The horizon `H` (continuation steps) and the number
of wrapper updates `J` (readouts at steps 0, e, 2e, ..., H) are different quantities; both are in `metadata`.

Several queries in one call share the continuation paths (the forecaster is read at every query along the same paths)
and each query gets its own auxiliary draws. The results are per-query (marginal) distributions; the package does not
construct or calibrate a joint distribution across queries.

## Use Your Own Forecaster

You provide a callable and a continuation policy; the package's source does not change.

```python
import numpy as np

import variational_wrapper as vw

CLASSES = ("low", "normal", "urgent")


def forecaster(context, inputs):
    """Return an array (len(inputs), 3) of probabilities in the order of CLASSES. Context: tuple of (text, label)."""
    rows = []
    for text in inputs:
        votes = np.ones(3)
        for past_text, label in context:
            votes[CLASSES.index(label)] += len(set(text.split()) & set(past_text.split()))
        rows.append(votes / votes.sum())
    return np.array(rows)


pool = ("export is slow", "data loss after sync", "question about plans")
continuation = vw.Continuation(
    sample_next_input=lambda context, rng: pool[rng.integers(len(pool))],  # continuation input law
    append_observation=lambda context, x, y: context + ((x, y),),         # must return a NEW context
    context_size=len,                                                     # observed context size n
)

result = vw.wrap(
    forecaster,
    context=(("question about invoice", "low"), ("site outage", "urgent"), ("search is slow", "normal")),
    queries=["outage after sync"],
    family=vw.Categorical(CLASSES),        # explicit class support; reference class defaults to the last one
    continuation=continuation,
    scale=2.0,
    horizon=16,
    num_paths=64,
    seed=0,
)
print(result.predictive_probs, result.parameter_intervals(0.9))
```

Requirements, in short (details in [docs/custom_model.md](docs/custom_model.md)):

- Gaussian outputs are `(mean, variance)`, not standard deviations. Categorical outputs are probability vectors in a
  fixed class order that sum to 1.
- Predictions for several inputs in one call must equal predictions made one input at a time.
- The full wrapper requires a continuation policy: a meaningful law for future inputs and the ability to re-predict on
  an extended context. A model that only returns one probability, with no notion of context, cannot be wrapped this way.
- A run with `horizon >= 1` makes `1 + num_paths * (horizon + 1)` forecaster calls (with `horizon = 0`, only the initial
  call); the count is reported in `metadata["num_model_evaluations"]`.

**`wrap` or `wrap_readouts`?** `vw.wrap` connects your forecaster and continuation policy: it simulates the
continuation paths (predictive resampling), reads the forecaster at the queries along them, and runs the wrapper.
`vw.wrap_readouts` starts one step later: if you have already collected valid readouts of the forecaster at the queries
along continuation paths (for example from an expensive model run elsewhere), it applies the same wrapper to them
without calling the model again.

## Supported Predictive Families

| Family | Forecaster output | Wrapper | Options |
|---|---|---|---|
| `"gaussian"` / `vw.Gaussian(update="projection")` (P-Wrapper in the paper) | `(mean, variance)` | N(m, 1/kappa) with natural parameters (kappa m, -kappa/2); projection onto kappa >= floor * kappa_0 | `precision_floor=0.5` |
| `vw.Gaussian(update="domain-preserving")` (DP-Wrapper in the paper) | `(mean, variance)` | precision fixed at kappa_0, mean updated | |
| `vw.Categorical(classes, reference=None)` | probabilities, shape (n_inputs, K) | minimal log-ratio parameters relative to the reference class; binary is K = 2 | `prob_floor=1e-12` |

Scale: `scale=c` (or `vw.FixedScale(c)`) sets the step-size constant, chosen before the run, for example on held-out
calibration data as in the paper. `vw.RelativeDispersionScale(rho)` (categorical only) sets c per query relative to the
forecaster's own resampling dispersion. Because that c is computed from the query's own continuation paths, the original
martingale and asymptotic guarantees are not claimed for it; [docs/method.md](docs/method.md) shows how to compute such
a scale on calibration data and keep it fixed. Neither has a universally good value.
Other options of `vw.wrap`: `readout_every`, `aux_draws` (auxiliary sequences per path, no extra model calls) and
`b_shift` (step-size schedule convention; the default follows the paper). See [docs/method.md](docs/method.md).

## Examples

| File | What it shows | Runs offline |
|---|---|---|
| `examples/quickstart.py` | smallest complete example | yes |
| `examples/gaussian_regression.py` | projection vs domain-preserving; predictive mixture vs mean-parameter uncertainty | yes |
| `examples/categorical_prediction.py` | multiclass and binary prediction, component intervals, relative-dispersion scale | yes |
| `examples/custom_forecaster.py` | a black-box model with a tuple context and text inputs | yes |
| `examples/tnp_example.py` | adapter for a Transformer Neural Process you supply (stand-in model by default) | yes (stand-in) |
| `examples/tabpfn_example.py` | adapter for a scikit-learn style classifier such as an installed TabPFN (stand-in by default) | yes (stand-in) |
| `examples/jev_example.py` | adapter for a typed-probability service (mock service by default; live use needs your credentials) | yes (mock) |

The TNP, TabPFN and Jev examples were validated only with their offline stand-ins. No model weights ship with this
package, and the examples do not reproduce the authors' experiments (which used, for example, a fine-tuned TabPFN
checkpoint and trained TNP models that are not distributed).

## Important Notes

- Supports Gaussian and categorical predictive outputs, subject to the documented interface requirements.
- Requires a continuation policy for the full wrapper; the meaning of the result depends on that policy.
- Uncertainty quality depends on the forecaster, the continuation law and the scale configuration.
- The finite-horizon wrapper law is not an exact Bayesian posterior, and it does not make the forecaster itself coherent.
- Results for several queries are per-query marginals, not a calibrated joint distribution.
- With a stochastic forecaster, the `seed` alone does not make a run reproducible.

Read [docs/limitations.md](docs/limitations.md) before relying on the output.

## Citation

If you use this package, please cite the accompanying paper:

```bibtex
@misc{cho2026variational,
  title         = {Variational Wrapper for Predictive Resampling},
  author        = {Cho, Deukhwan and Yoon, Yejoon and Khan, Mohammad Emtiyaz and Lee, Juho},
  year          = {2026},
  eprint        = {2612.26240},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.26240}
}
```

Software citation metadata is in [CITATION.cff](CITATION.cff).

## License

MIT License. See [LICENSE](LICENSE).
