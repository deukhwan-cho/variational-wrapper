"""Quickstart: wrap a small deterministic Gaussian forecaster (CPU only; no weights, downloads, training or API keys)."""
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
