"""Categorical prediction: probability vectors, the wrapper's parameter law, binary case and the reference class."""
import numpy as np

import variational_wrapper as vw

CLASSES = ("low", "mid", "high")


def forecaster(context, inputs):
    """Kernel-weighted label frequencies with a pseudo-count; columns follow CLASSES."""
    X, y = context
    x = np.asarray(inputs, dtype=float)
    w = np.exp(-0.5 * ((x[:, None] - X[None, :]) / 0.5) ** 2)
    counts = np.stack([(w * (y == k)).sum(axis=1) for k in CLASSES], axis=1) + 0.5
    return counts / counts.sum(axis=1, keepdims=True)


rng = np.random.default_rng(2)
X = rng.uniform(-2.0, 2.0, size=25)
y = np.array(CLASSES)[np.digitize(X + 0.3 * rng.standard_normal(25), [-0.6, 0.6])]
queries = [-1.5, 0.0, 1.0]

res = vw.wrap(forecaster, (X, y), queries, family=vw.Categorical(CLASSES), continuation=vw.tabular_continuation(),
              scale=4.0, horizon=32, num_paths=128, seed=0)
print("classes:", res.classes, " reference class:", res.reference)
print("initial probabilities\n", res.initial_probs.round(3))
print("predictive mixture (mean of the atoms' probability vectors)\n", res.predictive_probs.round(3))
iv = res.parameter_intervals(0.9)
for q, query in enumerate(queries):
    parts = ", ".join(f"{k}: [{iv[q, i, 0]:.2f}, {iv[q, i, 1]:.2f}]" for i, k in enumerate(CLASSES))
    print(f"query {query:+.1f}  90% component intervals (marginal, not a joint region): {parts}")

# Binary prediction is the K = 2 case.
yb = np.where(y == "high", "yes", "no")


def binary(context, inputs):
    p = forecaster((context[0], np.where(context[1] == "yes", "high", "low")), inputs)
    return np.stack([p[:, 2], 1.0 - p[:, 2]], axis=1)


rb = vw.wrap(binary, (X, yb), queries, family=vw.Categorical(["yes", "no"]), continuation=vw.tabular_continuation(),
             scale=4.0, horizon=32, num_paths=128, seed=0)
print("\nbinary P(yes): initial", rb.initial_probs[:, 0].round(3), " predictive", rb.predictive_probs[:, 0].round(3))
print("90% interval of P(yes) under the parameter law:", rb.parameter_intervals(0.9)[:, 0].round(3).tolist())

# Scale set relative to the forecaster's own resampling dispersion, per query from its own paths; rho is a user choice.
rr = vw.wrap(forecaster, (X, y), queries, family=vw.Categorical(CLASSES), continuation=vw.tabular_continuation(),
             scale=vw.RelativeDispersionScale(rho=1.0), horizon=32, num_paths=128, seed=0)
print("\nrelative-dispersion scale (rho = 1): per-query c =", np.round(rr.metadata["scale"]["c"], 2).tolist())
