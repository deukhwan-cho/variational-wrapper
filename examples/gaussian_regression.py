"""Gaussian regression: projection vs domain-preserving wrappers, and predictive mixture vs mean-parameter uncertainty.

The forecaster is a fixed kernel smoother (no training). Queries inside and outside the data range show how the
wrapper's uncertainty depends on how much the forecaster's prediction moves when the context is extended.
"""
import numpy as np

import variational_wrapper as vw


def forecaster(context, inputs):
    X, y = context
    x = np.asarray(inputs, dtype=float)
    w = np.exp(-0.5 * ((x[:, None] - X[None, :]) / 0.4) ** 2)
    s = w.sum(axis=1)
    return (w @ y) / (1.0 + s), 0.04 + 0.5 / (1.0 + s)


rng = np.random.default_rng(1)
X = rng.uniform(-3.0, 1.0, size=30)
y = np.sin(2 * X) + 0.2 * rng.standard_normal(30)
queries = [-2.0, 0.0, 2.0]
# Continuation input law: uniform on the input domain [-3, 3] (a user choice; see docs/custom_model.md).
continuation = vw.tabular_continuation(input_sampler=lambda rng: rng.uniform(-3.0, 3.0))

for update in ("projection", "domain-preserving"):
    res = vw.wrap(forecaster, (X, y), queries, family=vw.Gaussian(update), continuation=continuation, scale=2.0,
                  horizon=64, num_paths=200, seed=0)
    print(f"\n== {update} wrapper (scale c = 2.0, H = 64, P = 200) ==")
    print("query                     ", queries)
    print("initial mean / std        ", res.initial_mean.round(3), np.sqrt(res.initial_variance).round(3))
    print("predictive mixture mean   ", res.predictive_mean.round(3))
    print("predictive mixture std    ", np.sqrt(res.predictive_variance).round(3))
    print("90% outcome interval      ", res.predictive_interval(0.9).round(2).tolist())
    print("90% mean-parameter interval", res.parameter_interval(0.9).round(2).tolist())
    if update == "projection":
        meta = res.metadata
        print(f"projection active in {meta['projection_activations']} of {meta['projection_opportunities']} updates")

# Plain predictive resampling (no wrapper): the forecaster's own terminal predictives along the same paths.
spread = np.std(res.resampling_mean, axis=1)
print("\nstd of the forecaster's terminal predictive mean across paths:", spread.round(3))
