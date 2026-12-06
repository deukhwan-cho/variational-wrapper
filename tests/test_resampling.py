"""Predictive resampling: context preservation, continuation vs auxiliary outcomes, seeds and independent streams."""
import numpy as np

import variational_wrapper as vw
from toy_models import CLASSES, classification_data, kernel_classifier, kernel_regression, regression_data


class Recorder:
    """Wraps a forecaster and records every context it receives."""

    def __init__(self, forecaster):
        self.forecaster, self.contexts = forecaster, []

    def __call__(self, context, inputs):
        self.contexts.append((np.array(context[0]), np.array(context[1])))
        return self.forecaster(context, inputs)


def run(forecaster=kernel_regression, data=None, family="gaussian", **kw):
    args = dict(family=family, continuation=vw.tabular_continuation(), scale=1.0, horizon=6, num_paths=5, seed=11)
    args.update(kw)
    queries = args.pop("queries", [-0.5, 0.25, 1.0])
    return vw.wrap(forecaster, data if data is not None else regression_data(), queries, **args)


def test_original_context_is_not_modified():
    X, y = regression_data()
    X0, y0 = X.copy(), y.copy()
    rec = Recorder(kernel_regression)
    run(rec, (X, y))
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
    for Xs, ys in rec.contexts:                                    # every context extends the observed one
        np.testing.assert_array_equal(Xs[:20], X0)
        np.testing.assert_array_equal(ys[:20], y0)


def test_forecaster_only_sees_continuation_observations():
    rec = Recorder(kernel_regression)
    res = run(rec, horizon=6, num_paths=5)
    sizes = sorted({len(ys) for _, ys in rec.contexts})
    assert sizes == list(range(20, 27))                             # n, n+1, ..., n+H: no auxiliary outcomes appended
    assert res.metadata["num_model_evaluations"] == len(rec.contexts) == 1 + 5 * (6 + 1)


def test_auxiliary_outcomes_do_not_change_the_continuation():
    recs = [Recorder(kernel_classifier) for _ in range(3)]
    fam = vw.Categorical(CLASSES)
    results = [run(recs[0], classification_data(), fam, scale=0.0),
               run(recs[1], classification_data(), fam, scale=8.0),
               run(recs[2], classification_data(), fam, scale=8.0, aux_draws=4)]
    for rec in recs[1:]:
        assert len(rec.contexts) == len(recs[0].contexts)
        for (Xa, ya), (Xb, yb) in zip(recs[0].contexts, rec.contexts):
            np.testing.assert_array_equal(Xa, Xb)
            np.testing.assert_array_equal(ya, yb)
    for res in results[1:]:
        np.testing.assert_array_equal(res.resampling_probs, results[0].resampling_probs)
    assert results[2].natural_samples.shape[1] == 4 * results[1].natural_samples.shape[1]


def test_wrap_equals_wrapper_on_recorded_readouts():
    class Readouts:
        def __init__(self):
            self.rows = []

        def __call__(self, context, inputs):
            out = kernel_regression(context, inputs)
            self.rows.append((len(context[1]), out))
            return out

    rec = Readouts()
    res = run(rec, horizon=4, num_paths=3, seed=5)
    initial = rec.rows[0][1]
    mean = np.empty((3, 3, 5))
    var = np.empty((3, 3, 5))
    calls = iter(rec.rows[1:])
    for p in range(3):
        mean[:, p, 0], var[:, p, 0] = initial
        for step in range(5):
            size, (m, v) = next(calls)
            if step >= 1:                                         # steps 1..3 read [x_new] + queries, step 4 reads queries
                mean[:, p, step], var[:, p, step] = (m[1:], v[1:]) if step < 4 else (m, v)
    again = vw.wrap_readouts((mean, var), family="gaussian", n=20, scale=1.0, seed=5)
    np.testing.assert_array_equal(again.mean_samples, res.mean_samples)
    np.testing.assert_array_equal(again.precision_samples, res.precision_samples)


def test_same_seed_reproduces_and_different_seed_differs():
    a, b, c = run(seed=3), run(seed=3), run(seed=4)
    np.testing.assert_array_equal(a.mean_samples, b.mean_samples)
    np.testing.assert_array_equal(a.resampling_mean, b.resampling_mean)
    assert not np.array_equal(a.mean_samples, c.mean_samples)
    d = run(seed=None)
    e = run(seed=d.metadata["seed"])
    np.testing.assert_array_equal(d.mean_samples, e.mean_samples)


def test_input_stream_is_independent_of_outcome_law():
    def inputs_drawn(forecaster):
        seen = []

        def sampler(context, rng):
            x = rng.uniform(-2, 2)
            seen.append(x)
            return x
        base = vw.tabular_continuation()
        cont = vw.Continuation(sampler, base.append_observation, base.context_size)
        vw.wrap(forecaster, regression_data(), [0.0], family="gaussian", continuation=cont, scale=1.0, horizon=5,
                num_paths=4, seed=9)
        return seen

    def wider(context, inputs):
        m, v = kernel_regression(context, inputs)
        return m + 1.0, 10.0 * v
    assert inputs_drawn(kernel_regression) == inputs_drawn(wider)


def test_adding_queries_does_not_change_existing_query_results():
    one = run(queries=[0.25])
    two = run(queries=[0.25, 1.7])
    # identical random draws; only the forecaster's batched arithmetic (BLAS) may differ in the last bit
    np.testing.assert_allclose(one.mean_samples[0], two.mean_samples[0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(one.precision_samples[0], two.precision_samples[0], rtol=1e-12)


def test_readout_schedule_horizon_versus_number_of_updates():
    res = run(horizon=8, readout_every=4, num_paths=2)
    assert res.metadata["horizon"] == 8
    assert res.metadata["readout_steps"] == [0, 4, 8]
    assert res.metadata["num_updates"] == 3
    assert res.metadata["num_model_evaluations"] == 1 + 2 * (8 + 1)
    zero = run(horizon=0, num_paths=2)
    assert zero.metadata["num_updates"] == 1 and zero.metadata["num_model_evaluations"] == 1
