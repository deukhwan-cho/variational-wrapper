"""An independent custom forecaster: string inputs, tuple context, black-box callable, custom continuation."""
import numpy as np
import pytest

import variational_wrapper as vw

POOL = ("review-1", "review-2", "review-3", "review-4")


def urn_forecaster(context, inputs):
    """Beta(2, 2)-Bernoulli predictive P(yes | context); ignores the input text. Context: tuple of (input, label)."""
    yes = sum(label == "yes" for _, label in context)
    p = (2.0 + yes) / (4.0 + len(context))
    return np.tile([p, 1.0 - p], (len(inputs), 1))


def pool_continuation():
    return vw.Continuation(
        sample_next_input=lambda context, rng: POOL[rng.integers(len(POOL))],
        append_observation=lambda context, x, y: context + ((x, y),),
        context_size=len,
    )


CONTEXT = (("review-1", "yes"), ("review-2", "no"), ("review-3", "yes"))


def test_custom_categorical_forecaster_end_to_end():
    res = vw.wrap(urn_forecaster, CONTEXT, ["new review"], family=vw.Categorical(["yes", "no"]),
                  continuation=pool_continuation(), scale=1.0, horizon=12, num_paths=40, seed=0, readout_every=3)
    assert res.classes == ("yes", "no") and res.reference == "no"
    np.testing.assert_allclose(res.initial_probs, [[4 / 7, 3 / 7]])
    assert res.metadata["num_updates"] == 5 and res.metadata["readout_steps"] == [0, 3, 6, 9, 12]
    assert res.metadata["num_model_evaluations"] == 1 + 40 * 13
    assert np.all(np.isfinite(res.natural_samples))
    np.testing.assert_allclose(res.predictive_probs.sum(), 1.0)
    assert CONTEXT == (("review-1", "yes"), ("review-2", "no"), ("review-3", "yes"))


def test_custom_gaussian_forecaster_normal_normal_model():
    def forecaster(context, inputs):                                  # conjugate normal mean, unit noise
        k = len(context)
        mean = sum(context) / (1.0 + k)
        return np.full(len(inputs), mean), np.full(len(inputs), 1.0 + 1.0 / (1.0 + k))
    cont = vw.Continuation(lambda ctx, rng: None, lambda ctx, x, y: ctx + (y,), len)
    res = vw.wrap(forecaster, (0.3, -0.1, 0.8), [None], family="gaussian", continuation=cont, scale=1.0, horizon=10,
                  num_paths=50, seed=2)
    assert res.mean_samples.shape == (1, 50)
    assert np.all(res.precision_samples > 0)


def test_helpful_errors_for_wrong_outputs():
    def bad_shape(context, inputs):
        return np.full((len(inputs), 3), 1 / 3)
    with pytest.raises(ValueError, match="columns in the order of `classes`"):
        vw.wrap(bad_shape, CONTEXT, ["x"], family=vw.Categorical(["yes", "no"]), continuation=pool_continuation(),
                scale=1.0, horizon=1, num_paths=1)
    with pytest.raises(ValueError, match="multiple of readout_every"):
        vw.wrap(urn_forecaster, CONTEXT, ["x"], family=vw.Categorical(["yes", "no"]), continuation=pool_continuation(),
                scale=1.0, horizon=5, num_paths=1, readout_every=2)
