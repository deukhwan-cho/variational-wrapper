"""Result semantics: predictive mixture versus parameter law; weights; intervals."""
import numpy as np
import pytest

import variational_wrapper as vw
from variational_wrapper import categorical as cat
from variational_wrapper.distributions import gaussian_mixture_cdf, weighted_quantile
from toy_models import CLASSES, classification_data, kernel_classifier, kernel_regression, regression_data


@pytest.fixture(scope="module")
def gauss():
    return vw.wrap(kernel_regression, regression_data(), [0.0, 1.5, 3.0], family="gaussian",
                   continuation=vw.tabular_continuation(), scale=2.0, horizon=16, num_paths=64, seed=0, aux_draws=2)


@pytest.fixture(scope="module")
def categ():
    return vw.wrap(kernel_classifier, classification_data(), [-1.0, 0.0, 1.5], family=vw.Categorical(CLASSES),
                   continuation=vw.tabular_continuation(), scale=8.0, horizon=16, num_paths=64, seed=0)


def test_weights_and_shapes(gauss, categ):
    assert gauss.mean_samples.shape == gauss.precision_samples.shape == (3, 128)
    assert gauss.resampling_mean.shape == (3, 64)
    assert categ.natural_samples.shape == (3, 64, 2) and categ.probability_samples.shape == (3, 64, 3)
    for res in (gauss, categ):
        assert res.weights.shape == (res.metadata["num_atoms"],)
        np.testing.assert_allclose(res.weights.sum(), 1.0)


def test_gaussian_mixture_moments(gauss):
    w, m, k = gauss.weights, gauss.mean_samples, gauss.precision_samples
    np.testing.assert_allclose(gauss.predictive_mean, (w * m).sum(1))
    np.testing.assert_allclose(gauss.predictive_variance, (w * (1 / k + m ** 2)).sum(1) - gauss.predictive_mean ** 2,
                               rtol=1e-10)


def test_gaussian_predictive_quantiles_invert_the_mixture_cdf(gauss):
    levels = np.array([0.05, 0.5, 0.95])
    q = gauss.predictive_quantiles(levels)
    F = gaussian_mixture_cdf(q, gauss.mean_samples, gauss.precision_samples, gauss.weights)
    np.testing.assert_allclose(F, np.broadcast_to(levels, F.shape), atol=1e-10)
    assert np.all(np.diff(q, axis=1) > 0)


def test_parameter_interval_differs_from_outcome_interval(gauss):
    par = gauss.parameter_interval(0.9)
    out = gauss.predictive_interval(0.9)
    assert np.all(par[:, 1] - par[:, 0] < out[:, 1] - out[:, 0])  # mean-parameter uncertainty < outcome uncertainty
    np.testing.assert_array_equal(par, weighted_quantile(gauss.mean_samples, gauss.weights, [0.05, 0.95]))


def test_categorical_predictive_is_mixture_not_softmax_of_mean(categ):
    mix = categ.predictive_probs
    np.testing.assert_allclose(mix, np.einsum("a,qak->qk", categ.weights, categ.probability_samples))
    plug_in = cat.probabilities(np.einsum("a,qad->qd", categ.weights, categ.natural_samples), 2)
    assert np.max(np.abs(mix - plug_in)) > 1e-3
    np.testing.assert_allclose(mix.sum(1), 1.0)


def test_categorical_component_intervals(categ):
    iv = categ.parameter_intervals(0.9)
    assert iv.shape == (3, 3, 2)
    assert np.all(iv[..., 0] <= iv[..., 1]) and np.all(iv >= 0) and np.all(iv <= 1)


def test_weighted_quantile_uses_weights():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    w = np.array([0.7, 0.1, 0.1, 0.1])
    np.testing.assert_array_equal(weighted_quantile(x, w, [0.5, 0.7, 0.75, 0.95]), [0.0, 0.0, 1.0, 3.0])
    with pytest.raises(ValueError):
        weighted_quantile(x, w, [1.0])
