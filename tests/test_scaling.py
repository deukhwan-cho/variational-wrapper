"""Scale configuration: step-size schedule, zero-scale identity, relative-dispersion rule parity."""
import json
from pathlib import Path

import numpy as np
import pytest

import variational_wrapper as vw
from variational_wrapper import categorical as cat
from variational_wrapper import scaling
from toy_models import CLASSES, classification_data, kernel_classifier, kernel_regression, regression_data

REF = json.loads((Path(__file__).parent / "fixtures" / "reference_values.json").read_text())


def test_step_size_schedule_both_conventions():
    tr = np.array([0.5, 4.0, 40.0, 400.0])
    n, j = 9, np.arange(4)
    for shift in (0, 1):
        expected = np.minimum(1.0, np.sqrt(np.log(np.e + n + j + shift) / tr)) / (n + j + 1)
        np.testing.assert_allclose(scaling.unit_step_sizes(n, tr, shift), expected, rtol=1e-15)
    assert np.all(scaling.unit_step_sizes(n, tr) <= 1.0 / (n + j + 1))


def test_zero_scale_returns_the_initial_prediction():
    g = vw.wrap(kernel_regression, regression_data(), [0.0, 1.0], family="gaussian",
                continuation=vw.tabular_continuation(), scale=0.0, horizon=5, num_paths=6, seed=0)
    np.testing.assert_allclose(g.mean_samples, np.broadcast_to(g.initial_mean[:, None], g.mean_samples.shape),
                               rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(g.precision_samples, 1.0 / g.initial_variance[:, None] + 0 * g.precision_samples,
                               rtol=0)
    c = vw.wrap(kernel_classifier, classification_data(), [0.0, 1.0], family=vw.Categorical(CLASSES),
                continuation=vw.tabular_continuation(), scale=vw.FixedScale(0.0), horizon=5, num_paths=6, seed=0)
    lam0 = cat.natural_parameters(cat.floor_probabilities(c.initial_probs, 1e-12), 2)
    np.testing.assert_array_equal(c.natural_samples, np.broadcast_to(lam0[:, None, :], c.natural_samples.shape))
    np.testing.assert_allclose(c.predictive_probs, c.initial_probs, rtol=1e-12)


def test_relative_dispersion_matches_reference_rule():
    case = REF["relative_dispersion"]
    U = np.array(case["unit_atoms"])
    c, _, _ = scaling.relative_dispersion_scale(U[None], np.full(len(U), 1 / len(U)),
                                                np.array(case["terminal_natural"])[None], case["rho"])
    np.testing.assert_allclose(c, case["c"], rtol=1e-14)


def test_relative_dispersion_achieves_rho_and_is_recorded():
    rho = 2.5
    res = vw.wrap(kernel_classifier, classification_data(), [-1.0, 0.0, 1.5], family=vw.Categorical(CLASSES),
                  continuation=vw.tabular_continuation(), scale=vw.RelativeDispersionScale(rho), horizon=8,
                  num_paths=32, seed=1, aux_draws=2)
    lam_disp = scaling.mean_squared_deviation(res.natural_samples, res.weights)
    eta_T = cat.natural_parameters(cat.floor_probabilities(res.resampling_probs, 1e-12), 2)
    np.testing.assert_allclose(lam_disp / scaling.mean_squared_deviation(eta_T), rho, rtol=1e-10)
    meta = res.metadata["scale"]
    assert meta["rule"] == "relative-dispersion" and meta["rho"] == rho and len(meta["c"]) == 3


def test_scale_configuration_errors():
    with pytest.raises(ValueError):
        vw.FixedScale(-1.0)
    with pytest.raises(ValueError):
        vw.RelativeDispersionScale(0.0)
    with pytest.raises(TypeError):
        vw.wrap(kernel_regression, regression_data(), [0.0], family="gaussian", continuation=vw.tabular_continuation(),
                scale="auto", horizon=2, num_paths=2)
    with pytest.raises(ValueError, match="categorical family only"):
        vw.wrap(kernel_regression, regression_data(), [0.0], family="gaussian", continuation=vw.tabular_continuation(),
                scale=vw.RelativeDispersionScale(4.0), horizon=2, num_paths=2)
    with pytest.raises(ValueError, match="zero dispersion"):
        vw.wrap(kernel_classifier, classification_data(), [0.0], family=vw.Categorical(CLASSES),
                continuation=vw.tabular_continuation(), scale=vw.RelativeDispersionScale(4.0), horizon=0, num_paths=4)
