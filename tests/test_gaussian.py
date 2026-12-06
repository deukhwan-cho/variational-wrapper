"""Gaussian family: natural parameters, Fisher-preconditioned update, projection, domain-preserving update."""
import json
from pathlib import Path

import numpy as np
import pytest

import variational_wrapper as vw
from variational_wrapper import gaussian as gau

REF = json.loads((Path(__file__).parent / "fixtures" / "reference_values.json").read_text())


def explicit_update(h, kappa, mu, r, xi, gamma):
    """lambda + gamma Psi^{-1} S with Psi = Cov(T), T(y) = (y, y^2), built from first principles."""
    y = mu + np.sqrt(r) * xi
    psi = np.array([[r, 2 * mu * r], [2 * mu * r, 4 * mu * mu * r + 2 * r * r]])
    score = np.array([y - mu, y * y - (mu * mu + r)])
    lam = np.array([h, -0.5 * kappa]) + gamma * np.linalg.solve(psi, score)
    return lam[0], -2.0 * lam[1]


def test_natural_parameter_map_and_inverse():
    mean, var = np.array([-1.5, 0.0, 2.0]), np.array([0.3, 1.0, 4.0])
    h, lam2 = gau.natural_parameters(mean, var)
    np.testing.assert_allclose(h, mean / var)
    np.testing.assert_allclose(lam2, -0.5 / var)
    kappa = -2.0 * lam2
    np.testing.assert_allclose(h / kappa, mean, rtol=1e-15)
    np.testing.assert_allclose(1.0 / kappa, var, rtol=1e-15)


def test_fisher_inverse_is_inverse_covariance_of_sufficient_statistic():
    for mu, r in [(0.3, 0.7), (-2.0, 1.5), (5.0, 0.01)]:
        psi = np.array([[r, 2 * mu * r], [2 * mu * r, 4 * mu * mu * r + 2 * r * r]])
        np.testing.assert_allclose(gau.fisher_inverse(mu, r), np.linalg.inv(psi), rtol=1e-12)
        np.testing.assert_allclose(gau.fisher_trace(mu, r), np.trace(np.linalg.inv(psi)), rtol=1e-12)


def test_fisher_preconditioned_score_update_matches_first_principles():
    rng = np.random.default_rng(1)
    for _ in range(50):
        h, kappa, mu, r = rng.normal(), np.exp(rng.normal()), rng.normal(), np.exp(rng.normal())
        xi, gamma = rng.normal(), 0.05 * rng.random()
        h_new, k_new, _ = gau.projection_step(h, kappa, mu, r, xi, gamma, -np.inf)
        h_ref, k_ref = explicit_update(h, kappa, mu, r, xi, gamma)
        np.testing.assert_allclose([h_new, k_new], [h_ref, k_ref], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("key", ["gaussian_projection", "gaussian_domain_preserving"])
def test_recursion_matches_reference_implementation(key):
    case = REF[key]
    fam = vw.Gaussian(case["update"], case["floor"])
    h, kappa, _ = gau.run(np.array(case["mean"]), np.array(case["variance"]), np.array(case["xi"])[..., None],
                          case["n"], case["c"], fam)
    np.testing.assert_allclose(h[:, 0], case["h"], rtol=1e-13, atol=0)
    np.testing.assert_allclose(kappa[:, 0], case["kappa"], rtol=1e-13, atol=0)


def test_projection_keeps_precision_above_floor_and_leaves_h_free():
    rng = np.random.default_rng(2)
    mu, r = rng.normal(size=(200, 30)), np.exp(rng.normal(-1, 0.5, (200, 30)))
    xi = rng.standard_normal((200, 30, 1))
    fam = vw.Gaussian("projection", 0.5)
    h, kappa, hits = gau.run(mu, r, xi, n=2, c=40.0, family=fam)
    assert hits > 0
    assert np.all(kappa >= 0.5 / r[:, :1] - 1e-12)
    # one step: projection changes kappa only
    h1, k1, active = gau.projection_step(1.0, 1.0, 0.0, 1.0, 2.0, 5.0, 0.5)
    h_raw, k_raw = explicit_update(1.0, 1.0, 0.0, 1.0, 2.0, 5.0)
    assert active and k1 == 0.5 and np.isclose(h1, h_raw)


def test_projection_matches_unprojected_update_when_floor_is_inactive():
    h, k, active = gau.projection_step(0.4, 2.0, 0.1, 0.5, 0.3, 0.01, 1.0)
    h_ref, k_ref = explicit_update(0.4, 2.0, 0.1, 0.5, 0.3, 0.01)
    assert not active
    np.testing.assert_allclose([h, k], [h_ref, k_ref], rtol=1e-12)


def test_conditional_centring_exact_for_domain_preserving_but_not_for_active_projection():
    nodes, weights = np.polynomial.hermite_e.hermegauss(20)            # E[f(xi)], xi ~ N(0, 1)
    weights = weights / weights.sum()
    h0, kappa0, mu, r, gamma = 0.7, 2.0, 0.35, 0.5, 0.8
    dp = gau.domain_preserving_step(h0, mu, r, nodes, gamma)
    assert abs(weights @ dp - h0) < 1e-12                               # E[h_new | past] = h
    np.testing.assert_allclose(dp - h0, gamma * nodes / np.sqrt(r), rtol=1e-12, atol=1e-14)   # odd in xi
    _, k_free, _ = gau.projection_step(h0, kappa0, mu, r, nodes, gamma, -np.inf)
    assert abs(weights @ k_free - kappa0) < 1e-12                       # unprojected update is centred
    _, k_proj, active = gau.projection_step(h0, kappa0, mu, r, nodes, gamma, 0.5 * kappa0)
    assert active.any() and weights @ k_proj > kappa0 + 1e-3            # clipping shifts the conditional mean


def test_domain_preserving_wrapper_keeps_initial_precision():
    X, y = np.linspace(-1, 1, 10), np.zeros(10)
    from toy_models import kernel_regression
    res = vw.wrap(kernel_regression, (X, y), [0.0, 0.5], family=vw.Gaussian("domain-preserving"),
                  continuation=vw.tabular_continuation(), scale=3.0, horizon=8, num_paths=16, seed=0)
    np.testing.assert_array_equal(res.precision_samples, np.broadcast_to(1.0 / res.initial_variance[:, None],
                                                                         res.precision_samples.shape))


def test_invalid_gaussian_outputs_are_rejected():
    fam = vw.Gaussian()
    with pytest.raises(ValueError, match="non-positive variance"):
        fam.check_prediction(([0.0], [0.0]), 1)
    with pytest.raises(ValueError, match="expected"):
        fam.check_prediction(([0.0, 1.0], [1.0, 1.0]), 1)
    with pytest.raises(ValueError, match="non-finite"):
        fam.check_prediction(([np.nan], [1.0]), 1)
    with pytest.raises(TypeError):
        fam.check_prediction(np.zeros(3), 1)
    with pytest.raises(ValueError):
        vw.Gaussian("unknown")
    with pytest.raises(ValueError):
        vw.Gaussian(precision_floor=0.0)
