"""Categorical family: minimal natural parameters, inverse Fisher, centred score update, binary case, endpoints."""
import json
from pathlib import Path

import numpy as np
import pytest

import variational_wrapper as vw
from variational_wrapper import categorical as cat
from variational_wrapper import scaling

REF = json.loads((Path(__file__).parent / "fixtures" / "reference_values.json").read_text())


@pytest.mark.parametrize("ref", [0, 1, 3])
def test_natural_parameter_map_and_stable_inverse(ref):
    p = np.array([0.1, 0.2, 0.3, 0.4])
    eta = cat.natural_parameters(p, ref)
    others = [k for k in range(4) if k != ref]
    np.testing.assert_allclose(eta, np.log(p[others] / p[ref]), rtol=1e-14)
    np.testing.assert_allclose(cat.probabilities(eta, ref), p, rtol=1e-14)


def test_inverse_map_is_stable_for_extreme_parameters():
    q = cat.probabilities(np.array([[800.0, -800.0], [-1e4, -1e4]]), 2)
    assert np.all(np.isfinite(q))
    np.testing.assert_allclose(q.sum(axis=-1), 1.0)
    np.testing.assert_allclose(q[0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(q[1], [0.0, 0.0, 1.0])


@pytest.mark.parametrize("ref", [0, 2])
def test_inverse_fisher_and_trace(ref):
    p = np.array([0.2, 0.5, 0.3])
    r = np.delete(p, ref)
    psi = np.diag(r) - np.outer(r, r)
    np.testing.assert_allclose(cat.fisher_inverse(p, ref), np.linalg.inv(psi), rtol=1e-12)
    np.testing.assert_allclose(cat.fisher_trace(p, ref), np.trace(np.linalg.inv(psi)), rtol=1e-12)


def test_single_update_is_fisher_preconditioned_centred_score():
    p = np.array([0.15, 0.25, 0.6])
    ref, n = 2, 5
    a0 = scaling.unit_step_sizes(n, np.array([cat.fisher_trace(p, ref)]))[0]
    lam_inv = np.linalg.inv(np.diag(p[:2]) - np.outer(p[:2], p[:2]))
    expected = 0.0
    for k in range(3):
        U = cat.unit_increments(p[None, :], np.array([[k]]), n, ref)[0]
        T = np.eye(3)[k, :2]
        np.testing.assert_allclose(U, a0 * lam_inv @ (T - p[:2]), rtol=1e-12, atol=1e-15)
        expected = expected + p[k] * U
    np.testing.assert_allclose(expected, 0.0, atol=1e-14)               # E[update | past] = 0


@pytest.mark.parametrize("key", ["categorical_K2", "categorical_K3"])
def test_recursion_matches_reference_implementation(key):
    case = REF[key]
    probs, z = np.array(case["probs"]), np.array(case["auxiliary_classes"])
    ref = case["reference_index"]
    lam0 = cat.natural_parameters(cat.floor_probabilities(probs[0, 0], 1e-12), ref)
    U = cat.unit_increments(cat.floor_probabilities(probs, 1e-12), z[..., None], case["n"], ref)[:, 0]
    np.testing.assert_allclose(lam0 + case["c"] * U, case["natural"], rtol=0, atol=1e-12)


def test_binary_case_reduces_to_logit_update():
    rng = np.random.default_rng(3)
    p1 = rng.uniform(0.05, 0.95, 12)
    P = np.stack([p1, 1 - p1], axis=-1)[None]                          # (1, J, 2), reference = second class
    z = rng.integers(0, 2, (1, 12, 1))
    U = cat.unit_increments(P, z, 7, 1)[0, 0, 0]
    a = scaling.unit_step_sizes(7, 1.0 / (p1 * (1 - p1)))
    np.testing.assert_allclose(U, np.sum(a * ((z[0, :, 0] == 0) - p1) / (p1 * (1 - p1))), rtol=1e-12)
    np.testing.assert_allclose(cat.natural_parameters(P[0], 1)[:, 0], np.log(p1 / (1 - p1)), rtol=1e-12)


def test_update_is_equivariant_to_relabelling_non_reference_classes():
    rng = np.random.default_rng(4)
    P = rng.dirichlet(np.ones(4), size=(1, 6))
    z = rng.integers(0, 4, (1, 6, 3))
    perm = np.array([2, 0, 1, 3])                                       # permute non-reference classes, keep ref = 3
    inv = np.argsort(perm)
    U = cat.unit_increments(P, z, 5, 3)
    U_perm = cat.unit_increments(P[..., perm], inv[z], 5, 3)
    np.testing.assert_allclose(U_perm, U[..., perm[:3]], rtol=1e-12)


def test_probability_validation_floor_and_renormalisation():
    fam = vw.Categorical(["a", "b", "c"], prob_floor=1e-3)
    out = fam.check_prediction([[0.2, 0.3, 0.5 + 1e-9]], 1)
    np.testing.assert_allclose(out.sum(), 1.0, rtol=1e-15)
    for bad, msg in [([[0.2, 0.3, 0.6]], "sum to 1"), ([[-0.1, 0.6, 0.5]], "negative"),
                     ([[np.nan, 0.5, 0.5]], "non-finite"), ([[0.5, 0.5]], "expected")]:
        with pytest.raises(ValueError, match=msg):
            fam.check_prediction(bad, 1)
    floored = cat.floor_probabilities(np.array([0.0, 0.0, 1.0]), 1e-3)
    np.testing.assert_allclose(floored, np.array([1e-3, 1e-3, 1.0]) / 1.002)


def test_endpoint_probabilities_give_finite_normalised_results():
    def forecaster(context, inputs):
        return np.tile([0.0, 1.0, 0.0], (len(inputs), 1))              # exact zeros and one
    cont = vw.Continuation(lambda ctx, rng: 0, lambda ctx, x, y: ctx + ((x, y),), len)
    res = vw.wrap(forecaster, (), [0, 1], family=vw.Categorical(["a", "b", "c"]), continuation=cont, scale=2.0,
                  horizon=4, num_paths=8, seed=0)
    q = res.probability_samples
    assert np.all(np.isfinite(res.natural_samples)) and np.all(np.isfinite(q))
    np.testing.assert_allclose(q.sum(axis=-1), 1.0)
    np.testing.assert_allclose(res.predictive_probs.sum(axis=-1), 1.0)


def test_family_configuration_is_validated():
    with pytest.raises(ValueError):
        vw.Categorical(["a"])
    with pytest.raises(ValueError):
        vw.Categorical(["a", "a"])
    with pytest.raises(ValueError):
        vw.Categorical(["a", "b"], reference="c")
    with pytest.raises(ValueError):
        vw.Categorical(["a", "b"], prob_floor=0.6)
    assert vw.Categorical(["x", "y", "z"]).reference == "z"
    assert vw.Categorical(["x", "y", "z"], reference="x").reference_index == 0
    with pytest.raises(ValueError, match="explicit"):
        vw.wrap(None, None, [0], family="categorical", continuation=None, scale=1.0, horizon=1, num_paths=1)
