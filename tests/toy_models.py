"""Small deterministic forecasters used by the tests (no training, no downloads)."""
import numpy as np

CLASSES = ("a", "b", "c")


def kernel_regression(context, inputs):
    """Gaussian forecaster: kernel-smoothed mean, variance shrinking with local data."""
    X, y = context
    x = np.asarray(inputs, dtype=float)
    w = np.exp(-0.5 * ((x[:, None] - np.asarray(X, float)[None, :]) / 0.3) ** 2)
    s = w.sum(axis=1)
    return (w @ np.asarray(y, float)) / (1.0 + s), 0.05 + 1.0 / (1.0 + s)


def kernel_classifier(context, inputs):
    """Categorical forecaster over CLASSES: kernel-weighted label counts plus a pseudo-count."""
    X, y = context
    x = np.asarray(inputs, dtype=float)
    w = np.exp(-0.5 * ((x[:, None] - np.asarray(X, float)[None, :]) / 0.5) ** 2)
    y = np.asarray(y)
    counts = np.stack([(w * (y == k)).sum(axis=1) for k in CLASSES], axis=1) + 0.5
    return counts / counts.sum(axis=1, keepdims=True)


def regression_data(n=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, n)
    return X, np.sin(X) + 0.2 * rng.standard_normal(n)


def classification_data(n=20, seed=0):
    X, _ = regression_data(n, seed)
    return X, np.where(X < -0.5, "a", np.where(X < 0.8, "b", "c"))
