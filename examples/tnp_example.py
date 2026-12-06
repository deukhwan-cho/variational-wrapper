"""Use a Transformer Neural Process (TNP) you already have as a Gaussian forecaster.

No TNP code or weights ship with this package. Plug in your own model through `predict_fn(x_ctx, y_ctx, x_tgt)`, which
takes batched arrays (B, N, d), (B, N), (B, M, d) and returns the predictive mean and STANDARD DEVIATION (B, M), as
most TNP heads do. The adapter converts the standard deviation to the variance the wrapper expects.

Run as is to use a small numerical stand-in (exact GP posterior; mock-validated only). To use a trained PyTorch TNP,
build `predict_fn = torch_predict_fn(model)` and pass it to `tnp_forecaster`.
"""
import numpy as np

import variational_wrapper as vw


def tnp_forecaster(predict_fn):
    """Adapter: TNP-style batched predict (mean, std) -> wrapper forecaster (mean, variance). Context = (X, y)."""
    def forecaster(context, inputs):
        X, y = context
        x_ctx = np.asarray(X, dtype=float).reshape(1, len(y), -1)
        x_tgt = np.asarray(inputs, dtype=float).reshape(1, len(inputs), -1)
        mean, std = predict_fn(x_ctx, np.asarray(y, dtype=float)[None], x_tgt)
        mean, std = np.asarray(mean, dtype=float)[0], np.asarray(std, dtype=float)[0]
        return mean, std ** 2
    return forecaster


def torch_predict_fn(model, device="cpu"):
    """Wrap a PyTorch TNP `model(x_ctx, y_ctx, x_tgt) -> (mean, std)`; weights stay frozen (eval mode, no gradients)."""
    import torch

    model.eval()

    def predict_fn(x_ctx, y_ctx, x_tgt):
        to = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        with torch.no_grad():
            mean, std = model(to(x_ctx), to(y_ctx), to(x_tgt))
        return mean.double().cpu().numpy(), std.double().cpu().numpy()
    return predict_fn


def gp_stand_in(x_ctx, y_ctx, x_tgt, lengthscale=0.5, noise=0.1):
    """Stand-in with the TNP signature: GP posterior predictive (RBF kernel), returns (mean, std)."""
    def k(a, b):
        return np.exp(-0.5 * np.sum((a[:, :, None, :] - b[:, None, :, :]) ** 2, axis=-1) / lengthscale ** 2)
    K = k(x_ctx, x_ctx) + noise ** 2 * np.eye(x_ctx.shape[1])
    Ks = k(x_tgt, x_ctx)
    mean = np.einsum("bmn,bn->bm", Ks, np.linalg.solve(K, y_ctx[..., None])[..., 0])
    var = 1.0 + noise ** 2 - np.einsum("bmn,bnm->bm", Ks, np.linalg.solve(K, np.swapaxes(Ks, 1, 2)))
    return mean, np.sqrt(np.maximum(var, 1e-12))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (16, 1))
    y = np.sin(3 * X[:, 0]) + 0.1 * rng.standard_normal(16)
    res = vw.wrap(tnp_forecaster(gp_stand_in), (X, y), queries=[[-1.0], [0.5], [2.5]], family="gaussian",
                  continuation=vw.tabular_continuation(input_sampler=lambda r: r.uniform(-2, 2, size=1)),
                  scale=1.0, horizon=16, num_paths=64, seed=0)
    print("initial mean       ", res.initial_mean.round(3))
    print("predictive mean    ", res.predictive_mean.round(3))
    print("predictive std     ", np.sqrt(res.predictive_variance).round(3))
    print("90% outcome interval", res.predictive_interval(0.9).round(2).tolist())
