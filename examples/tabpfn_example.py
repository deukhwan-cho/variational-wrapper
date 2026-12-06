"""Use a TabPFN classifier you installed yourself as a categorical forecaster.

* This package does not depend on, vendor or download TabPFN. Install it separately (`pip install tabpfn`) and follow
  TabPFN's own instructions and license for obtaining model weights; the first use of TabPFN may download weights.
* The authors' experiments used a fine-tuned TabPFN checkpoint that is NOT distributed. The original pretrained model
  behaves differently, and no particular performance is implied.
* The adapter works with any scikit-learn style classifier: `fit(X, y)` conditions on the context (for TabPFN this is
  in-context learning; the network weights are not trained), `predict_proba(X)` returns probabilities in the order of
  `classifier.classes_`. Classes absent from the current context get probability 0 (the wrapper floors it).

Run as is to use a small stand-in classifier (mock-validated only). Pass --tabpfn to use your installed TabPFN on CPU.
"""
import argparse

import numpy as np

import variational_wrapper as vw


def classifier_forecaster(classifier, classes):
    """Adapter: scikit-learn style classifier -> wrapper forecaster over `classes`. Context = (X, y)."""
    classes = list(classes)

    def forecaster(context, inputs):
        X, y = context
        classifier.fit(np.asarray(X), np.asarray(y))                  # conditions on the context; no gradient training
        proba = classifier.predict_proba(np.asarray(inputs))
        out = np.zeros((len(inputs), len(classes)))
        for j, label in enumerate(classifier.classes_):
            out[:, classes.index(label)] = proba[:, j]
        return out
    return forecaster


class StandInClassifier:
    """Tiny scikit-learn style stand-in: kernel-weighted label frequencies with a pseudo-count."""

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def predict_proba(self, X):
        d2 = ((np.asarray(X, float)[:, None, :] - self.X_[None]) ** 2).sum(-1)
        w = np.exp(-0.5 * d2)
        counts = np.stack([(w * (self.y_ == c)).sum(1) for c in self.classes_], 1) + 0.5
        return counts / counts.sum(1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tabpfn", action="store_true", help="use the installed tabpfn.TabPFNClassifier (CPU)")
    args = parser.parse_args()
    if args.tabpfn:
        from tabpfn import TabPFNClassifier                           # user-installed; not a package dependency
        classifier = TabPFNClassifier(device="cpu")
    else:
        classifier = StandInClassifier()

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.standard_normal(40) > 0).astype(int)
    queries = [[0.0, 0.0], [1.5, 0.5], [-2.0, 1.0]]
    res = vw.wrap(classifier_forecaster(classifier, [0, 1]), (X, y), queries, family=vw.Categorical([0, 1]),
                  continuation=vw.tabular_continuation(), scale=4.0, horizon=8, num_paths=16, seed=0)
    print("P(class 1): initial   ", res.initial_probs[:, 1].round(3))
    print("P(class 1): predictive", res.predictive_probs[:, 1].round(3))
    print("90% interval of P(class 1):", res.parameter_intervals(0.9)[:, 1].round(3).tolist())
    print("model evaluations:", res.metadata["num_model_evaluations"])


if __name__ == "__main__":
    main()
