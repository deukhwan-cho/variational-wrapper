"""Use a typed-probability service (Jev, by TypeSafe) as a categorical forecaster.

Typed answers map to probability vectors over a fixed support:
  noul   (yes/no)        -> support ("yes", "no"),        p = (P(yes), 1 - P(yes))
  choice (options)       -> support = the option names,    p in option order
  score  (ordered levels)-> support = (0, 1, ..., K - 1),  p over level indices
The service's own answer (its native probability and action) is recorded and reported unchanged; the wrapper adds an
uncertainty distribution next to it and does not replace the native decision.

Offline by default: a deterministic mock service with the same answer format (no network, no credentials).
Live use requires your own credentials (TYPESAFE_API_KEY), the separately installed `typesafe_sdk` package, --live, and
--max-evaluations. Each forecaster call is one service request carrying one question per input: a run makes
1 + num_paths * (horizon + 1) requests (= metadata["num_model_evaluations"]) and, for Q queries and readout_every = 1,
Q + num_paths * horizon * (1 + Q) questions. --max-evaluations is a hard cap on requests, checked before each request
is sent.
The live path is example-only: it was NOT executed for this release.
"""
import argparse
import json
import os

import numpy as np

import variational_wrapper as vw


# ----------------------------------------------------------------------------- typed answers -> probability vectors
def noul_probabilities(answer):
    v = float(answer["noul"])
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"invalid noul value {v!r}")
    return np.array([v, 1.0 - v])


def choice_probabilities(answer, options):
    probs = answer["probabilities"]
    if set(probs) != set(options):
        raise ValueError(f"choice support mismatch: {sorted(probs)} vs {sorted(options)}")
    return _renormalize(np.array([float(probs[o]) for o in options]))


def score_probabilities(answer, n_levels):
    probs = {int(k): float(v) for k, v in answer["probabilities"].items()}
    if sorted(probs) != list(range(n_levels)):
        raise ValueError(f"score levels {sorted(probs)} are not 0..{n_levels - 1}")
    return _renormalize(np.array([probs[k] for k in range(n_levels)]))


def _renormalize(p, tol_per_class=0.005):
    """The service rounds probabilities; accept rounding-sized deviations only, then renormalize."""
    if np.any(p < 0) or abs(p.sum() - 1.0) > tol_per_class * len(p):
        raise ValueError(f"probabilities {p} are not a rounded distribution")
    return p / p.sum()


def native_action(kind, answer):
    return {"noul": lambda: "yes" if float(answer["noul"]) >= 0.5 else "no",
            "choice": lambda: answer["choice"], "score": lambda: answer["score"]}[kind]()


def service_forecaster(ask, question_for, parse):
    """forecaster(context, inputs): one request answering one question per input, given the labelled context."""
    def forecaster(context, inputs):
        state = {"labeled_examples": [{"input": x, "label": y} for x, y in context]}
        answers = ask(state, {f"q{i}": question_for(x) for i, x in enumerate(inputs)})
        return np.array([parse(answers[f"q{i}"]) for i in range(len(inputs))])
    return forecaster


class Budgeted:
    """Counts requests and questions, keeps the first (native) response, and refuses to exceed the request budget."""

    def __init__(self, ask, max_evaluations):
        self.ask, self.max_evaluations, self.calls, self.questions, self.first = ask, max_evaluations, 0, 0, None

    def __call__(self, state, questions):
        if self.calls >= self.max_evaluations:
            raise RuntimeError("evaluation budget exhausted")
        self.calls += 1
        self.questions += len(questions)
        out = self.ask(state, questions)
        self.first = out if self.first is None else self.first
        return out


# ----------------------------------------------------------------------------- services
def mock_ask(state, questions):
    """Deterministic offline stand-in with the service's answer format (probabilities rounded to 0.01)."""
    labels = [e["label"] for e in state["labeled_examples"]]
    out = {}
    for key, q in questions.items():
        if q["type"] == "noul":
            out[key] = {"type": "noul", "noul": round((2 + labels.count("yes")) / (4 + len(labels)), 2)}
        else:                                                         # score with q["levels"] ordered levels
            counts = np.array([1.0 + labels.count(k) for k in range(len(q["criteria"]))])
            p = np.round(counts / counts.sum(), 2)
            out[key] = {"type": "score", "probabilities": {str(k): float(v) for k, v in enumerate(p)},
                        "score": float(p @ np.arange(len(p)))}
    return out


def live_ask():
    """Live client (example-only, not executed for this release). Requires TYPESAFE_API_KEY and typesafe_sdk."""
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise SystemExit("set TYPESAFE_API_KEY to use --live")
    from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

    client = TypeSafeClient()
    types = {"noul": Noul, "choice": Choice, "score": Score}

    def ask(state, questions):
        sdk_questions = {k: types[q["type"]](**{f: v for f, v in q.items() if f != "type"}) for k, q in questions.items()}
        response = client.system_one(state=state, questions=sdk_questions)
        return json.loads(response.raw_http_response.content)["answers"]
    return ask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="call the live service (needs credentials)")
    parser.add_argument("--max-evaluations", type=int, default=None, help="hard cap on service requests (required with --live)")
    parser.add_argument("--num-paths", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=4)
    args = parser.parse_args()
    planned = 1 + args.num_paths * (args.horizon + 1)
    if args.live and (args.max_evaluations is None or args.max_evaluations < planned):
        raise SystemExit(f"--live needs --max-evaluations >= {planned} (planned requests for this configuration)")
    ask = Budgeted(live_ask() if args.live else mock_ask, args.max_evaluations or planned)

    context = (("Review A", "yes"), ("Review B", "no"), ("Review C", "yes"))
    pool = ("Review D", "Review E", "Review F", "Review G")
    continuation = vw.Continuation(lambda ctx, rng: pool[rng.integers(len(pool))], lambda ctx, x, y: ctx + ((x, y),), len)
    question = lambda x: {"type": "noul", "instructions": f"Should this paper be accepted? {x}"}  # noqa: E731
    # The service reports probabilities on a 0.01 grid that includes exact 0 and 1. Flooring at half the grid spacing
    # keeps the natural parameters finite; the default floor of 1e-12 would make the updates vanish at 0 and 1.
    floor = 0.005

    res = vw.wrap(service_forecaster(ask, question, noul_probabilities), context, ["New review"],
                  family=vw.Categorical(["yes", "no"], prob_floor=floor), continuation=continuation, scale=1.0,
                  horizon=args.horizon, num_paths=args.num_paths, seed=0)
    native = ask.first["q0"]
    print(f"native answer (unchanged): P(yes) = {native['noul']}, action = {native_action('noul', native)}")
    print("wrapper predictive P(yes):", res.predictive_probs[0, 0].round(3))
    print("90% interval of P(yes):   ", res.parameter_intervals(0.9)[0, 0].round(3).tolist())
    print(f"service requests: {ask.calls} (planned {planned}); questions: {ask.questions} "
          f"(planned {1 + args.num_paths * args.horizon * 2})")

    if not args.live:                                                 # ordered levels (score) map to classes 0..K-1
        ask2 = Budgeted(mock_ask, planned)
        levels = ("poor", "fair", "good", "excellent")
        ctx2 = (("Review A", 2), ("Review B", 3), ("Review C", 2))
        q2 = lambda x: {"type": "score", "instructions": f"Rate: {x}", "criteria": list(levels)}  # noqa: E731
        r2 = vw.wrap(service_forecaster(ask2, q2, lambda a: score_probabilities(a, len(levels))), ctx2, ["New review"],
                     family=vw.Categorical(range(len(levels)), prob_floor=floor), continuation=continuation, scale=1.0,
                     horizon=args.horizon, num_paths=args.num_paths, seed=0)
        print("\nscore: native expected level", round(ask2.first["q0"]["score"], 2),
              "| wrapper predictive over levels", r2.predictive_probs[0].round(3).tolist())


if __name__ == "__main__":
    main()
