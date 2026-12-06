"""Connect your own forecaster: a black-box model with a non-array context and non-numeric inputs.

Nothing in the package is modified. You supply three things:

1. forecaster(context, inputs) -> predictions for a list of inputs (here: class probabilities in a fixed class order);
2. a Continuation: how to draw the next input, how to append an observation, and how to count observations;
3. the family (here Categorical with an explicit class support) and a scale.
"""
import numpy as np

import variational_wrapper as vw


class TicketTriageModel:
    """Stand-in for any frozen predictive model or service. It is only ever *called*; it is never trained here.

    It predicts the priority of a support ticket from a short text, using the labelled tickets seen so far
    (its context) through a smoothed keyword vote.
    """

    classes = ("low", "normal", "urgent")
    keywords = {"low": ("question", "typo"), "normal": ("bug", "slow"), "urgent": ("outage", "data loss")}

    def predict_proba(self, history, texts):
        out = []
        for text in texts:
            score = np.ones(3)                                             # pseudo-counts
            for past_text, label in history:                              # similar past tickets vote for their label
                overlap = len(set(text.split()) & set(past_text.split()))
                score[self.classes.index(label)] += overlap
            for k, cls in enumerate(self.classes):
                score[k] += 2.0 * sum(word in text for word in self.keywords[cls])
            out.append(score / score.sum())
        return np.array(out)


model = TicketTriageModel()

# Context: an immutable tuple of (text, label) pairs that the model conditions on.
context = (("question about invoice", "low"), ("site outage in eu", "urgent"), ("search is slow", "normal"),
           ("typo on pricing page", "low"), ("bug in export", "normal"))

# Continuation input law: unlabelled tickets from a pool the user considers representative of future traffic.
pool = ("export is slow today", "possible data loss after sync", "question about plans", "bug in login page",
        "outage of payments api", "typo in docs")

continuation = vw.Continuation(
    sample_next_input=lambda ctx, rng: pool[rng.integers(len(pool))],
    append_observation=lambda ctx, x, y: ctx + ((x, y),),             # returns a new tuple; ctx is untouched
    context_size=len,
)

result = vw.wrap(
    lambda ctx, texts: model.predict_proba(ctx, texts),
    context=context,
    queries=["outage after bug in sync", "question about export"],
    family=vw.Categorical(model.classes),                             # column order of predict_proba
    continuation=continuation,
    scale=2.0,
    horizon=16,
    num_paths=64,
    seed=0,
)

print("classes:", result.classes)
print("initial probabilities\n", result.initial_probs.round(3))
print("wrapper predictive mixture\n", result.predictive_probs.round(3))
print("90% interval of P(urgent):", result.parameter_intervals(0.9)[:, 2].round(3).tolist())
print("metadata:", {k: result.metadata[k] for k in ("horizon", "num_updates", "num_paths", "num_model_evaluations")})
assert len(context) == 5                                              # the observed context was not modified
