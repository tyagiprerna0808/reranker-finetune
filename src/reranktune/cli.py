"""Train the reranker on a small built-in dataset and report MRR before vs after."""

from __future__ import annotations

import argparse

from reranktune.metrics import mrr
from reranktune.model import LogisticCrossEncoder

# (query, positive_doc, [candidate_docs]) - positive listed last, so an untrained model that
# ties all scores leaves it at the bottom; training is what lifts it to the top.
_DEMO = [
    ("kubernetes autoscaling",
     "how horizontal pod autoscaling works in kubernetes",
     ["a beginner guide to sourdough bread", "tax tips for freelancers",
      "how horizontal pod autoscaling works in kubernetes"]),
    ("python asyncio event loop",
     "understanding the asyncio event loop in python",
     ["best hiking trails in the alps", "how to change a car tyre",
      "understanding the asyncio event loop in python"]),
]


def _eval_mrr(model: LogisticCrossEncoder) -> float:
    relevances = []
    for query, positive, candidates in _DEMO:
        order = model.rank(query, candidates)
        relevances.append([1 if candidates[i] == positive else 0 for i in order])
    return mrr(relevances)


def main() -> None:
    argparse.ArgumentParser(description="Reranker fine-tuning demo.").parse_args()

    triples = [(q, pos, neg) for q, pos, cands in _DEMO for neg in cands if neg != pos]
    untrained = LogisticCrossEncoder()
    print(f"MRR before training: {_eval_mrr(untrained):.3f}")
    trained = LogisticCrossEncoder().fit(triples)
    print(f"MRR after training:  {_eval_mrr(trained):.3f}")
    print("learned weights:", [round(w, 3) for w in trained.weights])


if __name__ == "__main__":
    main()
