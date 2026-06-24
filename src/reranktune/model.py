"""A linear cross-encoder trained with a pairwise (RankNet-style) contrastive loss.

For a (query, positive, negative) triple the model maximizes ``sigmoid(score(pos) - score(neg))``,
i.e. it learns to rank the positive above the negative rather than to predict an absolute label.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from reranktune.features import pair_features


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class LogisticCrossEncoder:
    lr: float = 0.1
    epochs: int = 200
    weights: np.ndarray = field(default=None)  # type: ignore[assignment]

    def score(self, query: str, doc: str) -> float:
        feats = pair_features(query, doc)
        if self.weights is None:
            self.weights = np.zeros(len(feats))
        return float(self.weights @ feats)

    def fit(self, triples: list[tuple[str, str, str]]) -> LogisticCrossEncoder:
        """triples: (query, positive_doc, negative_doc)."""
        dim = len(pair_features(triples[0][0], triples[0][1]))
        self.weights = np.zeros(dim)
        for _ in range(self.epochs):
            for query, pos, neg in triples:
                diff_feats = pair_features(query, pos) - pair_features(query, neg)
                grad = (1.0 - _sigmoid(self.weights @ diff_feats)) * diff_feats
                self.weights += self.lr * grad
        return self

    def rank(self, query: str, docs: list[str]) -> list[int]:
        """Return document indices ordered best-first."""
        scores = [self.score(query, d) for d in docs]
        return sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
