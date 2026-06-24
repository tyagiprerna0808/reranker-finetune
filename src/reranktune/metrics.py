"""Ranking metrics: Mean Reciprocal Rank and nDCG@k over relevance-labelled ranked lists."""

from __future__ import annotations

import math
from collections.abc import Sequence


def mrr(ranked_relevances: Sequence[Sequence[int]]) -> float:
    """Each inner list is relevance (0/1) in ranked order; MRR uses the first relevant position."""
    if not ranked_relevances:
        return 0.0
    total = 0.0
    for rels in ranked_relevances:
        for i, rel in enumerate(rels):
            if rel:
                total += 1.0 / (i + 1)
                break
    return total / len(ranked_relevances)


def _dcg(rels: Sequence[float]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))


def ndcg_at_k(rels: Sequence[float], k: int) -> float:
    rels = list(rels)[:k]
    ideal = _dcg(sorted(rels, reverse=True))
    return _dcg(rels) / ideal if ideal else 0.0
