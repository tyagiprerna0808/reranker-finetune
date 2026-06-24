"""Hard-negative mining: the negatives that teach the model the most are the ones it currently
ranks highly but that are actually wrong. Pull those from the candidate pool each round."""

from __future__ import annotations

from reranktune.model import LogisticCrossEncoder


def hard_negatives(
    model: LogisticCrossEncoder,
    query: str,
    candidates: list[str],
    positives: set[str],
    k: int = 3,
) -> list[str]:
    scored = [(c, model.score(query, c)) for c in candidates if c not in positives]
    scored.sort(key=lambda cs: cs[1], reverse=True)
    return [c for c, _ in scored[:k]]
