# reranker-finetune

A from-scratch **cross-encoder reranker** trained with a **pairwise contrastive loss** and
**hard-negative mining**, evaluated with **MRR** and **nDCG**. It's the second stage of a serious
retrieval system — the part that turns "top-100 roughly relevant" into "top-5 actually relevant" —
built so the training mechanics are visible rather than hidden inside a framework.

## Why it matters

First-stage retrieval (BM25 / vectors) optimizes recall; a reranker optimizes precision at the top,
and it's where most RAG quality gains actually come from. The non-obvious parts are *how* you train
it — you optimize relative order with a pairwise loss, not absolute labels — and *what* you train it
on: the hardest negatives (wrong answers the current model likes), mined each round. Both are here,
implemented in NumPy so they're inspectable end-to-end.

## Design

| Piece | Approach |
|---|---|
| Features | Cross-encoder pair features (query/doc coverage, Jaccard, length ratio) |
| Loss | Pairwise RankNet: maximize `sigmoid(score(pos) − score(neg))` |
| Mining | Hard negatives = top-scoring non-positives from the candidate pool |
| Metrics | MRR and nDCG@k over labelled rankings |

> Production note: swap the linear scorer for a transformer cross-encoder (e.g. sentence-transformers
> `CrossEncoder`) — the training loop, mining, and metrics here transfer unchanged.

## Quickstart

```bash
uv sync --extra dev
uv run reranktune        # trains on a built-in set, prints MRR before vs after
```

```python
from reranktune import LogisticCrossEncoder, hard_negatives, mrr

model = LogisticCrossEncoder().fit(triples)     # (query, positive, negative)
order = model.rank("kubernetes autoscaling", candidate_docs)
negs = hard_negatives(model, query, candidates, positives={gold}, k=5)
```

## Develop

```bash
uv run pytest      # features, contrastive training, mining, MRR/nDCG - deterministic, no torch
uv run ruff check .
```

MIT licensed.
