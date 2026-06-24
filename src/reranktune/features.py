"""Cross-encoder pair features: query and document scored *together* (the point of a cross-encoder).

A real cross-encoder learns these interactions inside a transformer; here we make a few of them
explicit so the training mechanics are visible and run with no model download.
"""

from __future__ import annotations

import re

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def pair_features(query: str, doc: str) -> np.ndarray:
    q, d = _tokens(query), _tokens(doc)
    inter = len(q & d)
    union = len(q | d) or 1
    return np.array([
        1.0,                              # bias
        inter / (len(q) or 1),            # query-term coverage
        inter / union,                    # Jaccard overlap
        min(len(d) / (len(q) or 1), 5.0) / 5.0,  # length ratio (scaled to ~[0, 1])
    ])
