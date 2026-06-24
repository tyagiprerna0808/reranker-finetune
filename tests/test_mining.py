from reranktune.mining import hard_negatives
from reranktune.model import LogisticCrossEncoder


def test_hard_negatives_are_high_scoring_non_positives():
    model = LogisticCrossEncoder().fit([
        ("kubernetes", "kubernetes cluster autoscaling", "unrelated cooking blog"),
    ])
    candidates = [
        "kubernetes cluster autoscaling",   # positive
        "kubernetes networking overview",   # tempting wrong answer (shares 'kubernetes')
        "a poem about the sea",             # clearly irrelevant
    ]
    negs = hard_negatives(model, "kubernetes", candidates,
                          positives={"kubernetes cluster autoscaling"}, k=1)
    assert negs == ["kubernetes networking overview"]
