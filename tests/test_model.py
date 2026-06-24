from reranktune.model import LogisticCrossEncoder


def test_training_ranks_the_positive_first():
    triples = [
        ("kubernetes scaling", "autoscaling kubernetes pods", "sourdough bread recipe"),
        ("python async", "asyncio event loop in python", "how to paint a wall"),
    ]
    model = LogisticCrossEncoder().fit(triples)
    order = model.rank("kubernetes scaling",
                       ["sourdough bread recipe", "autoscaling kubernetes pods"])
    assert order[0] == 1  # the kubernetes doc


def test_training_increases_positive_minus_negative_margin():
    triple = ("vector database", "an open source vector database for embeddings",
              "a history of medieval art")
    model = LogisticCrossEncoder()
    before = model.score(*triple[:2]) - model.score(triple[0], triple[2])
    model.fit([triple])
    after = model.score(*triple[:2]) - model.score(triple[0], triple[2])
    assert after > before
