from reranktune.features import pair_features


def test_overlap_features_are_higher_for_relevant_doc():
    relevant = pair_features("kubernetes autoscaling", "kubernetes pod autoscaling guide")
    irrelevant = pair_features("kubernetes autoscaling", "sourdough bread recipe")
    assert relevant[1] > irrelevant[1]  # query coverage
    assert relevant[2] > irrelevant[2]  # jaccard


def test_feature_vector_is_fixed_width():
    assert pair_features("a", "b").shape == (4,)
