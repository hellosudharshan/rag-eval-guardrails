from rag.retrieval import reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert list(fused)[:2] in (["a", "b"], ["b", "a"])
    assert fused["a"] == fused["b"]  # rank 1 + rank 2 in both lists
    assert fused["c"] < fused["a"] and fused["d"] < fused["a"]


def test_rrf_scores():
    fused = reciprocal_rank_fusion([["x"], ["y", "x"]], k=60)
    assert abs(fused["x"] - (1 / 61 + 1 / 62)) < 1e-12
    assert abs(fused["y"] - 1 / 61) < 1e-12
    assert list(fused) == ["x", "y"]


def test_rrf_single_list_keeps_order():
    assert list(reciprocal_rank_fusion([["c", "a", "b"]])) == ["c", "a", "b"]
