from backend.retrieval.hybrid import reciprocal_rank_fusion


def test_item_found_by_both_lists_beats_a_single_list_winner():
    fused = reciprocal_rank_fusion([[1, 2, 3], [9, 2, 8]])
    assert fused[0][0] == 2


def test_order_within_one_list_is_kept():
    assert [item for item, _ in reciprocal_rank_fusion([[5, 6, 7]])] == [5, 6, 7]


def test_scores_use_positions_only():
    fused = dict(reciprocal_rank_fusion([[1], [1]]))
    assert round(fused[1], 6) == round(2 / 61, 6)


def test_duplicates_inside_a_list_count_once():
    assert dict(reciprocal_rank_fusion([[1, 1, 1]]))[1] == 1 / 61


def test_empty_input_and_ties():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert [item for item, _ in reciprocal_rank_fusion([[3], [2]])] == [2, 3]  # equal scores: lower id first
