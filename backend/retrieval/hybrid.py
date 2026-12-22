"""Combine several ranked result lists into one."""


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge ranked lists of ids. An item near the top of any list scores well, and an item
    found by several lists scores best. Returns (id, score) pairs, best first.

    Only the positions are used, never the original scores, so keyword scores and vector
    distances (which are on different scales) can be mixed safely.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, item in enumerate(dict.fromkeys(ranking), start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
