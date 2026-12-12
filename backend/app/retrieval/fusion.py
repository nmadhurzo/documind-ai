"""Reciprocal Rank Fusion (RRF): merge several ranked lists into one.

    rrf_score(chunk) = sum over lists of  1 / (k + rank of chunk in that list)

Why ranks and not scores? Vector search returns cosine distances (0..2) and
BM25 returns unbounded positive numbers. They are on different scales, so
"0.3 + 7.1" is meaningless and any weighting would need constant re-tuning.
Ranks are always comparable. A chunk ranked high by BOTH methods wins; a chunk
found by only one method still gets credit.

k = 60 (from the original RRF paper, Cormack et al. 2009) dampens the
difference between rank 1 and rank 2 so no single list dominates.
"""

from collections import defaultdict
from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]], k: int = 60
) -> list[tuple[Hashable, float]]:
    scores: dict[Hashable, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
