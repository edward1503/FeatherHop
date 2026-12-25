from __future__ import annotations

from typing import Sequence


def recall_and_coverage(rankings: Sequence[Sequence[int]], golds: Sequence[Sequence[int]], k: int) -> tuple[float, float]:
    """R@k: mean share of gold passages in the top k. C@k: share of questions with *all* of them. In percent."""
    recalls = [len(set(gold) & set(ranked[:k])) / len(set(gold)) for ranked, gold in zip(rankings, golds, strict=True)]
    n = len(recalls)
    return 100.0 * sum(recalls) / n, 100.0 * sum(r == 1.0 for r in recalls) / n
