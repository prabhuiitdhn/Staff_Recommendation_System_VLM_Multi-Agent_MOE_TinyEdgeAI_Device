"""Ranking, beyond-accuracy and business metrics. Single-relevant-item protocol (next booked destination)."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


def hit_at_k(ranked: Sequence[str], truth: str, k: int) -> float:
    return float(truth in ranked[:k])


def ndcg_at_k(ranked: Sequence[str], truth: str, k: int) -> float:
    """With one relevant item, IDCG = 1 so NDCG = 1/log2(rank+1) if the item is in the top k."""
    top = list(ranked[:k])
    return 1.0 / math.log2(top.index(truth) + 2) if truth in top else 0.0


def reciprocal_rank(ranked: Sequence[str], truth: str) -> float:
    r = list(ranked)
    return 1.0 / (r.index(truth) + 1) if truth in r else 0.0


def coverage(all_lists: List[Sequence[str]], n_items: int, k: int) -> float:
    return len({d for lst in all_lists for d in lst[:k]}) / n_items


def intra_list_diversity(ranked: Sequence[str], theme_matrix: np.ndarray, idx: Dict[str, int], k: int) -> float:
    ids = [idx[d] for d in ranked[:k]]
    if len(ids) < 2:
        return 0.0
    M = theme_matrix[ids]
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    sims = M @ M.T
    return float(1 - (sims.sum() - len(ids)) / (len(ids) * (len(ids) - 1)))


def novelty(ranked: Sequence[str], pop: Dict[str, float], k: int) -> float:
    """Mean self-information of recommended items (higher = less mainstream)."""
    return float(np.mean([-math.log2(max(pop.get(d, 1e-6), 1e-6)) for d in ranked[:k]])) if ranked else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else 0.0
