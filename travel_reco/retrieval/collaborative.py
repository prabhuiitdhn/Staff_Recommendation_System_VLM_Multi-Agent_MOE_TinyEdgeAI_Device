"""Collaborative filtering via truncated SVD on the user x destination booking matrix, with cold-start fold-in."""
from __future__ import annotations

from typing import List, Optional

import numpy as np


class CollabModel:
    def __init__(self, store, k: int = 8, splits_excluded=("val", "test"), exclude_users=()):
        df = store.interactions
        df = df[~df.split.isin(splits_excluded) & ~df.user_id.isin(list(exclude_users))]
        n_u, n_d = int(store.users.index.max()) + 1, len(store.dest_ids)
        R = np.zeros((n_u, n_d))
        for u, d in zip(df.user_id, df.dest_id):
            R[u, store.idx[d]] += 1.0
        self.R = R
        self.store = store
        Rn = np.log1p(R)
        U, S, Vt = np.linalg.svd(Rn, full_matrices=False)
        k = min(k, len(S))
        self.U, self.S, self.V = U[:, :k], S[:k], Vt[:k].T          # V: (n_dests, k)
        self.train_pop = R.sum(axis=0) / max(1.0, R.sum())

    def scores_for_user(self, user_id: int) -> np.ndarray:
        return (self.U[user_id] * self.S) @ self.V.T

    def fold_in(self, profile: np.ndarray) -> np.ndarray:
        """Score destinations for an unseen user from a pseudo-history vector (n_dests,)."""
        u = (profile @ self.V) / self.S
        return (u * self.S) @ self.V.T

    def has_user(self, user_id: Optional[int]) -> bool:
        return user_id is not None and 0 <= user_id < self.R.shape[0] and self.R[user_id].sum() > 0

    def popularity(self) -> np.ndarray:
        p = self.train_pop
        return (p - p.min()) / (p.max() - p.min() + 1e-9)


def interest_profile_scores(store, interest_vec: np.ndarray, temperature: float = 6.0) -> np.ndarray:
    """Pseudo-history for cold start: softmax over theme match -> acts like 'bookings of similar destinations'."""
    z = store.theme_matrix @ interest_vec * temperature
    e = np.exp(z - z.max())
    return e / e.sum() * 5.0


def candidate_pool(store, scores_list: List[np.ndarray], eligible: List[str], pool: int) -> List[str]:
    """Union-by-rank-fusion of several cheap retrievers; keeps the best `pool` eligible destinations."""
    if not eligible:
        return []
    fused = np.zeros(len(store.dest_ids))
    for s in scores_list:
        order = np.argsort(-s)
        for rank, i in enumerate(order):
            fused[i] += 1.0 / (rank + 10)                      # reciprocal-rank fusion
    ranked = sorted(eligible, key=lambda d: -fused[store.idx[d]])
    return ranked[:pool]
