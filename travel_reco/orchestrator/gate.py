"""Mixture-of-Experts gate: context-dependent expert weights + score fusion."""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

from ..schemas import ExpertOutput, Intent


class Gate:
    REFERENCE_WEIGHT = 0.35        # reference-photo expert share (before renormalisation) when a city was recognised

    def __init__(self, base_weights: Dict[str, float], adaptive: bool = True):
        self.base, self.adaptive = dict(base_weights), adaptive

    def weights(self, intent: Intent, has_history: bool, disabled: Iterable[str] = ()) -> Dict[str, float]:
        w = {"reference": 0.0, **self.base}
        if intent.reference_dests:
            w["reference"] = self.REFERENCE_WEIGHT
        if self.adaptive:
            w["cost"] *= 0.6 + 1.4 * intent.cost_sensitivity          # price-sensitive users: cost matters more
            if intent.budget_eur is None:
                w["cost"] *= 0.5
            if not intent.themes:                                      # no stated taste: lean on behaviour
                w["interest"] *= 0.5
                w["collab"] *= 1.5
            if not has_history:                                        # cold start: distrust collaborative signal
                w["collab"] *= 0.3
            if intent.image_vibe:                                      # explicit photo query: trust the vision expert
                w["vision"] *= 2.5
        for d in disabled:
            w[d] = 0.0
        total = sum(w.values())
        return {k: v / total for k, v in w.items()} if total > 0 else w

    @staticmethod
    def normalized(outputs: Dict[str, ExpertOutput], normalize: Dict[str, bool], candidates) -> Dict[str, Dict[str, float]]:
        """Per-expert scores on a common [0,1] scale over the candidate set (relative experts are min-max scaled)."""
        out: Dict[str, Dict[str, float]] = {}
        for name, o in outputs.items():
            vals = np.array([o.scores[d] for d in candidates])
            if normalize.get(name, True):
                r = vals.max() - vals.min()
                vals = (vals - vals.min()) / r if r > 1e-9 else np.full_like(vals, 0.5)
            out[name] = {d: float(v) for d, v in zip(candidates, vals)}
        return out

    @staticmethod
    def combine(outputs: Dict[str, ExpertOutput], normalize: Dict[str, bool], weights: Dict[str, float],
                candidates) -> Dict[str, float]:
        normed = Gate.normalized(outputs, normalize, candidates)
        fused = {d: 0.0 for d in candidates}
        for name, scores in normed.items():
            wt = weights.get(name, 0.0)
            if wt <= 0:
                continue
            for d in candidates:
                fused[d] += wt * scores[d]
        return fused
