"""The five scoring experts. Each is deterministic, vectorised and explainable; LLMs only phrase their reasons later."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..constants import MONTH_NAMES, THEMES
from ..pricing import season_fit
from ..retrieval import interest_profile_scores
from ..schemas import ExpertOutput
from .base import Context, Expert


def build_interest_vector(intent, history: List[str], store, session_weight: float = 0.75) -> np.ndarray:
    """Blend short-term (this request) and long-term (past bookings) interest into one 8-d vector summing to 1."""
    session = np.array([intent.themes.get(t, 0.0) for t in THEMES])
    long_term = np.zeros(len(THEMES))
    if history:
        long_term = np.mean([store.theme_matrix[store.idx[d]] for d in history], axis=0)
    if session.sum() > 0 and long_term.sum() > 0:
        vec = session_weight * session / session.sum() + (1 - session_weight) * long_term / long_term.sum()
    elif session.sum() > 0:
        vec = session / session.sum()
    elif long_term.sum() > 0:
        vec = long_term / long_term.sum()
    else:
        vec = np.full(len(THEMES), 1.0 / len(THEMES))
    for t in intent.avoid_themes:
        vec[THEMES.index(t)] = 0.0
    return vec / vec.sum() if vec.sum() > 0 else np.full(len(THEMES), 1.0 / len(THEMES))


def _minmax(x: np.ndarray) -> np.ndarray:
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 1e-9 else np.full_like(x, 0.5)


def _cos(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (M @ v) / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9)


class InterestExpert(Expert):
    """Destination Curator: cosine between the user's interest vector and destination theme metadata."""
    name = "interest"

    def run(self, ctx: Context) -> ExpertOutput:
        s, v = ctx.store, ctx.interest_vec
        scores, reasons = {}, {}
        for d in ctx.candidates:
            t = s.dests[d].themes
            scores[d] = float(_cos(t[None, :], v)[0])
            top = sorted(range(len(THEMES)), key=lambda i: -v[i] * t[i])[:2]
            reasons[d] = ", ".join(f"{THEMES[i]} {t[i]:.1f}" for i in top)
        return ExpertOutput(self.name, scores, reasons)


class CollabExpert(Expert):
    """Crowd-Wisdom Analyst: SVD collaborative score (+ small popularity prior); cold users use a pseudo-history."""
    name = "collab"

    def run(self, ctx: Context) -> ExpertOutput:
        c, s = ctx.collab, ctx.store
        warm = c.has_user(ctx.user_id)
        raw = c.scores_for_user(ctx.user_id) if warm else c.fold_in(interest_profile_scores(s, ctx.interest_vec))
        idx = [s.idx[d] for d in ctx.candidates]
        blend = 0.85 * _minmax(raw[idx]) + 0.15 * _minmax(c.popularity()[idx] + 0.3 * s.popularity[idx])
        mode = "your booking history" if warm else "travellers with a similar profile"
        scores = {d: float(b) for d, b in zip(ctx.candidates, blend)}
        return ExpertOutput(self.name, scores, {d: f"based on {mode}" for d in ctx.candidates}, {"warm": warm})


class CostExpert(Expert):
    """Cost Optimiser: affordability of the cheapest sensible package; also surfaces a cheaper travel month."""
    name = "cost"
    normalize = False

    def run(self, ctx: Context) -> ExpertOutput:
        b = ctx.intent.budget_eur
        totals = {d: ctx.quotes[d].total_eur for d in ctx.candidates}
        ref = max(totals.values()) if totals else 1.0
        scores, reasons = {}, {}
        for d, tot in totals.items():
            r = tot / b if b else tot / (1.3 * ref)
            s = 1.15 - 0.85 * r if r <= 1.0 else 0.3 * (1 - (r - 1.0) / 0.3)
            scores[d] = float(np.clip(s, 0.0, 1.0))
            reasons[d] = f"EUR {tot:.0f} all-in" + (f" ({r * 100:.0f}% of budget)" if b else "")
        return ExpertOutput(self.name, scores, reasons)


class ContextExpert(Expert):
    """Season & Safety Analyst: travel-month fit, safety, and flight burden."""
    name = "context"
    normalize = False

    def run(self, ctx: Context) -> ExpertOutput:
        limit = ctx.intent.max_flight_hours or ctx.settings.guardrails.default_max_flight_hours
        scores, reasons = {}, {}
        for d in ctx.candidates:
            dest, q = ctx.store.dests[d], ctx.quotes[d]
            sf = season_fit(dest.best_months, q.month)
            ff = float(np.clip(1 - q.flight_hours / (2 * limit), 0, 1))
            scores[d] = 0.5 * sf + 0.25 * dest.safety + 0.25 * ff
            tag = "in season" if sf == 1.0 else "shoulder season" if sf > 0.5 else "off season"
            reasons[d] = f"{tag} in {MONTH_NAMES[q.month - 1]}, safety {dest.safety:.2f}, {q.flight_hours:.1f}h flight"
        return ExpertOutput(self.name, scores, reasons)


class VisionExpert(Expert):
    """Visual Vibe Analyst: VLM tags of destination photos vs the vibe the user wants (text themes or query image)."""
    name = "vision"

    def run(self, ctx: Context) -> ExpertOutput:
        vibe = (np.array([ctx.intent.image_vibe.get(t, 0.0) for t in THEMES]) if ctx.intent.image_vibe
                else ctx.interest_vec)
        idx = [ctx.store.idx[d] for d in ctx.candidates]
        sims = _cos(ctx.vision.matrix[idx], vibe)
        scores, reasons = {}, {}
        seen = ", ".join(ctx.intent.image_objects[:3])
        for d, sc in zip(ctx.candidates, sims):
            tags = ctx.vision.tags[d]
            top = sorted(tags, key=tags.get, reverse=True)[:2]
            scores[d] = float(sc)
            detail = ", ".join(f"{t} {tags[t]:.2f}" for t in top)
            reasons[d] = f"{detail}; your photo shows: {seen}" if seen else detail
        return ExpertOutput(self.name, scores, reasons, {"from_image": bool(ctx.intent.image_vibe)})


class ReferenceExpert(Expert):
    """Reference-Place Analyst: the city recognised in the user's photo is the anchor (score 1); every other
    destination is scored by how similar its theme profile is to the anchor's. Inactive (weight 0) without photos."""
    name = "reference"
    normalize = False

    def run(self, ctx: Context) -> ExpertOutput:
        ref = ctx.intent.reference_dests
        if not ref:
            return ExpertOutput(self.name, {d: 0.0 for d in ctx.candidates})
        s = ctx.store
        anchor = max(ref, key=ref.get)
        av = s.theme_matrix[s.idx[anchor]]
        scores, reasons = {}, {}
        for d in ctx.candidates:
            if d == anchor:
                scores[d], reasons[d] = 1.0, f"this is the city in your photo ({s.dests[d].city})"
                continue
            c = float(_cos(s.theme_matrix[s.idx[d]][None, :], av)[0])
            scores[d] = 0.9 * c * c
            reasons[d] = f"similar vibe to {s.dests[anchor].city} (theme match {c:.2f})"
        return ExpertOutput(self.name, scores, reasons, {"anchor": anchor})


def default_experts() -> Dict[str, Expert]:
    return {e.name: e for e in (InterestExpert(), CollabExpert(), CostExpert(), ContextExpert(), VisionExpert(),
                                ReferenceExpert())}
