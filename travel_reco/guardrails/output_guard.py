"""Output guardrails: hard-constraint filter, diversity re-rank (MMR), grounding check of generated text."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from ..constants import THEME_IDX
from ..schemas import CostQuote, Intent

MIN_SAFETY = 0.55
AVOID_THEME_THRESHOLD = 0.7


def hard_constraints(dest_ids: Iterable[str], intent: Intent, quotes: Dict[str, CostQuote], store,
                     budget_tolerance: float, enforce_flight: bool = True) -> Tuple[List[str], Counter]:
    """Return (kept ids, counter of removal reasons). Budget uses the cheapest feasible combination."""
    kept, removed = [], Counter()
    avoid_ids = {d for d in intent.avoid_dests}
    for d in dest_ids:
        q, dest = quotes.get(d), store.dests[d]
        if q is None:
            removed["no_flight"] += 1
        elif d in avoid_ids:
            removed["avoided_city"] += 1
        elif any(dest.themes[THEME_IDX[t]] >= AVOID_THEME_THRESHOLD for t in intent.avoid_themes if t in THEME_IDX):
            removed["avoided_theme"] += 1
        elif dest.safety < MIN_SAFETY:
            removed["safety"] += 1
        elif enforce_flight and intent.max_flight_hours and q.flight_hours > intent.max_flight_hours:
            removed["flight_too_long"] += 1
        elif intent.budget_eur and budget_tolerance and q.min_total_eur > intent.budget_eur * budget_tolerance:
            removed["over_budget"] += 1
        else:
            kept.append(d)
    return kept, removed


def mmr_rerank(ids: List[str], scores: Dict[str, float], store, lam: float, max_per_country: int, k: int) -> List[str]:
    """Maximal Marginal Relevance on theme vectors + a per-country cap. Returns up to k ids, then the rest by score."""
    pool = sorted(ids, key=lambda d: -scores[d])
    if lam >= 1.0 and not max_per_country:
        return pool
    vec = {d: store.theme_matrix[store.idx[d]] / (np.linalg.norm(store.theme_matrix[store.idx[d]]) + 1e-9) for d in pool}
    chosen: List[str] = []
    countries: Counter = Counter()
    remaining = list(pool)
    while remaining and len(chosen) < k:
        best, best_val = None, -1e9
        for d in remaining:
            if max_per_country and countries[store.dests[d].country] >= max_per_country:
                continue
            sim = max((float(vec[d] @ vec[c]) for c in chosen), default=0.0)
            val = lam * scores[d] - (1 - lam) * sim
            if val > best_val:
                best, best_val = d, val
        if best is None:
            break
        chosen.append(best)
        countries[store.dests[best].country] += 1
        remaining.remove(best)
    return chosen + [d for d in pool if d not in chosen]


_EUR = re.compile(r"(?:EUR|€)\s*([\d,]+(?:\.\d+)?)")


def _numbers(obj: Any) -> Iterable[float]:
    """Yield every number in a facts structure, including numbers written inside strings (e.g. warnings)."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, str):
        for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", obj):
            yield float(m.group(0).replace(",", ""))
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)


def check_grounding(text: str, facts: Dict[str, Any]) -> Tuple[bool, List[float]]:
    """Every EUR amount quoted in `text` must exist in `facts` (rounded). Catches hallucinated prices."""
    allowed = {abs(round(x)) for x in _numbers(facts)} | {abs(int(x)) for x in _numbers(facts)}
    bad = []
    for m in _EUR.finditer(text):
        v = float(m.group(1).replace(",", ""))
        if round(v) not in allowed and int(v) not in allowed:
            bad.append(v)
    return not bad, bad
