"""Latency-aware decision layer: pick HOW MUCH of the pipeline to run from the severity of what the detector sees.

Why: on a tiny device the VLM costs seconds, the detector milliseconds. For a time-critical decision you must not wait for
language. Policy (all knobs in amba_config.yaml -> decision):

    detector (fast, always)  ->  severity  ->  route
        CRITICAL : act on the detector result alone, no VLM wait (max_new_tokens = 0)
        HIGH     : run the VLM with a SHORT answer (few tokens) -> bounded latency
        MEDIUM   : normal VLM answer
        LOW      : skip the VLM (nothing to explain)

Every stage is timed and compared with its budget, so a slow run is visible in the output (budget_ok / over_budget).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

LEVELS = ["low", "medium", "high", "critical"]


@dataclass
class Detection:
    label: str
    score: float
    box: Optional[tuple] = None


@dataclass
class Decision:
    severity: str
    severity_score: int
    route: str                                   # detector_only | vlm_short | vlm_full | skip
    action: str
    vlm_text: str = ""
    timings_ms: Dict[str, float] = field(default_factory=dict)
    over_budget: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


def severity_from_detections(dets: List[Detection], rules: Dict[str, int], min_score: float = 0.3) -> tuple[str, int, List[str]]:
    """Highest rule wins; many objects of one kind raise the level by one (crowding)."""
    best, why, counts = 0, [], {}
    for d in dets:
        if d.score < min_score:
            continue
        pts = int(rules.get(d.label, 0))
        counts[d.label] = counts.get(d.label, 0) + 1
        if pts > best:
            best = pts
        if pts:
            why.append(f"{d.label} {d.score:.2f} (+{pts})")
    if any(n >= 3 and rules.get(lbl, 0) >= 2 for lbl, n in counts.items()):
        best += 1
        why.append("crowding: 3+ objects of a risky class")
    level = "critical" if best >= 4 else "high" if best == 3 else "medium" if best == 2 else "low"
    return level, best, why


class DecisionRouter:
    def __init__(self, cfg, detector: Callable[[Any], List[Detection]], vlm=None):
        """detector: image -> [Detection] (e.g. a YOLOX wrapper); vlm: a started VLMAmbaFwk (or None)."""
        d = cfg.decision
        self.budgets, self.max_tokens, self.rules = d["budgets_ms"], d["max_new_tokens"], d["severity_rules"]
        self.detector, self.vlm = detector, vlm

    def decide(self, image, question: str = "Describe the situation in one sentence.") -> Decision:
        tm: Dict[str, float] = {}
        t0 = time.perf_counter()
        dets = self.detector(image)
        tm["detector"] = (time.perf_counter() - t0) * 1000
        level, pts, why = severity_from_detections(dets, self.rules)
        n_tokens = int(self.max_tokens.get(level, 0))
        text, route = "", {"critical": "detector_only", "low": "skip"}.get(level, "vlm_short" if level == "high" else "vlm_full")
        if n_tokens > 0 and self.vlm is not None:
            t1 = time.perf_counter()
            rc = self.vlm.vlm_amba_main(image, question, max_new_tokens=n_tokens)
            tm["vlm_total"] = (time.perf_counter() - t1) * 1000
            tm.update({k: v for k, v in self.vlm.timings.items() if k.endswith("_ms")})
            text = self.vlm.get_text() if rc == 0 else f"(vlm error {rc})"
        elif n_tokens > 0:
            route = "detector_only"
        action = {"critical": "ACT NOW on detector evidence", "high": "alert + short explanation",
                  "medium": "log + explanation", "low": "no action"}[level]
        over = []
        if tm["detector"] > self.budgets["detector"]:
            over.append("detector")
        if "vision_ms" in tm and tm["vision_ms"] > self.budgets["vision"]:
            over.append("vision")
        if "first_token_ms" in tm and tm["first_token_ms"] > self.budgets["first_token"]:
            over.append("first_token")
        return Decision(level, pts, route, action, text, {k: round(v, 1) for k, v in tm.items()}, over, why)
