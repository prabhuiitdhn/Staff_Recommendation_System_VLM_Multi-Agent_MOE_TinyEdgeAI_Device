"""ImageAnalyzer: fuses VLM scene tags + detector evidence into one 'vibe', and resolves which catalogue city a photo shows."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from ..constants import THEMES
from .base import BaseVLM, normalize_tags
from .detector import BaseDetector, detections_to_themes


@dataclass
class ImageEvidence:
    vlm_tags: Dict[str, float]
    det_tags: Dict[str, float]
    objects: List[str] = field(default_factory=list)
    vibe: Dict[str, float] = field(default_factory=dict)
    caption: str = ""
    place_text: str = ""
    reference: Dict[str, float] = field(default_factory=dict)      # dest_id -> confidence the photo shows it


def _city_index() -> Dict[str, str]:
    from ..agents.intent_rules import DEST_NAMES
    idx = dict(DEST_NAMES)
    idx.update({"venezia": "VCE", "roma": "FCO", "wien": "VIE", "praha": "PRG", "lisboa": "LIS"})
    return idx


class ImageAnalyzer:
    """vibe = (1 - w) * VLM + w * detector. With no informative detections the VLM vibe is used unchanged."""

    def __init__(self, vlm: BaseVLM, detector: BaseDetector | None, detector_weight: float = 0.25):
        self.vlm, self.detector, self.w = vlm, detector, detector_weight
        self._cities = _city_index()

    @property
    def name(self) -> str:
        return f"{self.vlm.name}+{self.detector.name if self.detector else 'nodet'}"

    def resolve_place(self, place_text: str, caption: str) -> Dict[str, float]:
        """Match the VLM's answer to catalogue cities. An explicit place answer is trusted more than a caption mention."""
        found: Dict[str, float] = {}
        for text, conf in ((place_text, 0.9), (caption, 0.6)):
            for name in sorted(self._cities, key=len, reverse=True):
                if re.search(rf"\b{re.escape(name)}\b", text.lower()):
                    found[self._cities[name]] = max(found.get(self._cities[name], 0.0), conf)
        return found

    def analyze(self, path: str | Path) -> ImageEvidence:
        vtags = self.vlm.tag_image(path)
        caption, place = self.vlm.caption(path), self.vlm.identify_place(path)
        reference = self.resolve_place(place, caption)
        if self.detector is None:
            return ImageEvidence(vtags, {t: 0.0 for t in THEMES}, [], vtags, caption, place, reference)
        dets = self.detector.detect(path)
        dtags = detections_to_themes(dets)
        objects = list(dict.fromkeys(d.label for d in sorted(dets, key=lambda d: -d.score)))[:5]
        if sum(dtags.values()) <= 0:
            return ImageEvidence(vtags, dtags, objects, vtags, caption, place, reference)
        v = np.array([(1 - self.w) * vtags[t] + self.w * dtags[t] for t in THEMES])
        return ImageEvidence(vtags, dtags, objects, normalize_tags(dict(zip(THEMES, v))), caption, place, reference)

    def analyze_many(self, paths: Sequence[str | Path]) -> ImageEvidence:
        """Several reference photos -> one evidence: mean vibe, union of objects, reference = vote share per city."""
        evs = [self.analyze(p) for p in paths]
        if len(evs) == 1:
            return evs[0]
        vibe = normalize_tags({t: float(np.mean([e.vibe[t] for e in evs])) for t in THEMES})
        votes: Dict[str, float] = {}
        for e in evs:
            for d, c in e.reference.items():
                votes[d] = votes.get(d, 0.0) + c / len(evs)
        return ImageEvidence(
            vlm_tags=normalize_tags({t: float(np.mean([e.vlm_tags[t] for e in evs])) for t in THEMES}),
            det_tags={t: float(np.mean([e.det_tags[t] for e in evs])) for t in THEMES},
            objects=list(dict.fromkeys(o for e in evs for o in e.objects))[:6], vibe=vibe,
            caption=" | ".join(e.caption for e in evs if e.caption), place_text=" | ".join(e.place_text for e in evs),
            reference=votes)
