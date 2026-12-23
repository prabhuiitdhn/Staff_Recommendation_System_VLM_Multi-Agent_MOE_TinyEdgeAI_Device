"""VLM interface: image -> theme tag distribution. Swap mock <-> SmolVLM via config."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict

import numpy as np

from ..constants import THEMES


class BaseVLM(ABC):
    name = "base"

    @abstractmethod
    def tag_image(self, path: str | Path) -> Dict[str, float]:
        """Return theme -> probability (sums to 1) for one image."""

    def caption(self, path: str | Path) -> str:
        return ""

    def identify_place(self, path: str | Path) -> str:
        """Free-text answer to 'which city/landmark is this?' (empty if the backend cannot tell)."""
        return ""


def normalize_tags(scores: Dict[str, float]) -> Dict[str, float]:
    v = np.array([max(0.0, scores.get(t, 0.0)) for t in THEMES], dtype=float)
    v = v / v.sum() if v.sum() > 0 else np.full(len(THEMES), 1 / len(THEMES))
    return {t: float(x) for t, x in zip(THEMES, v)}


class VisionIndex:
    """Caches fused (VLM + detector) vibe vectors of the destination catalogue images, stored as JSON."""

    def __init__(self, analyzer, store, cache_dir: str | Path):
        self.analyzer = analyzer
        cache = Path(cache_dir) / f"vision_{analyzer.name}_{Path(store.image_dir).name}.json"
        if cache.exists():
            ev = json.loads(cache.read_text(encoding="utf-8"))
        else:
            ev = {}
            for d in store.dest_ids:
                e = analyzer.analyze(store.image_path(d))
                ev[d] = {"vlm": e.vlm_tags, "det": e.det_tags, "objects": e.objects, "vibe": e.vibe}
            cache.write_text(json.dumps(ev), encoding="utf-8")
        self.evidence = ev
        self.tags: Dict[str, Dict[str, float]] = {d: ev[d]["vibe"] for d in store.dest_ids}
        self.matrix = np.stack([[self.tags[d][t] for t in THEMES] for d in store.dest_ids])

    def accuracy(self, store) -> Dict[str, float]:
        """Top-1 theme accuracy vs the generator's true dominant theme, for VLM alone, detector alone and fused."""
        out = {}
        for key in ("vlm", "det", "vibe"):
            hits = []
            for d in store.dest_ids:
                tags = self.evidence[d][key]
                hits.append(sum(tags.values()) > 0 and max(tags, key=tags.get) == store.true_dominant[d])
            out[{"vibe": "fused"}.get(key, key)] = float(np.mean(hits))
        return out
