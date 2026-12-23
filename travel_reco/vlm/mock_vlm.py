"""Offline stand-in for a VLM: nearest-centroid classifier on a 6x6 colour grid of procedural scenes."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

from ..constants import THEMES
from ..data.images import pixel_features, render_scene
from .base import BaseVLM, normalize_tags


class MockVLM(BaseVLM):
    name = "mock"

    def __init__(self, n_proto: int = 24, seed: int = 1234, temperature: float = 3.0):
        rng = np.random.default_rng(seed)    # prototypes use a different seed than the catalogue images
        self.centroids = np.stack([
            np.mean([pixel_features(render_scene(t, rng)) for _ in range(n_proto)], axis=0) for t in THEMES])
        self.tau = temperature

    def tag_image(self, path: str | Path) -> Dict[str, float]:
        f = pixel_features(Image.open(path))
        d2 = ((self.centroids - f) ** 2).sum(axis=1)
        logits = -(d2 - d2.min()) / self.tau
        p = np.exp(logits)
        return normalize_tags(dict(zip(THEMES, p)))
