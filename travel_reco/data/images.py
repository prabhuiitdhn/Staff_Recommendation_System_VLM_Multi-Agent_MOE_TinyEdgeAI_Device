"""Tiny procedural 'travel photo' renderer so the VLM stage runs offline with real pixels."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

SIZE = (160, 120)


def _j(rng: np.random.Generator, c, amt: int = 18):
    return tuple(int(np.clip(v + rng.integers(-amt, amt + 1), 0, 255)) for v in c)


def _gradient(d: ImageDraw.ImageDraw, top, bottom, h: int, w: int):
    for y in range(h):
        t = y / max(1, h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3)))


def render_scene(theme: str, rng: np.random.Generator) -> Image.Image:
    w, h = SIZE
    img = Image.new("RGB", SIZE)
    d = ImageDraw.Draw(img)
    if theme == "beach":
        _gradient(d, _j(rng, (120, 190, 245)), _j(rng, (190, 225, 250)), int(h * .45), w)
        d.rectangle([0, int(h * .45), w, int(h * .62)], fill=_j(rng, (30, 120, 200)))
        d.rectangle([0, int(h * .62), w, h], fill=_j(rng, (235, 215, 160)))
        d.ellipse([w * .7, 8, w * .7 + 22, 30], fill=_j(rng, (255, 230, 90)))
    elif theme == "culture":
        d.rectangle([0, 0, w, h], fill=_j(rng, (225, 205, 170)))
        for i in range(7):
            x, bh = i * (w // 7), int(rng.integers(40, 85))
            d.rectangle([x, h - bh, x + w // 7 - 3, h], fill=_j(rng, (165, 140, 110)))
        d.ellipse([w * .4, h * .2, w * .6, h * .5], fill=_j(rng, (140, 110, 90)))
        d.rectangle([0, int(h * .88), w, h], fill=_j(rng, (110, 105, 100)))
    elif theme == "nightlife":
        d.rectangle([0, 0, w, h], fill=_j(rng, (20, 15, 45), 8))
        for i in range(6):
            x, bh = i * (w // 6), int(rng.integers(30, 75))
            d.rectangle([x, h - bh, x + w // 6 - 4, h], fill=_j(rng, (35, 30, 70), 8))
        for _ in range(45):
            x, y = int(rng.integers(0, w)), int(rng.integers(5, h))
            d.ellipse([x, y, x + 4, y + 4], fill=_j(rng, [(255, 40, 200), (40, 230, 255), (255, 230, 60)][int(rng.integers(0, 3))], 10))
    elif theme == "nature":
        _gradient(d, _j(rng, (130, 190, 240)), _j(rng, (200, 230, 250)), int(h * .5), w)
        for i in range(4):
            cx, top = int(rng.integers(0, w)), int(rng.integers(25, 55))
            d.polygon([(cx - 55, h * .7), (cx, top), (cx + 55, h * .7)], fill=_j(rng, (70, 110, 80)))
            d.polygon([(cx - 10, top + 14), (cx, top), (cx + 10, top + 14)], fill=(245, 245, 250))
        d.rectangle([0, int(h * .7), w, h], fill=_j(rng, (50, 140, 60)))
    elif theme == "food":
        d.rectangle([0, 0, w, h], fill=_j(rng, (185, 95, 45)))
        for _ in range(7):
            x, y, r = int(rng.integers(10, w - 40)), int(rng.integers(10, h - 40)), int(rng.integers(14, 26))
            d.ellipse([x, y, x + 2 * r, y + 2 * r], fill=_j(rng, (245, 235, 220)))
            d.ellipse([x + r // 2, y + r // 2, x + 3 * r // 2, y + 3 * r // 2], fill=_j(rng, [(210, 50, 40), (80, 160, 60), (240, 180, 40)][int(rng.integers(0, 3))], 12))
    elif theme == "adventure":
        _gradient(d, _j(rng, (240, 120, 50)), _j(rng, (250, 190, 100)), int(h * .6), w)
        for i in range(5):
            cx = i * (w // 4) + int(rng.integers(-10, 10))
            d.polygon([(cx - 40, h), (cx, int(rng.integers(25, 60))), (cx + 40, h)], fill=_j(rng, (75, 45, 35)))
        d.rectangle([0, int(h * .88), w, h], fill=_j(rng, (60, 35, 28)))
    elif theme == "shopping":
        d.rectangle([0, 0, w, h], fill=_j(rng, (245, 245, 250), 6))
        for r in range(3):
            for c in range(5):
                col = [(230, 70, 110), (70, 140, 230), (250, 190, 50), (110, 200, 140), (170, 100, 220)][int(rng.integers(0, 5))]
                d.rectangle([c * (w // 5) + 3, r * (h // 3) + 4, (c + 1) * (w // 5) - 3, (r + 1) * (h // 3) - 4], fill=_j(rng, col, 12))
    else:  # family
        _gradient(d, _j(rng, (140, 200, 250)), _j(rng, (210, 235, 255)), int(h * .55), w)
        d.rectangle([0, int(h * .55), w, h], fill=_j(rng, (110, 200, 90)))
        for _ in range(9):
            x, y, r = int(rng.integers(5, w - 20)), int(rng.integers(int(h * .5), h - 20)), int(rng.integers(6, 12))
            d.ellipse([x, y, x + 2 * r, y + 2 * r], fill=_j(rng, [(250, 60, 60), (250, 220, 40), (60, 120, 250)][int(rng.integers(0, 3))], 10))
        d.ellipse([w * .08, 8, w * .08 + 24, 32], fill=_j(rng, (255, 230, 90)))
    return img


def pixel_features(img: Image.Image) -> np.ndarray:
    """6x6 grid of mean RGB (108-d): a cheap global descriptor used by the mock VLM."""
    return np.asarray(img.convert("RGB").resize((6, 6), Image.BILINEAR), dtype=np.float32).reshape(-1) / 255.0
