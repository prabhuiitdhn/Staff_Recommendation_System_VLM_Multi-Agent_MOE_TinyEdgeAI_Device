"""Object detector interface + two backends, and the object -> travel-theme evidence map.

- MockDetector : offline colour-region 'detector' that works on the procedural demo scenes (stand-in for YOLO).
- YoloxOnnxDetector: real YOLOX-tiny/s ONNX model (COCO classes) on ONNX Runtime, the tiny-device path.
Both return Detection(label, score); `detections_to_themes` turns labels into a theme distribution.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..constants import THEMES


@dataclass
class Detection:
    label: str
    score: float
    box: Optional[Tuple[float, float, float, float]] = None


# label -> {theme: weight}. Mock-region labels first, then a COCO subset (what YOLOS actually emits).
OBJECT_TO_THEME: Dict[str, Dict[str, float]] = {
    "sea": {"beach": 1.0}, "sand": {"beach": 1.0}, "building": {"culture": 1.0}, "night_sky": {"nightlife": 0.8},
    "neon_light": {"nightlife": 1.0}, "grass": {"family": 0.6, "nature": 0.4}, "mountain": {"nature": 1.0},
    "rock_peak": {"adventure": 1.0}, "sunset_sky": {"adventure": 0.8}, "table": {"food": 1.0}, "plate": {"food": 1.0},
    "storefront": {"shopping": 1.0}, "toy_ball": {"family": 1.0},
    # COCO
    "surfboard": {"beach": 0.7, "adventure": 0.5}, "umbrella": {"beach": 1.0}, "boat": {"beach": 0.8, "nature": 0.2},
    "kite": {"beach": 0.6, "family": 0.4}, "skis": {"adventure": 1.0}, "snowboard": {"adventure": 1.0},
    "backpack": {"adventure": 0.6, "nature": 0.4}, "bicycle": {"adventure": 0.5, "culture": 0.2},
    "bird": {"nature": 1.0}, "horse": {"nature": 0.7, "adventure": 0.3}, "elephant": {"nature": 1.0},
    "giraffe": {"nature": 1.0}, "zebra": {"nature": 1.0}, "bear": {"nature": 1.0}, "cow": {"nature": 0.8},
    "bench": {"culture": 0.4, "family": 0.2}, "clock": {"culture": 1.0}, "fire hydrant": {"culture": 0.2},
    "pizza": {"food": 1.0}, "cake": {"food": 1.0}, "sandwich": {"food": 1.0}, "bowl": {"food": 0.8},
    "cup": {"food": 0.6}, "fork": {"food": 0.8}, "knife": {"food": 0.8}, "wine glass": {"food": 0.5, "nightlife": 0.7},
    "bottle": {"nightlife": 0.6, "food": 0.3}, "dining table": {"food": 1.0}, "handbag": {"shopping": 1.0},
    "suitcase": {"shopping": 0.4, "culture": 0.2}, "tie": {"shopping": 0.6}, "sports ball": {"family": 0.7},
    "teddy bear": {"family": 1.0}, "frisbee": {"family": 0.6, "beach": 0.3}, "traffic light": {"culture": 0.3},
    "potted plant": {"nature": 0.5}, "car": {"culture": 0.2}, "bus": {"culture": 0.3}, "train": {"culture": 0.3},
}


def detections_to_themes(dets: List[Detection]) -> Dict[str, float]:
    """Score-weighted vote over themes; returns a distribution (all zeros if nothing informative was seen)."""
    v = np.zeros(len(THEMES))
    for d in dets:
        for t, w in OBJECT_TO_THEME.get(d.label, {}).items():
            v[THEMES.index(t)] += w * d.score
    if v.sum() <= 0:
        return {t: 0.0 for t in THEMES}
    v /= v.sum()
    return {t: float(x) for t, x in zip(THEMES, v)}


class BaseDetector(ABC):
    name = "base"

    @abstractmethod
    def detect(self, path: str | Path) -> List[Detection]: ...


# (label, RGB) palette used by the mock detector. Ambiguous 'sky'/'wall' tones are left out on purpose.
_PALETTE = [
    ("sea", (30, 120, 200)), ("sand", (235, 215, 160)), ("building", (165, 140, 110)), ("night_sky", (25, 20, 55)),
    ("neon_light", (255, 40, 200)), ("neon_light", (40, 230, 255)), ("grass", (80, 170, 75)),
    ("mountain", (70, 110, 80)), ("rock_peak", (75, 45, 35)), ("sunset_sky", (245, 150, 70)),
    ("table", (185, 95, 45)), ("plate", (245, 235, 220)), ("storefront", (230, 70, 110)),
    ("storefront", (170, 100, 220)), ("storefront", (110, 200, 140)), ("toy_ball", (250, 60, 60)),
    ("toy_ball", (60, 120, 250)), ("ignore", (140, 200, 245)), ("ignore", (225, 205, 170)), ("ignore", (245, 245, 250)),
    ("ignore", (255, 230, 90)), ("ignore", (110, 105, 100)),
]


class MockDetector(BaseDetector):
    """Colour-region proposals -> named 'objects' with area fraction as score. Not a real detector."""
    name = "mockdet"

    def detect(self, path: str | Path) -> List[Detection]:
        px = np.asarray(Image.open(path).convert("RGB").resize((64, 48)), dtype=np.float32).reshape(-1, 3)
        pal = np.array([c for _, c in _PALETTE], dtype=np.float32)
        near = np.argmin(((px[:, None, :] - pal[None, :, :]) ** 2).sum(-1), axis=1)
        acc: Dict[str, float] = {}
        for i, n in zip(*np.unique(near, return_counts=True)):
            label = _PALETTE[i][0]
            if label != "ignore":
                acc[label] = acc.get(label, 0.0) + n / len(px)
        return [Detection(l, s) for l, s in sorted(acc.items(), key=lambda kv: -kv[1]) if s >= 0.03]


COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> List[int]:
    order, keep = scores.argsort()[::-1], []
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        if not rest.size:
            break
        w = (np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0])).clip(0)
        h = (np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1])).clip(0)
        inter = w * h
        order = rest[inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9) <= iou]
    return keep


class YoloxOnnxDetector(BaseDetector):
    """YOLOX (tiny/s) ONNX on ONNX Runtime. Pipeline: letterbox -> raw BGR 0..255 -> ORT -> grid decode -> per-class NMS."""
    name = "yolox"

    def __init__(self, model_path: str | Path, conf: float = 0.30, iou: float = 0.45, intra_threads: int = 0,
                 default_size: int = 416):
        from ..runtime.ort_session import OrtSession
        self.sess = OrtSession(model_path, intra_threads=intra_threads)
        self.inp = self.sess.input_names[0]
        shp = self.sess.input_shape(self.inp)
        self.size = int(shp[2]) if len(shp) == 4 and isinstance(shp[2], int) else default_size
        self.conf, self.iou = conf, iou
        grids, strides = [], []
        for s in (8, 16, 32):
            n = self.size // s
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            g = np.stack((xv, yv), axis=2).reshape(-1, 2)
            grids.append(g)
            strides.append(np.full((len(g), 1), s))
        self.grid, self.stride = np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def detect(self, path: str | Path) -> List[Detection]:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        r = min(self.size / w, self.size / h)
        resized = img.resize((int(round(w * r)), int(round(h * r))), Image.BILINEAR)
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        arr = np.asarray(resized)
        canvas[:arr.shape[0], :arr.shape[1]] = arr                      # YOLOX pads bottom/right
        bgr = canvas[:, :, ::-1]
        x = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None].astype(np.float32))   # raw 0..255, no scaling
        raw = np.squeeze(self.sess.run({self.inp: x})[0], axis=0)
        xy = (raw[:, :2] + self.grid) * self.stride
        wh = np.exp(raw[:, 2:4]) * self.stride
        cls = raw[:, 5:]
        cid = cls.argmax(1)
        score = raw[:, 4] * cls[np.arange(len(cls)), cid]
        k = score >= self.conf
        if not k.any():
            return []
        boxes = np.concatenate([xy[k] - wh[k] / 2, xy[k] + wh[k] / 2], axis=1) / r
        sc, cid = score[k], cid[k]
        off = cid[:, None].astype(np.float32) * (boxes.max() + 1.0)        # class-aware NMS via coordinate offset
        keep = _nms(boxes + off, sc, self.iou)[:50]
        return [Detection(COCO80[int(cid[i])], float(sc[i]), tuple(float(v) for v in boxes[i])) for i in keep]
