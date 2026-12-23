"""Real-photo benchmark: how well do the on-device models tell travel themes apart on REAL scene photos (Places365 sample)?

Labels come from a Places365-category -> theme mapping, so they are noisy by construction (a 'bridge' is 'culture' here);
read the numbers as a sanity check of the vision stack, not as a leaderboard.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..constants import THEMES

log = logging.getLogger("eval.real_photos")


def _argmax(tags: Dict[str, float]):
    return max(tags, key=tags.get) if sum(tags.values()) > 0 else None


def run_benchmark(analyzer, rows: List[Dict[str, str]], per_theme: int = 20, seed: int = 0) -> Dict:
    rng = random.Random(seed)
    pick: List[Dict[str, str]] = []
    for t in THEMES:
        pool = [r for r in rows if r["theme"] == t]
        rng.shuffle(pool)
        pick += pool[:per_theme]
    hits = {"vlm": [], "detector": [], "fused": []}
    confusion = np.zeros((len(THEMES), len(THEMES)), dtype=int)
    samples = []
    for i, r in enumerate(pick):
        ev = analyzer.analyze(r["path"])
        pred = {"vlm": _argmax(ev.vlm_tags), "detector": _argmax(ev.det_tags), "fused": _argmax(ev.vibe)}
        for k, p in pred.items():
            hits[k].append(p == r["theme"])
        confusion[THEMES.index(r["theme"]), THEMES.index(pred["fused"])] += 1
        if i % 16 == 0:
            samples.append({"file": r["file"], "category": r["category"], "label": r["theme"], "caption": ev.caption[:140],
                            "objects": ev.objects, "pred_fused": pred["fused"]})
        if i % 20 == 0:
            log.info("%d/%d photos", i, len(pick))
    per_theme_acc = {t: float(np.mean([h for h, r in zip(hits["fused"], pick) if r["theme"] == t])) for t in THEMES}
    return {"n": len(pick), "per_theme": per_theme, "chance": 1 / len(THEMES),
            "accuracy": {k: float(np.mean(v)) for k, v in hits.items()},
            "per_theme_accuracy_fused": per_theme_acc, "confusion_fused": confusion.tolist(), "themes": THEMES,
            "samples": samples}


def write_report(res: Dict, out_dir: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "real_photo_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    cm = np.array(res["confusion_fused"])
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=160)
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(THEMES)))
    ax.set_xticklabels(THEMES, rotation=40, ha="right")
    ax.set_yticks(range(len(THEMES)))
    ax.set_yticklabels(THEMES)
    for i in range(len(THEMES)):
        for j in range(len(THEMES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "#263238")
    ax.set_xlabel("predicted theme (fused VLM + detector)")
    ax.set_ylabel("label (Places365 category -> theme)")
    a = res["accuracy"]
    ax.set_title(f"Real photos, n={res['n']}: fused {a['fused']:.0%} | VLM {a['vlm']:.0%} | chance {res['chance']:.0%}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "real_photo_confusion.png")
    plt.close(fig)
