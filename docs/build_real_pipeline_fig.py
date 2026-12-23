"""One-page, high-level picture: real open data -> on-device models -> agents debate -> recommendation -> tiny device.
Run: python docs/build_real_pipeline_fig.py   (writes docs/figures/fig13_real_data_to_device.png)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
bench = json.loads((ROOT / "outputs" / "real_photo_benchmark.json").read_text(encoding="utf-8"))
acc = bench["accuracy"]

BOXES = [  # (x, title, lines, colour)
    (0.2, "1  REAL DATA", ["Places365 photos (open)", "your reference photos", "synthetic users + prices"], "#E3F2FD"),
    (3.5, "2  SEE", ["YOLOX-tiny (objects)", "SmolVLM-256M (caption)", "-> theme vibe + place"], "#E8F5E9"),
    (6.8, "3  DEBATE", ["7 expert agents", "interest | cost | collab", "context | planner | skeptic"], "#FFF3E0"),
    (10.1, "4  DECIDE", ["guardrails (budget, safety)", "MoE ranking + explanation", "same-price anchor city"], "#F3E5F5"),
    (13.4, "5  DEPLOY", ["ONNX -> flexibin (board)", "Python host wrapper", "severity router"], "#FFEBEE"),
]

fig, ax = plt.subplots(figsize=(16, 6.2), dpi=200)
ax.set_xlim(0, 16.8)
ax.set_ylim(0, 6.2)
ax.axis("off")
ax.text(8.4, 5.75, "Real open data  ->  on-device VLM  ->  expert debate  ->  guarded trip  ->  tiny device",
        ha="center", fontsize=16, weight="bold", color="#263238")
for x, title, lines, col in BOXES:
    ax.add_patch(FancyBboxPatch((x, 2.5), 3.0, 2.5, boxstyle="round,pad=0.05,rounding_size=0.15", fc=col, ec="#546E7A", lw=1.6))
    ax.text(x + 1.5, 4.6, title, ha="center", fontsize=13, weight="bold", color="#263238")
    for i, ln in enumerate(lines):
        ax.text(x + 1.5, 3.9 - 0.5 * i, ln, ha="center", fontsize=10.5, color="#37474F")
for x in (3.25, 6.55, 9.85, 13.15):
    ax.annotate("", xy=(x + 0.3, 3.75), xytext=(x, 3.75), arrowprops=dict(arrowstyle="-|>", lw=2, color="#546E7A"))

notes = [
    (0.2, f"Measured on real photos\n(n={bench['n']}, 8 themes):\nfused {acc['fused']:.0%}, VLM {acc['vlm']:.0%}, chance {bench['chance']:.0%}"),
    (3.5, "On a desktop CPU: ~2.3 s/photo,\n~0.9-1.4 GB RAM, models stay local\n(no huggingface.co by default)"),
    (6.8, "Debate improves explanations\nand budget safety, not accuracy\n(honest null result)"),
    (10.1, "Budget violations 23% -> 0.1%\nguardrail suite 14/14\n(on synthetic users)"),
    (13.4, "Converter script written,\nNOT run here; SDK names are\nassumptions to verify on board"),
]
for x, t in notes:
    ax.text(x + 1.5, 1.7, t, ha="center", va="top", fontsize=9.5, color="#455A64", style="italic")
ax.text(8.4, 0.25, "Real: photos, VLM/detector weights, photo-theme accuracy.   Synthetic: users, bookings, prices "
        "(no open dataset has all of them).", ha="center", fontsize=10.5, color="#B71C1C")
fig.savefig(ROOT / "docs" / "figures" / "fig13_real_data_to_device.png", bbox_inches="tight", facecolor="white")
print("saved fig13")
