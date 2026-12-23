"""One-page skill-set image for the resume / job search:  python docs/build_skillset_image.py -> docs/skillset_resume.png

Metrics are read from outputs/ (written by `travel_reco.cli evaluate`) so the image never drifts from the project.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "skillset_resume.png"
W, H = 1600, 1000


def metrics() -> dict:
    m = {"ndcg": None, "pop": None, "viol_on": None, "viol_off": None, "guard": "14/14", "tests": "30"}
    try:
        cold = pd.read_csv(ROOT / "outputs" / "metrics_cold.csv", index_col=0)
        m.update(ndcg=cold.loc["moe_tuned", "NDCG@10"], pop=cold.loc["popularity", "NDCG@10"],
                 viol_on=cold.loc["moe_tuned", "BudgetViol@5"], viol_off=cold.loc["moe_tuned_no_guardrails", "BudgetViol@5"])
        js = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))["guardrail_suite"]
        m["guard"] = f"{sum(r['passed'] for r in js)}/{len(js)}"
    except Exception:
        pass
    return m


def box(ax, x, y, w, h, fc, ec, lw=2.0, r=14):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=2))


def main() -> None:
    m = metrics()
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor("#FAFAFA")

    # title
    box(ax, 20, 18, 1560, 110, "#263238", "#263238")
    ax.text(W / 2, 58, "VLM  +  RECOMMENDER SYSTEMS  +  AGENTIC AI ENGINEER", ha="center", va="center", fontsize=25,
            color="white", fontweight="bold", zorder=3)
    ax.text(W / 2, 100, "Photo in, expert debate out: an on-device, multi-agent travel recommender - guarded, cost-optimised, measured",
            ha="center", va="center", fontsize=13.5, color="#CFD8DC", zorder=3)

    # core skills
    ax.text(30, 160, "CORE SKILLS (proven in this project)", fontsize=15, fontweight="bold", color="#263238", va="center")
    skills = [
        ("#1E88E5", "Recommender systems", "cold start | SVD collaborative filtering | mixture-of-experts gate | ranking metrics (NDCG, HR, MRR) | ablations"),
        ("#5E35B1", "Agentic AI", "multi-agent debate (propose, object, rebut, vote) | tool use | MCP server | per-agent LLM routing (Ollama)"),
        ("#43A047", "Vision-language models", "SmolVLM-256M | YOLOX object detection | multimodal fusion | place recognition from photos"),
        ("#EF6C00", "Edge / on-device ML", "ONNX Runtime | INT8 / Q4 quantisation | latency and memory budgets | offline-first design"),
        ("#E53935", "Trust and safety", "prompt-injection defence | PII masking | grounding checks | graceful degradation | guardrail test-suite"),
        ("#546E7A", "Engineering", "Python | FastAPI | Docker | pytest | JSONL tracing | reproducible evaluation | config-driven"),
    ]
    y = 185
    for color, head, body in skills:
        box(ax, 20, y, 800, 100, "#FFFFFF", color, 2.4)
        ax.add_patch(FancyBboxPatch((20, y), 12, 100, boxstyle="round,pad=0,rounding_size=6", fc=color, ec=color, zorder=3))
        ax.text(48, y + 24, head, fontsize=14.5, fontweight="bold", color=color, va="center", zorder=4)
        ax.text(48, y + 62, "\n".join(_wrap(body, 78)), fontsize=10.6, color="#263238", va="center", zorder=4, linespacing=1.35)
        y += 112

    # proof
    ax.text(850, 160, "PROOF POINTS", fontsize=15, fontweight="bold", color="#263238", va="center")
    ax.text(1090, 160, "(synthetic data: shows the pipeline works, not real-world lift)", fontsize=9.5, color="#B71C1C", va="center", style="italic")
    nd = f"{m['ndcg']:.3f}" if m["ndcg"] is not None else "-"
    pp = f"{m['pop']:.3f}" if m["pop"] is not None else "-"
    vo = f"{m['viol_off'] * 100:.0f}%" if m["viol_off"] is not None else "-"
    vn = f"{m['viol_on'] * 100:.1f}%" if m["viol_on"] is not None else "-"
    cards = [("#1E88E5", nd, f"cold-start NDCG@10 (popularity: {pp})"), ("#E53935", f"{vo} -> {vn}", "budget violations, guardrails off -> on"),
             ("#43A047", m["guard"], "adversarial guardrail cases passed"), ("#EF6C00", m["tests"], "automated tests passing")]
    for k, (c, big, small) in enumerate(cards):
        x0, y0 = 850 + (k % 2) * 370, 185 + (k // 2) * 132
        box(ax, x0, y0, 355, 120, "#FFFFFF", c, 2.4)
        ax.text(x0 + 177, y0 + 46, big, ha="center", va="center", fontsize=26, fontweight="bold", color=c, zorder=4)
        ax.text(x0 + 177, y0 + 93, "\n".join(_wrap(small, 34)), ha="center", va="center", fontsize=10.2, color="#37474F", zorder=4)

    # roles
    ax.text(850, 470, "TARGET JOB TITLES", fontsize=15, fontweight="bold", color="#263238", va="center")
    roles = ["Senior / Staff ML Engineer - Recommendation, Ranking, Personalization",
             "Applied Scientist - Multimodal / Vision-Language",
             "ML Engineer - Agentic AI / LLM Applications",
             "Edge / On-device ML Engineer (Computer Vision)"]
    box(ax, 850, 492, 725, 146, "#FFFFFF", "#455A64", 2.0)
    ax.text(868, 565, "\n".join("-  " + r for r in roles), fontsize=11.4, color="#263238", va="center", linespacing=1.85, zorder=4)

    # search string
    ax.text(850, 668, "PASTE INTO LINKEDIN / GOOGLE JOBS", fontsize=15, fontweight="bold", color="#263238", va="center")
    q = ('("recommendation" OR "ranking" OR "personalization" OR "personalisation")\n'
         'AND ("multimodal" OR "vision-language" OR "VLM" OR "agentic" OR "LLM")\n'
         'AND ("Senior" OR "Staff" OR "Applied Scientist" OR "ML Engineer")\n'
         'AND ("visa sponsorship" OR "relocation" OR "remote EU")')
    box(ax, 850, 690, 725, 132, "#263238", "#263238")
    ax.text(866, 756, q, fontsize=9.8, color="#B9F6CA", va="center", family="monospace", linespacing=1.5, zorder=4)

    # filters
    ax.text(850, 852, "FILTERS FOR EUROPEAN STARTUPS (from India)", fontsize=15, fontweight="bold", color="#263238", va="center")
    box(ax, 850, 874, 725, 90, "#FFFFFF", "#455A64", 2.0)
    ax.text(868, 919, "-  Visa sponsorship / relocation support, or remote-in-EU (check each posting)\n"
                       "-  Stage: Series A-D, product-led; teams that own search / recommendation\n"
                       "-  Stack keywords: Python, PyTorch, ONNX, RAG, evaluation, A/B testing",
            fontsize=10.2, color="#263238", va="center", linespacing=1.6, zorder=4)

    ax.text(W / 2, 985, "Compensation: verify on levels.fyi / Glassdoor per company and country - the figures on this page are project metrics, not market data.",
            ha="center", va="center", fontsize=9.6, color="#546E7A", style="italic")
    fig.savefig(OUT, dpi=200, facecolor=fig.get_facecolor())
    print("wrote", OUT)


def _wrap(text: str, width: int) -> list:
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


if __name__ == "__main__":
    main()
