"""Builds docs/architecture.drawio (editable in draw.io) and docs/architecture.png (print quality) from ONE shared spec.

Run:  python docs/build_diagram.py
"""
from __future__ import annotations

from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
W, H = 2600, 2290
DPI = 150          # 2600 px / 100 * 150 = 3900 px wide

# lanes: (id, title, y, h, fill, stroke)
LANES = [
    ("L1", "INPUTS", 95, 165, "#E3F2FD", "#1E88E5"),
    ("L2", "INPUT GUARDRAILS (text path)", 275, 100, "#FFEBEE", "#E53935"),
    ("L3", "UNDERSTANDING  (on-device VLM + detector, LLM for language)", 390, 215, "#E8F5E9", "#43A047"),
    ("L4", "QUOTES AND CANDIDATE RETRIEVAL", 620, 170, "#FFF8E1", "#F9A825"),
    ("L5", "7  MIXTURE OF EXPERTS  (parallel, deterministic scores in [0,1], each explainable)", 805, 200, "#EDE7F6", "#5E35B1"),
    ("L6", "OUTPUT GUARDRAILS", 1115, 165, "#FFEBEE", "#E53935"),
    ("L7", "EXPERT DEBATE ROOM  -  7 expert agents take part in every round; the trip is the outcome of the argument (flow runs right to left)",
     1295, 250, "#FFF3E0", "#EF6C00"),
    ("L8", "PLAN AND EXPLAIN  (the LLM only phrases verified facts)", 1560, 150, "#E0F7FA", "#00ACC1"),
    ("L9", "RESPONSE", 1725, 90, "#E8EAF6", "#3949AB"),
    ("L10", "AROUND THE PIPELINE", 1830, 185, "#F5F5F5", "#757575"),
    ("L11", "FROM REAL DATA TO A TINY DEVICE  (the deployment story; see docs/REAL_DATA.md and docs/ONNX_TO_FLEXIBIN_GUIDE.md)", 2030, 235, "#FBE9E7", "#D84315"),
]

N = []   # (id, label, x, y, w, h, fill, stroke, fontsize)


def node(i, label, x, y, w, h, fill="#FFFFFF", stroke="#455A64", fs=11):
    N.append((i, label, x, y, w, h, fill, stroke, fs))


node("title", "MULTI-AGENT MoE TRAVEL RECOMMENDER  -  photo in, expert debate out: guarded, cost-optimised trips (text + reference photos)",
     40, 20, 2520, 55, "#263238", "#263238", 17)
node("img", "REFERENCE PHOTOS (optional)\nplaces the user wants to visit\ne.g. Venice: Rialto, canals", 80, 135, 560, 105, stroke="#1E88E5")
node("cfg", "CONFIG + LOCAL MODELS\nSmolVLM-256M ONNX, YOLOX-tiny ONNX\nOllama / mock LLM, price tables", 680, 135, 560, 105, stroke="#1E88E5")
node("text", "USER REQUEST (text)\n\"6 days in June from Amsterdam,\nbeaches + food, EUR 2500\"", 1280, 135, 560, 105, stroke="#1E88E5")
node("user", "USER PROFILE + BOOKING HISTORY\n(optional) no history = cold start", 1880, 135, 640, 105, stroke="#1E88E5")
node("gin", "1  INPUT GUARD\nsanitise | block prompt injection | mask PII | cap length", 1280, 310, 560, 55, "#FFFFFF", "#E53935", 11)
node("photo", "2  PHOTO ANALYZER (on device, ONNX Runtime)\nSmolVLM: caption | 'which city?' | theme word\nYOLOX: objects -> theme evidence\nfused vibe + reference city (vote over photos)",
     80, 430, 860, 165, stroke="#43A047")
node("intent", "3  INTENT AGENT\nLLM (Ollama / mock) -> strict JSON, schema check,\nregex cross-check of numbers\nbudget | days | month | origin | themes | avoid | same-price",
     980, 430, 880, 165, stroke="#43A047")
node("interest", "4  INTEREST VECTOR\nlong-term history + session intent\n+ anchor-city themes\n(8 themes, sums to 1)", 1900, 430, 620, 165, stroke="#43A047")
node("anchor", "5b  ANCHOR LOGIC\n'same price' -> budget = photo-city cost + 15%\nphoto city always a candidate", 80, 660, 580, 120, stroke="#F9A825")
node("quotes", "5  QUOTE ENGINE (PriceBook)\nflight + hotel tier + daily cost, season price,\ncheapest-month search (+/- 1 month)", 700, 660, 760, 120, stroke="#F9A825")
node("cands", "6  CANDIDATE GENERATION\nSVD collaborative (cold start: fold-in) + content\n+ popularity -> reciprocal-rank fusion, drop visited",
     1500, 660, 1020, 120, stroke="#F9A825")
EX = [("e_ref", "REFERENCE expert\nsimilar to the city\nin the photo"),
      ("e_cost", "COST expert\nbudget fit and value\nfor money"),
      ("e_ctx", "CONTEXT expert\nseason fit | safety\nflight hours"),
      ("e_int", "INTEREST expert\ncosine(theme profile,\ninterest vector)"),
      ("e_col", "COLLAB expert\nSVD similar travellers\n+ popularity prior"),
      ("e_vis", "VISION expert\nphoto vibe vs\ncatalogue photo vibe")]
for k, (i, lab) in enumerate(EX):
    node(i, lab, 80 + k * 412, 845, 380, 145, stroke="#5E35B1")
node("gate", "8  MoE GATE   context-adaptive weights (cost-sensitive, cold start, photo present)  ->  min-max normalise  ->  weighted fusion  ->  ranked list",
     80, 1030, 2440, 65, "#FFE0B2", "#EF6C00", 13)
node("hard", "9  HARD CONSTRAINTS\nbudget | max flight hours | avoid city / theme\nsafety floor | already visited", 80, 1155, 700, 110, stroke="#E53935")
node("relax", "10  RELAXATION LADDER\nnothing fits? 150% -> 200% -> drop\n(degrade gracefully, tell the user)", 820, 1155, 600, 110, stroke="#E53935")
node("trig", "11  DEBATE ROOM  (config: auto = photos present | always | off)\ntop-6 finalists enter; the winner is decided by argument", 1460, 1155, 1060, 110, "#FFF3E0", "#EF6C00", 11)
AG = [("a_per", "PERCEPTION\nwhat the photos show,\nplace guess + confidence"), ("a_int", "INTEREST\nfit with stated and\nlong-term interests"),
      ("a_col", "COLLAB\nwhat similar travellers\nchoose"), ("a_cos", "COST\nbudget use, value,\ncheaper-month mitigation"),
      ("a_ctx", "CONTEXT\nseason, safety,\nflight burden"), ("a_pla", "PLANNER\ncan the days be filled\nwithin spare budget?"),
      ("a_ske", "SKEPTIC\ndevil's advocate: fragile\nconsensus, too close to call")]
for k, (i, lab) in enumerate(AG):
    node(i, lab, 80 + k * 351, 1335, 330, 100, "#FFFFFF", "#EF6C00", 10)
RD = [("r0", "R0  BRIEFING\nperception reports the photo\nevidence and its confidence"),
      ("r1", "R1  PROPOSALS\neach expert champions\nits top-3 destinations"),
      ("r2", "R2  OBJECTIONS\nbudget, season, flight, fit,\nfeasibility, fragile consensus"),
      ("r3", "R3  REBUTTALS\nother experts corroborate;\ncheaper-month mitigation"),
      ("r4", "R4  REVISED VOTE\nfused + b*champions\n- l*objection*(1-mitigation)"),
      ("verdict", "MODERATOR VERDICT + country cap\nwinner, confidence, dissent,\nchanged vs pre-debate?")]
for k, (i, lab) in enumerate(RD):
    node(i, lab, 2130 - k * 410, 1450, 390, 85, "#FFFFFF", "#EF6C00", 10)
node("plan", "12  PLANNER AGENT\ngreedy knapsack: activities per day within\nspare budget and 8 h/day", 80, 1600, 720, 95, stroke="#00ACC1")
node("notes", "13  EXPERT NOTES (LLM, per-expert model)\none grounded sentence per top expert", 840, 1600, 720, 95, stroke="#00ACC1")
node("comp", "14  COMPOSER (LLM) + GROUNDING CHECK\nevery EUR amount must exist in the facts,\nelse template fallback", 1600, 1600, 920, 95, stroke="#00ACC1")
node("out", "15  OUTPUT   ranked trips | cost breakdown | cheaper-month tip | itinerary | EUR cheaper/dearer than the photo city | debate transcript | warnings | trace id",
     80, 1755, 2440, 45, "#FFFFFF", "#3949AB", 12)
for k, (i, lab) in enumerate([
        ("s_data", "DATA LAYER\nREAL: Places365 photo sample, your reference photos\nSYNTHETIC: destinations, flights, hotels, users, bookings"),
        ("s_eval", "EVALUATION\ncold-start (primary) + warm protocols, ablations\nHR, NDCG, MRR, coverage, diversity, novelty,\nbudget violation, intent accuracy, guardrail suite"),
        ("s_obs", "OBSERVABILITY\nlogs/*.log, traces.jsonl (spans, prompts, tokens),\noutputs/metrics.json + charts"),
        ("s_srv", "SERVING\nCLI | FastAPI | MCP server | Dockerfile\nper-agent LLM routing (Ollama)")]):
    node(i, lab, 80 + k * 617, 1870, 590, 125, stroke="#757575")
for k, (i, lab) in enumerate([
        ("d_real", "1  REAL DATA (open, small sample)\nPlaces365 photos, 8 themes, ~55 MB range download\non-device benchmark: 39% theme accuracy vs 12.5% chance"),
        ("d_onnx", "2  ONNX MODELS (local only)\nSmolVLM-256M: vision fp32 + embed int8 + decoder q4\nYOLOX-tiny; no huggingface.co (config switch)"),
        ("d_conv", "3  ONNX -> FLEXIBIN (build PC)\nstatic shapes, quantise, compile, package\nscript written, NOT run here; verify with the SDK"),
        ("d_host", "4  BOARD HOST WRAPPER (Python)\nvlm init once, 1 token per run, fixed KV window\nhost simulator on ONNX Runtime for tests"),
        ("d_route", "5  SEVERITY ROUTER\nCRITICAL: detector only | HIGH: short answer\nMEDIUM: normal | LOW: skip the VLM")]):
    node(i, lab, 80 + k * 494, 2080, 470, 150, "#FFFFFF", "#D84315", 10)

E = [("img", "photo"), ("cfg", "photo"), ("text", "gin"), ("gin", "intent"), ("photo", "intent"), ("intent", "interest"),
     ("user", "interest"), ("photo", "anchor"), ("intent", "quotes"), ("interest", "cands"),
     ("anchor", "e_ref"), ("quotes", "e_cost"), ("quotes", "e_ctx"), ("cands", "e_int"), ("cands", "e_col"), ("cands", "e_vis"),
     ("e_ref", "gate"), ("e_cost", "gate"), ("e_ctx", "gate"), ("e_int", "gate"), ("e_col", "gate"), ("e_vis", "gate"),
     ("gate", "hard"), ("hard", "relax"), ("relax", "trig"), ("trig", "r0"),
     ("r0", "r1"), ("r1", "r2"), ("r2", "r3"), ("r3", "r4"), ("r4", "verdict"), ("verdict", "plan"),
     ("plan", "notes"), ("notes", "comp"), ("comp", "out"),
     ("d_real", "d_onnx"), ("d_onnx", "d_conv"), ("d_conv", "d_host"), ("d_host", "d_route")]

BYID = {n[0]: n for n in N}


def _points(a, b):
    if abs((a[3] + a[5] / 2) - (b[3] + b[5] / 2)) < 30:
        if a[2] < b[2]:
            return (a[2] + a[4], a[3] + a[5] / 2), (b[2], b[3] + b[5] / 2)
        return (a[2], a[3] + a[5] / 2), (b[2] + b[4], b[3] + b[5] / 2)
    ax, ay = a[2] + a[4] / 2, a[3] + a[5]
    bx, by = b[2] + b[4] / 2, b[3]
    lo, hi = max(a[2], b[2]), min(a[2] + a[4], b[2] + b[4])
    if hi - lo > 20:
        ax = bx = (lo + hi) / 2
    return (ax, ay), (bx, by)


def build_png(path: Path) -> None:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for _, title, y, h, fill, stroke in LANES:
        ax.add_patch(FancyBboxPatch((40, y), 2520, h, boxstyle="round,pad=0,rounding_size=14", fc=fill, ec=stroke, lw=1.6, alpha=0.9))
        ax.text(56, y + 16, title, fontsize=11.5, fontweight="bold", color=stroke, va="center", zorder=6,
                bbox=dict(fc=fill, ec="none", pad=1.5))
    for i, label, x, y, w, h, fill, stroke, fs in N:
        dark = fill == "#263238"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10", fc=fill, ec=stroke, lw=2.2, zorder=3))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color="white" if dark else "#1b1b1b",
                zorder=4, fontweight="bold" if dark or i in ("gate", "out", "trig", "verdict") else "normal", linespacing=1.35)
    for s, d in E:
        (x1, y1), (x2, y2) = _points(BYID[s], BYID[d])
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.8, color="#37474F",
                                     zorder=2, shrinkA=0, shrinkB=0))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def build_drawio(path: Path) -> None:
    cells, nid, cid = [], {}, 2
    for lid, title, y, h, fill, stroke in LANES:
        nid[lid] = cid
        cells.append(f'<mxCell id="{cid}" value="{escape(title)}" style="rounded=1;whiteSpace=wrap;html=1;fillColor={fill};'
                     f'strokeColor={stroke};strokeWidth=2;verticalAlign=top;align=left;spacingLeft=14;fontStyle=1;fontSize=14;'
                     f'fontColor={stroke};arcSize=3;opacity=90;" vertex="1" parent="1">'
                     f'<mxGeometry x="40" y="{y}" width="2520" height="{h}" as="geometry"/></mxCell>')
        cid += 1
    for i, label, x, y, w, h, fill, stroke, fs in N:
        nid[i] = cid
        dark = fill == "#263238"
        bold = 1 if dark or i in ("gate", "out", "trig", "verdict") else 0
        cells.append(f'<mxCell id="{cid}" value="{escape(label).replace(chr(10), "<br>")}" style="rounded=1;whiteSpace=wrap;html=1;'
                     f'fillColor={fill};strokeColor={stroke};strokeWidth=3;fontSize={fs + 2};fontStyle={bold};'
                     f'fontColor={"#FFFFFF" if dark else "#1B1B1B"};arcSize=8;" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        cid += 1
    for s, d in E:
        cells.append(f'<mxCell id="{cid}" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;'
                     f'endArrow=block;endFill=1;strokeColor=#37474F;strokeWidth=2;" edge="1" parent="1" source="{nid[s]}" '
                     f'target="{nid[d]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
        cid += 1
    xml = ('<mxfile host="app.diagrams.net"><diagram name="architecture" id="travel-reco"><mxGraphModel dx="1400" dy="900" grid="1" '
           f'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" '
           f'pageHeight="{H}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
           "</root></mxGraphModel></diagram></mxfile>")
    path.write_text(xml, encoding="utf-8")


if __name__ == "__main__":
    build_png(OUT / "architecture.png")
    build_drawio(OUT / "architecture.drawio")
    print("wrote", OUT / "architecture.png", "and", OUT / "architecture.drawio")
