"""Human-readable rendering of responses and metric tables (used by the CLI, logs and docs)."""
from __future__ import annotations

from typing import List

import pandas as pd

from .constants import MONTH_NAMES, ORIGINS
from .schemas import RecoResponse


def format_debate(d: dict) -> str:
    """Markdown transcript of the expert debate (rounds 0-4 + verdict)."""
    c, args = d["cities"], d["arguments"]
    voice = lambda a: a.get("voice") or a["claim"]  # noqa: E731
    L = ["", "**Expert debate** (agent weights: " + ", ".join(f"{k} {v:.2f}" for k, v in d["agent_weights"].items()) + ")", ""]
    for a in (x for x in args if x["round"] == 0):
        L.append(f"- **Round 0 - briefing** - *perception*: {voice(a)} (confidence {a['strength']:.2f})")
    L.append("")
    L.append("**Round 1 - proposals** (each expert champions its top 3)")
    for ag in dict.fromkeys(x["agent"] for x in args if x["round"] == 1):
        picks = [x for x in args if x["round"] == 1 and x["agent"] == ag]
        L.append(f"- *{ag}*: " + " > ".join(f"{c[x['target']]} ({x['strength']:.2f})" for x in picks))
    L.append("")
    L.append("**Round 2 - objections**")
    objs = [x for x in args if x["round"] == 2]
    L += [f"- *{x['agent']}* vs **{c[x['target']]}** [{x['obj_type']}, severity {x['strength']:.2f}]: {voice(x)}" for x in objs] or ["- none raised"]
    L.append("")
    L.append("**Round 3 - rebuttals** (corroboration by other experts + concrete mitigations)")
    L += [f"- *{x['agent']}* -> **{c[x['target']]}** [{x['obj_type']}, mitigation {x['strength']:.2f}]: {voice(x).split(': ', 1)[-1]}"
          for x in args if x["round"] == 3] or ["- none needed"]
    L += ["", "**Round 4 - revised vote**", "", "| Destination | final score | debate delta | |", "|---|---|---|---|"]
    order = d["verdict"]["order"]
    for k, dest in enumerate(order):
        L.append(f"| {c[dest]} | {d['final_scores'][dest]:.3f} | {d['deltas'][dest]:+.3f} | {'WINNER' if k == 0 else ''} |")
    L += ["", "**Moderator**: " + (d.get("verdict_text") or "")]
    return "\n".join(L)


def format_response(resp: RecoResponse, title: str = "") -> str:
    L: List[str] = []
    if title:
        L += [f"### {title}", ""]
    if resp.blocked:
        return "\n".join(L + [f"**BLOCKED**: {resp.answer_text}", f"flags: {resp.warnings}"])
    it = resp.intent
    L.append(f"**Intent** ({it.source}): themes={ {k: round(v, 2) for k, v in it.themes.items()} } "
             f"avoid_themes={it.avoid_themes} avoid={it.avoid_dests} budget=EUR {it.budget_eur and round(it.budget_eur)} "
             f"days={it.days} month={MONTH_NAMES[it.month - 1]} travellers={it.travelers} origin={ORIGINS[it.origin][0]} "
             f"max_flight_h={it.max_flight_hours} cost_sensitivity={it.cost_sensitivity}")
    if it.reference_dests or it.image_captions:
        L.append(f"**Photo understanding**: captions={it.image_captions} objects={it.image_objects} "
                 f"recognised={ {k: round(v, 2) for k, v in it.reference_dests.items()} }")
    L.append(f"**Gate weights**: { {k: round(v, 2) for k, v in resp.gate_weights.items()} }")
    if resp.warnings:
        L.append(f"**Warnings**: {resp.warnings}")
    if resp.relaxed:
        L.append(f"**Relaxed**: {resp.relaxed}")
    L += ["", "| # | Destination | Score | interest | collab | cost | context | vision | reference | Total EUR | vs photo city | Flight h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in resp.recommendations:
        e = r.expert_scores
        vs = "" if r.cheaper_than_anchor_eur is None else f"{-r.cheaper_than_anchor_eur:+.0f}"
        L.append(f"| {r.rank} | {r.city}, {r.country} | {r.score:.3f} | {e['interest']:.2f} | {e['collab']:.2f} | "
                 f"{e['cost']:.2f} | {e['context']:.2f} | {e['vision']:.2f} | {e['reference']:.2f} | "
                 f"{r.cost.total_eur:.0f} | {vs} | {r.cost.flight_hours} |")
    for r in resp.recommendations:
        if r.itinerary:
            L.append(f"\n*{r.city} itinerary:* {r.explanation}")
    if resp.debate:
        L.append(format_debate(resp.debate))
    L += ["", "**Answer**", "```", resp.answer_text, "```", f"stage ms: { {k: round(v, 1) for k, v in resp.stage_ms.items()} }"]
    return "\n".join(L)


def df_markdown(df: pd.DataFrame, cols: List[str], digits: int = 3) -> str:
    d = df[cols].copy()
    head = "| method | " + " | ".join(cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    rows = ["| " + str(i) + " | " + " | ".join(f"{v:.{digits}f}" for v in r) + " |" for i, r in zip(d.index, d.values)]
    return "\n".join([head, sep] + rows)
