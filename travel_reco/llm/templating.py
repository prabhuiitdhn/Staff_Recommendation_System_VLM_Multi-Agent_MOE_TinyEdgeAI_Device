"""Deterministic text renderers. They back the MockLLM and serve as the safe fallback when a real LLM's
output fails the grounding check."""
from __future__ import annotations

from typing import Any, Dict, List

from ..constants import MONTH_NAMES

_ROLE_LINES = {
    "interest": "matches your interests ({detail})",
    "collab": "travellers with similar taste booked it often ({detail})",
    "cost": "{detail}",
    "context": "{detail}",
    "vision": "its photos look like what you asked for ({detail})",
    "reference": "{detail}",
}


def render_note(facts: Dict[str, Any]) -> str:
    role = facts.get("role", "interest")
    line = _ROLE_LINES.get(role, "{detail}").format(detail=facts.get("detail", ""))
    return f"{facts.get('city', '')}: {line}."


def render_itinerary(facts: Dict[str, Any]) -> str:
    days: List[Dict[str, Any]] = facts.get("itinerary", [])
    if not days:
        return f"Free time to explore {facts.get('city', 'the city')} at your own pace."
    parts = [f"Day {d['day']}: " + ", ".join(a["name"].split(": ", 1)[-1] for a in d["activities"]) for d in days[:4]]
    return " | ".join(parts) + (" ..." if len(days) > 4 else "")


def render_verdict(v: Dict[str, Any]) -> str:
    """Moderator's verdict as plain text (also the offline MockLLM answer and the grounding fallback)."""
    parts = [f"Debate verdict: {v['winner_city']} wins with {v['confidence']} confidence (margin {v['margin']:.2f})."]
    if v.get("support"):
        parts.append("Strongest arguments: " + " | ".join(f"{s['agent']}: {s['claim']}" for s in v["support"]) + ".")
    if v.get("concern"):
        parts.append(f"Main unresolved concern ({v['concern']['agent']}): {v['concern']['claim']}.")
    if v.get("dissent"):
        parts.append("Dissent: " + "; ".join(f"{d['agent']} preferred {d['pick']}" for d in v["dissent"]) + ".")
    parts.append(f"The debate changed the pre-debate pick from {v['pre_debate_winner_city']} to {v['winner_city']}."
                 if v.get("changed_by_debate") else f"The debate confirmed the pre-debate pick, {v['pre_debate_winner_city']}.")
    return " ".join(parts)


def render_answer(facts: Dict[str, Any]) -> str:
    recs = facts.get("recommendations", [])
    if not recs:
        return "I could not find a trip that satisfies all of your constraints. Try raising the budget or relaxing a filter."
    month = MONTH_NAMES[facts["month"] - 1] if facts.get("month") else "your dates"
    lines = [f"Top picks for {facts.get('days')} days in {month} from {facts.get('origin_city')}:"]
    if facts.get("debate_text"):
        lines.insert(0, facts["debate_text"])
    a = facts.get("anchor")
    if a:
        lines.insert(0, f"Your photo looks like {a['city']}. A {facts.get('days')}-day trip there costs about "
                        f"EUR {a['total_eur']:.0f} ({a['hotel_tier']} hotel, flight EUR {a['flight_eur']:.0f} pp)"
                        + (f"; going in {MONTH_NAMES[a['cheapest_month'] - 1]} saves about EUR {a['saving_eur']:.0f}."
                           if a.get("saving_eur", 0) >= 20 else "."))
    for r in recs:
        c = r["cost"]
        line = (f"{r['rank']}. {r['city']}, {r['country']} - total about EUR {c['total_eur']:.0f} "
                f"(flight EUR {c['flight_eur']:.0f} pp, {c['hotel_tier']} hotel). Why: {r['why']}")
        if r.get("vs_anchor_eur") is not None:
            d = r["vs_anchor_eur"]
            line += (f" EUR {abs(d):.0f} cheaper than {a['city']}." if d >= 1 else
                     f" EUR {abs(d):.0f} more than {a['city']}." if d <= -1 else f" Same price as {a['city']}.")
        if c.get("saving_eur", 0) >= 20:
            line += f" Tip: going in {MONTH_NAMES[c['cheapest_month'] - 1]} saves about EUR {c['saving_eur']:.0f}."
        lines.append(line)
    if facts.get("notes"):
        lines.append("Notes: " + "; ".join(facts["notes"]))
    return "\n".join(lines)
