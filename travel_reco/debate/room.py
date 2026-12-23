"""Expert debate room.

Seven agents argue about the top candidates and the trip is the outcome of that argument:
  R0 briefing     Perception reports what the photos show (and how sure it is).
  R1 proposals    each agent champions its top-3 candidates.
  R2 objections   each agent attacks candidates from its own viewpoint (budget, season, flight, fit, feasibility...).
  R3 rebuttals    supporters answer objections: corroboration by other experts + concrete mitigations (cheaper month ...).
  R4 vote         candidate score = fused score + beta * champions - lambda * (objection strength x (1 - mitigation)).
  verdict         the moderator names the winner, strongest arguments, main unresolved concern, dissent, and whether
                  the debate changed the pre-debate winner.
Every claim is generated from tool facts (numbers never come from an LLM); an LLM may only re-voice a claim.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import DebateSettings
from ..constants import MONTH_NAMES
from ..guardrails import check_grounding
from ..pricing import season_fit

log = logging.getLogger("debate")
AGENTS = ["perception", "interest", "collab", "cost", "context", "planner", "skeptic"]
RANK_WEIGHT = [1.0, 0.6, 0.4]


@dataclass
class Argument:
    round: int
    agent: str
    kind: str                       # brief | propose | object | rebut
    target: Optional[str]           # destination id
    claim: str
    strength: float                 # propose: view score; object: severity; rebut: mitigation 0..1
    evidence: Dict[str, Any] = field(default_factory=dict)
    voice: str = ""                 # optional LLM phrasing of the claim
    ref: Optional[int] = None       # for rebuttals: index (among objections) of the objection answered
    obj_type: str = ""


@dataclass
class DebateInputs:
    store: Any
    intent: Any
    candidates: List[str]
    normed: Dict[str, Dict[str, float]]      # expert -> dest -> score in [0,1] (the gate's normalisation)
    outputs: Dict[str, Any]
    fused: Dict[str, float]
    gate_weights: Dict[str, float]
    quotes: Dict[str, Any]
    interest_vec: np.ndarray
    planner: Any


@dataclass
class DebateResult:
    arguments: List[Argument]
    final_scores: Dict[str, float]
    deltas: Dict[str, float]
    agent_weights: Dict[str, float]
    verdict: Dict[str, Any]
    views: Dict[str, Dict[str, float]] = field(default_factory=dict)       # agent -> finalist -> how much it likes it
    fused_scores: Dict[str, float] = field(default_factory=dict)           # finalist -> score before the debate

    def to_dict(self) -> Dict[str, Any]:
        return {"arguments": [asdict(a) for a in self.arguments], "final_scores": self.final_scores,
                "deltas": self.deltas, "agent_weights": self.agent_weights, "verdict": self.verdict,
                "views": self.views, "fused_scores": self.fused_scores}


class DebateRoom:
    def __init__(self, cfg: DebateSettings, router=None):
        self.cfg, self.router = cfg, router

    # ------------------------------------------------------------------ public
    def run(self, inp: DebateInputs) -> DebateResult:
        s, it = inp.store, inp.intent
        city = lambda d: s.dests[d].city  # noqa: E731
        plans = {d: inp.planner.plan(d, it, inp.quotes[d], inp.interest_vec, s) for d in inp.candidates}
        views = self._views(inp, plans)
        weights = self._agent_weights(inp)
        has_photo = bool(it.image_vibe or it.reference_dests)
        args: List[Argument] = []

        # R0: perception briefing
        if it.image_captions or it.reference_dests:
            ref = ", ".join(f"{city(d)} ({c:.0%})" for d, c in sorted(it.reference_dests.items(), key=lambda kv: -kv[1])) or "no known city"
            top = sorted(it.image_vibe, key=it.image_vibe.get, reverse=True)[:2]
            args.append(Argument(0, "perception", "brief", None,
                                 f"The photos show: {', '.join(it.image_objects) or 'no clear objects'}; scene themes "
                                 f"{top[0]} {it.image_vibe[top[0]]:.2f} and {top[1]} {it.image_vibe[top[1]]:.2f}; recognised place: {ref}.",
                                 max(it.reference_dests.values(), default=0.0),
                                 {"captions": it.image_captions, "objects": it.image_objects, "reference": it.reference_dests}))

        # R1: proposals
        proposals: Dict[str, List[str]] = {}
        for a in AGENTS:
            if a == "skeptic" or (a == "perception" and not has_photo):
                continue
            top3 = sorted(inp.candidates, key=lambda d: -views[a][d])[:3]
            proposals[a] = top3
            for rank, d in enumerate(top3):
                args.append(Argument(1, a, "propose", d, self._support_claim(a, d, inp, plans), views[a][d],
                                     {"rank": rank + 1, "view": round(views[a][d], 3)}))

        # R2: objections
        objections: List[Argument] = []
        for d in inp.candidates:
            for a in AGENTS:
                objections += self._objections(a, d, inp, views, plans, proposals, has_photo)
        args += objections

        # R3: rebuttals (corroboration by other experts + concrete mitigations)
        mitig: Dict[int, float] = {}
        for k, ob in enumerate(objections):
            supporters = [a for a, lst in proposals.items() if ob.target in lst and a != ob.agent]
            m_corr = min(0.6, 0.2 * len(supporters))
            m_spec, spec_text = self._specific_mitigation(ob, inp, proposals)
            m = 1 - (1 - m_corr) * (1 - m_spec)
            mitig[k] = m
            defender = max(supporters, key=lambda a: views[a][ob.target]) if supporters else ("cost" if m_spec else "moderator")
            parts = []
            if supporters:
                parts.append(f"{len(supporters)} other expert(s) back {city(ob.target)} ({', '.join(supporters)})")
            if spec_text:
                parts.append(spec_text)
            args.append(Argument(3, defender, "rebut", ob.target,
                                 f"Reply to {ob.agent}'s '{ob.obj_type}' on {city(ob.target)}: " + ("; ".join(parts) or "no counter-argument found"),
                                 m, {"supporters": supporters, "corroboration": round(m_corr, 2), "specific": round(m_spec, 2)},
                                 ref=k, obj_type=ob.obj_type))

        # R4: revised vote
        champion = {d: 0.0 for d in inp.candidates}
        for a, lst in proposals.items():
            for rank, d in enumerate(lst):
                champion[d] += weights[a] * RANK_WEIGHT[rank]
        penalty = {d: 0.0 for d in inp.candidates}
        for k, ob in enumerate(objections):
            penalty[ob.target] += weights[ob.agent] * ob.strength * (1 - mitig[k])
        deltas = {d: self.cfg.champion_bonus * champion[d] - self.cfg.objection_penalty * penalty[d] for d in inp.candidates}
        final = {d: inp.fused[d] + deltas[d] for d in inp.candidates}
        verdict = self._verdict(inp, final, proposals, weights, args, objections, mitig)
        res = DebateResult(args, {d: round(v, 4) for d, v in final.items()}, {d: round(v, 4) for d, v in deltas.items()},
                           {k: round(v, 3) for k, v in weights.items()}, verdict,
                           {a: {d: round(float(x), 3) for d, x in v.items()} for a, v in views.items()},
                           {d: round(float(inp.fused[d]), 4) for d in inp.candidates})
        if self.cfg.llm_voice and self.router is not None:
            self._voice(res)
        log.info("debate: %d arguments, winner=%s (pre-debate %s) confidence=%s", len(args), verdict["winner_city"],
                 verdict["pre_debate_winner_city"], verdict["confidence"])
        return res

    # ------------------------------------------------------------------ pieces
    def _views(self, inp: DebateInputs, plans) -> Dict[str, Dict[str, float]]:
        n, it = inp.normed, inp.intent
        v = {"interest": n["interest"], "collab": n["collab"], "cost": n["cost"], "context": n["context"]}
        v["perception"] = {d: (0.5 * n["vision"][d] + 0.5 * n["reference"][d]) if it.reference_dests else n["vision"][d]
                           for d in inp.candidates}
        v["planner"] = {d: 0.6 * self._coverage(plans[d], it) + 0.4 * self._spare(plans[d], inp.quotes[d], it) for d in inp.candidates}
        v["skeptic"] = {d: 0.0 for d in inp.candidates}
        return v

    @staticmethod
    def _coverage(plan, it) -> float:
        return len(plan["days"]) / max(1, it.days)

    @staticmethod
    def _spare(plan, quote, it) -> float:
        """Share of the budget left for activities after flights, hotel and daily costs (before any activity is bought)."""
        if not it.budget_eur:
            return 1.0
        return float(np.clip((it.budget_eur - quote.total_eur) / (0.25 * it.budget_eur), 0, 1))

    @staticmethod
    def _agent_weights(inp: DebateInputs) -> Dict[str, float]:
        g = inp.gate_weights
        w = {"interest": g.get("interest", 0.0), "collab": g.get("collab", 0.0), "cost": g.get("cost", 0.0),
             "context": g.get("context", 0.0), "perception": g.get("vision", 0.0) + g.get("reference", 0.0),
             "planner": 0.10, "skeptic": 0.10}
        t = sum(w.values())
        return {k: v / t for k, v in w.items()}

    def _support_claim(self, agent: str, d: str, inp: DebateInputs, plans) -> str:
        c, o, q = inp.store.dests[d].city, inp.outputs, inp.quotes[d]
        if agent == "perception":
            ref = o["reference"].reasons.get(d, "") if inp.intent.reference_dests else ""
            return f"{c}: {ref + '; ' if ref else ''}scene match {o['vision'].reasons[d].split(';')[0]}"
        if agent == "planner":
            p = plans[d]
            return f"{c}: a day-by-day plan fills {len(p['days'])} of {inp.intent.days} days with EUR {p['extra_cost_eur']:.0f} of activities"
        if agent == "cost":
            return f"{c}: {o['cost'].reasons[d]} (flight EUR {q.flight_eur:.0f} pp, {q.hotel_tier} hotel)"
        return f"{c}: {o[agent].reasons[d]}"

    def _objections(self, a: str, d: str, inp: DebateInputs, views, plans, proposals, has_photo: bool) -> List[Argument]:
        s, it, q = inp.store, inp.intent, inp.quotes[d]
        dest, c, out = s.dests[d], s.dests[d].city, []

        def add(obj_type, claim, strength, ev=None):
            out.append(Argument(2, a, "object", d, claim, float(np.clip(strength, 0.05, 1.0)), ev or {}, obj_type=obj_type))

        if a == "cost":
            if it.budget_eur:
                r = q.total_eur / it.budget_eur
                if r > 0.85:
                    add("tight_budget", f"{c} uses {r * 100:.0f}% of the EUR {it.budget_eur:.0f} budget, leaving little for activities",
                        (r - 0.85) / 0.3, {"ratio": round(r, 2)})
            else:
                med = float(np.median([inp.quotes[x].total_eur for x in inp.candidates]))
                if q.total_eur > 1.3 * med:
                    add("pricey", f"{c} costs EUR {q.total_eur:.0f}, well above the typical EUR {med:.0f} among the finalists", 0.5)
        elif a == "context":
            fit = season_fit(dest.best_months, q.month)
            if fit < 1.0:
                add("off_season", f"{c} is {'shoulder' if fit > 0.5 else 'off'} season in {MONTH_NAMES[q.month - 1]}",
                    0.4 if fit > 0.5 else 0.7, {"season_fit": fit})
            limit = it.max_flight_hours or 10.0
            if q.flight_hours > limit:
                add("long_flight", f"{c} needs a {q.flight_hours:.1f} h flight (limit {limit:.0f} h)", (q.flight_hours - limit) / limit,
                    {"hours": q.flight_hours})
            if dest.safety < 0.75:
                add("safety", f"{c} has a lower safety score ({dest.safety:.2f})", 0.5)
        elif a == "interest" and views["interest"][d] < 0.35:
            add("weak_interest_match", f"{c} matches your stated interests poorly ({views['interest'][d]:.2f})", 1 - views["interest"][d])
        elif a == "perception" and has_photo:
            if views["perception"][d] < 0.35:
                add("weak_visual_match", f"{c} does not look like your photos (match {views['perception'][d]:.2f})", 1 - views["perception"][d])
            if it.reference_dests and d == max(it.reference_dests, key=it.reference_dests.get):
                conf = it.reference_dests[d]
                if conf < 0.7:
                    add("uncertain_identification", f"only {conf:.0%} confident the photos show {c} (the VLM disagreed across photos)",
                        1 - conf, {"confidence": conf})
        elif a == "planner":
            cov = self._coverage(plans[d], it)
            if cov < 0.5:
                add("thin_itinerary", f"only {len(plans[d]['days'])} of {it.days} days can be filled with curated activities in {c}", 0.5 * (1 - cov))
            if it.budget_eur and self._spare(plans[d], q, it) < 0.1:
                add("no_activity_budget", f"after flights and hotel there is almost no budget left for activities in {c}", 0.4)
        elif a == "collab" and views["collab"][d] < 0.25:
            add("few_similar_travellers", f"few travellers with a similar profile choose {c}", 0.4)
        elif a == "skeptic":
            ranked = sorted(inp.candidates, key=lambda x: -inp.fused[x])
            if d == ranked[0]:
                backers = [x for x, lst in proposals.items() if d in lst]
                if len(backers) < 2:
                    add("single_expert_support", f"{c} is championed by only {len(backers)} expert; the consensus is fragile", 0.5)
                if len(ranked) > 1 and inp.fused[ranked[0]] - inp.fused[ranked[1]] < 0.02:
                    add("too_close_to_call", f"{c} leads {s.dests[ranked[1]].city} by under 0.02; the ranking is not robust", 0.3)
        return out

    def _specific_mitigation(self, ob: Argument, inp: DebateInputs, proposals):
        q, d = inp.quotes[ob.target], ob.target
        if ob.obj_type in ("tight_budget", "pricey") and q.month_saving_eur >= 0.05 * q.total_eur:
            m = min(0.8, q.month_saving_eur / q.total_eur * 6)
            return m, f"going in {MONTH_NAMES[q.cheapest_month - 1]} saves EUR {q.month_saving_eur:.0f}"
        if ob.obj_type == "off_season" and q.cheapest_month != q.month and season_fit(inp.store.dests[d].best_months, q.cheapest_month) == 1.0:
            return 0.6, f"{MONTH_NAMES[q.cheapest_month - 1]} is in season and EUR {q.month_saving_eur:.0f} cheaper"
        if ob.obj_type == "uncertain_identification" and d in proposals.get("interest", []):
            return 0.5, "your text interests independently point to the same city"
        return 0.0, ""

    def _verdict(self, inp, final, proposals, weights, args, objections, mitig) -> Dict[str, Any]:
        s = inp.store
        order = sorted(inp.candidates, key=lambda d: -final[d])
        pre = max(inp.candidates, key=lambda d: inp.fused[d])
        win = order[0]
        margin = final[win] - final[order[1]] if len(order) > 1 else 1.0
        conf = "high" if margin >= 0.08 else "medium" if margin >= 0.03 else "low"
        sup = sorted([a for a in args if a.kind == "propose" and a.target == win], key=lambda a: -weights[a.agent] * a.strength)[:2]
        remaining = [(weights[ob.agent] * ob.strength * (1 - mitig[k]), ob) for k, ob in enumerate(objections) if ob.target == win]
        concern = max(remaining, key=lambda x: x[0], default=(0, None))[1]
        dissent = [{"agent": a, "pick": s.dests[lst[0]].city,
                    "claim": next(x.claim for x in args if x.kind == "propose" and x.agent == a and x.target == lst[0])}
                   for a, lst in proposals.items() if lst[0] != win]
        return {"winner": win, "winner_city": s.dests[win].city, "runner_up": order[1] if len(order) > 1 else None,
                "runner_up_city": s.dests[order[1]].city if len(order) > 1 else None, "margin": round(margin, 4),
                "confidence": conf, "order": order, "pre_debate_winner": pre, "pre_debate_winner_city": s.dests[pre].city,
                "changed_by_debate": pre != win,
                "support": [{"agent": a.agent, "claim": a.claim} for a in sup],
                "concern": ({"agent": concern.agent, "claim": concern.claim} if concern else None),
                "dissent": dissent}

    def _voice(self, res: DebateResult) -> None:
        """Optional: each agent's own LLM re-words its turn; kept only if every EUR amount is still grounded."""
        from ..prompts import debate_prompt

        def one(a: Argument):
            facts = {"agent": a.agent, "kind": a.kind, "claim": a.claim, "evidence": a.evidence}
            system, user = debate_prompt(a.agent, facts)
            try:
                out = self.router.for_agent(a.agent).complete(system, user).strip()
                a.voice = out if out and check_grounding(out, facts)[0] else a.claim
            except Exception:
                a.voice = a.claim
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(one, res.arguments))
