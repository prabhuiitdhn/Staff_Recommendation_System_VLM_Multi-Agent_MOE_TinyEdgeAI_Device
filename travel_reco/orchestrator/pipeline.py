"""Orchestrator: the end-to-end recommendation pipeline (supervisor over the experts)."""
from __future__ import annotations

import logging
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

from ..agents.base import Context
from ..agents.composer import ComposerAgent
from ..agents.experts import build_interest_vector, default_experts
from ..agents.intent import IntentAgent
from ..agents.planner import PlannerAgent
from ..config import Settings
from ..data import DataStore
from ..debate import DebateInputs, DebateRoom
from ..guardrails import check_input, hard_constraints, mmr_rerank, validate_intent
from ..llm import LLMRouter
from ..llm.templating import render_note
from ..logging_utils import Trace
from ..retrieval import CollabModel, candidate_pool, interest_profile_scores
from ..schemas import Intent, Recommendation, RecoResponse, TripRequest
from ..vlm import VisionIndex, build_analyzer, build_catalogue_analyzer
from .gate import Gate

log = logging.getLogger("pipeline")
SAME_PRICE_ALLOWANCE = 1.15      # 'same price' = the photo city's trip cost + 15% to actually do things there
RELAX_LADDER = [(1.5, True, "budget relaxed to 150%"), (2.0, False, "budget relaxed to 200% and flight limit dropped"),
                (0.0, False, "budget and flight limit dropped")]


@dataclass
class PipelineOptions:
    """Switches used by the evaluation harness (ablations / baselines). Defaults = full production behaviour."""
    weights: Optional[Dict[str, float]] = None
    adaptive: Optional[bool] = None
    disabled_experts: Set[str] = field(default_factory=set)
    guardrails: bool = True
    diversity: bool = True
    debate: Optional[bool] = None            # None = follow settings.debate.mode


class RecoPipeline:
    def __init__(self, store: DataStore, settings: Settings, router: Optional[LLMRouter] = None, analyzer=None,
                 collab: Optional[CollabModel] = None):
        self.store, self.settings = store, settings
        self.router = router or LLMRouter(settings.llm)
        self.analyzer = analyzer or build_analyzer(settings.vlm)            # user photos (real ONNX models on device)
        self.vision = VisionIndex(build_catalogue_analyzer(settings.vlm), store, store.dir)   # catalogue photos
        self.collab = collab or CollabModel(store)
        self.experts = default_experts()
        self.intent_agent = IntentAgent(self.router, self.analyzer, settings)
        self.planner = PlannerAgent(self.router)
        self.composer = ComposerAgent(self.router)
        self.debate = DebateRoom(settings.debate, self.router)

    # ------------------------------------------------------------------ main entry
    def recommend(self, req: TripRequest, *, top_k: Optional[int] = None, explain: bool = True,
                  options: Optional[PipelineOptions] = None, trace_path: Optional[str | Path] = None) -> RecoResponse:
        opt, cfg, store = options or PipelineOptions(), self.settings.pipeline, self.store
        top_k = top_k or cfg.top_k
        rid, trace = uuid.uuid4().hex[:8], Trace()

        with trace.span("guard_input") as sp:
            g = check_input(req.text, self.settings.guardrails)
            sp["flags"] = g.flags
        if g.blocked:
            log.warning("[%s] request blocked: %s", rid, g.reason)
            return RecoResponse(rid, None, [], answer_text=g.reason, warnings=g.warnings + g.flags, blocked=True,
                                stage_ms=trace.stage_ms())

        with trace.span("intent") as sp:
            intent = self.intent_agent.run(g.text, req, store, trace)
            validate_intent(intent, self.settings.guardrails)
            sp["source"] = intent.source
        intent.warnings = g.warnings + intent.warnings
        history = store.train_history(req.user_id) if req.user_id is not None and req.user_id in store.users.index else []
        interest = build_interest_vector(intent, history, store)
        log.info("[%s] intent(%s): themes=%s budget=%s days=%s month=%s from=%s | history=%d",
                 rid, intent.source, {k: round(v, 2) for k, v in intent.themes.items()}, intent.budget_eur,
                 intent.days, intent.month, intent.origin, len(history))

        with trace.span("quotes_candidates") as sp:
            quotes = {}
            for d in store.dest_ids:
                q = store.prices.quote(intent.origin, d, intent.month, intent.days, intent.travelers,
                                       intent.budget_eur, intent.hotel_pref, cfg.flex_months)
                if q is not None:
                    quotes[d] = q
            anchor = max(intent.reference_dests, key=intent.reference_dests.get) if intent.reference_dests else None
            if anchor in quotes and intent.same_price and intent.budget_eur is None:
                intent.budget_eur = round(quotes[anchor].total_eur * SAME_PRICE_ALLOWANCE, 2)   # "same price as that trip"
                intent.warnings.append(f"budget set to a {store.dests[anchor].city} trip plus a "
                                       f"{round((SAME_PRICE_ALLOWANCE - 1) * 100)}% activity allowance: EUR {intent.budget_eur:.0f}")
            eligible = [d for d in quotes if d not in history]
            warm = self.collab.has_user(req.user_id)
            cf = (self.collab.scores_for_user(req.user_id) if warm
                  else self.collab.fold_in(interest_profile_scores(store, interest)))
            content = store.theme_matrix @ interest
            cands = candidate_pool(store, [cf, content, store.popularity], eligible, cfg.candidate_pool)
            if anchor in eligible and anchor not in cands:
                cands.append(anchor)                                    # the photo's city is always considered
            sp["n_candidates"] = len(cands)

        ctx = Context(store, self.settings, intent, cands, quotes, interest, req.user_id, history, self.collab, self.vision)
        with trace.span("experts") as sp:
            outputs = self._run_experts(ctx)
            sp["experts"] = list(outputs)

        with trace.span("gate") as sp:
            adaptive = self.settings.gate.adaptive if opt.adaptive is None else opt.adaptive
            gate = Gate(opt.weights or self.settings.gate.base_weights, adaptive)
            weights = gate.weights(intent, bool(history), opt.disabled_experts)
            fused = gate.combine(outputs, {n: e.normalize for n, e in self.experts.items()}, weights, cands)
            sp["weights"] = {k: round(v, 3) for k, v in weights.items()}

        relaxed = None
        with trace.span("guard_output") as sp:
            kept, removed = list(cands), Counter()
            if opt.guardrails:
                kept, removed = hard_constraints(cands, intent, quotes, store, cfg.budget_tolerance)
                for tol, enforce_flight, label in RELAX_LADDER:
                    if kept:
                        break
                    kept, removed = hard_constraints(cands, intent, quotes, store, tol, enforce_flight)
                    relaxed = label
                    intent.warnings.append(f"no destination met all constraints: {label}")
            sp["removed"] = dict(removed)

        debate_res, rank_scores, shown = None, fused, fused
        if len(kept) >= 2 and self._debate_on(opt, intent):
            with trace.span("debate") as sp:
                finalists = sorted(kept, key=lambda d: -fused[d])[:self.settings.debate.top_n]
                normed = Gate.normalized(outputs, {n: e.normalize for n, e in self.experts.items()}, cands)
                debate_res = self.debate.run(DebateInputs(store, intent, finalists, normed, outputs, fused, weights,
                                                          quotes, interest, self.planner))
                rank_scores = {**fused, **{d: 10.0 + v for d, v in debate_res.final_scores.items()}}   # finalists stay on top
                shown = {**fused, **debate_res.final_scores}
                sp["winner"] = debate_res.verdict["winner_city"]
                sp["changed_by_debate"] = debate_res.verdict["changed_by_debate"]

        with trace.span("rank") as sp:
            lam = 1.0 if debate_res is not None else cfg.mmr_lambda      # after a debate keep its order; only the country cap applies
            ranked = (mmr_rerank(kept, rank_scores, store, lam, cfg.max_per_country, top_k)
                      if opt.diversity else sorted(kept, key=lambda d: -rank_scores[d]))
            if (debate_res is None and anchor in ranked and intent.reference_dests[anchor] >= 0.5
                    and ranked[0] != anchor):
                ranked.remove(anchor)                       # no debate: the city the user pictured simply leads
                ranked.insert(0, anchor)

        recs = self._build_recs(ranked[:top_k], shown, outputs, quotes)
        resp = RecoResponse(rid, intent, recs, warnings=intent.warnings, relaxed=relaxed, gate_weights=weights,
                            ranking=ranked, candidates=cands)
        if debate_res is not None:
            resp.debate = {**debate_res.to_dict(), "cities": {d: store.dests[d].city for d in store.dest_ids}}
        if anchor in quotes:
            self._attach_anchor(resp, anchor, quotes, kept, intent)
        if explain and recs:
            self._explain(resp, interest, outputs, weights, trace)
        elif explain:
            resp.answer_text = "I could not find a trip that satisfies your constraints."
        resp.stage_ms = trace.stage_ms()
        if trace_path:
            trace.dump_jsonl(trace_path, rid)
        return resp

    # ------------------------------------------------------------------ helpers
    def _debate_on(self, opt: PipelineOptions, intent: Intent) -> bool:
        if opt.debate is not None:
            return opt.debate
        mode = self.settings.debate.mode
        return mode == "always" or (mode == "auto" and bool(intent.reference_dests or intent.image_vibe))
    def _run_experts(self, ctx: Context) -> Dict[str, object]:
        if self.settings.pipeline.parallel_experts:
            with ThreadPoolExecutor(max_workers=len(self.experts)) as ex:
                futs = {n: ex.submit(e.run, ctx) for n, e in self.experts.items()}
                return {n: f.result() for n, f in futs.items()}
        return {n: e.run(ctx) for n, e in self.experts.items()}

    def _attach_anchor(self, resp: RecoResponse, anchor: str, quotes, kept: List[str], intent: Intent) -> None:
        """Quote the photo's city itself and express every recommendation as cheaper/dearer than it."""
        q, city = quotes[anchor], self.store.dests[anchor].city
        resp.anchor = {"dest_id": anchor, "city": city, "confidence": round(intent.reference_dests[anchor], 2),
                       "total_eur": q.total_eur, "flight_eur": q.flight_eur, "hotel_tier": q.hotel_tier,
                       "cheapest_month": q.cheapest_month, "saving_eur": q.month_saving_eur,
                       "in_results": any(r.dest_id == anchor for r in resp.recommendations)}
        for r in resp.recommendations:
            if r.dest_id != anchor:
                r.cheaper_than_anchor_eur = round(q.total_eur - r.cost.total_eur, 2)
        if anchor not in kept:
            b = intent.budget_eur
            why = (f"it costs at least EUR {q.min_total_eur:.0f} for this trip, above your EUR {b:.0f} budget"
                   if b and q.min_total_eur > b else "it conflicts with one of your constraints")
            resp.warnings.append(f"{city} (your photo) is not in the list because {why}; showing similar places that fit")

    def _build_recs(self, ids: List[str], fused, outputs, quotes) -> List[Recommendation]:
        recs = []
        for rank, d in enumerate(ids, 1):
            dest = self.store.dests[d]
            recs.append(Recommendation(rank, d, dest.city, dest.country, round(float(fused[d]), 4),
                                       {n: round(float(o.scores[d]), 3) for n, o in outputs.items()}, quotes[d]))
        return recs

    def _explain(self, resp: RecoResponse, interest, outputs, weights, trace: Trace) -> None:
        n = self.settings.pipeline.explain_top_n
        intent = resp.intent
        with trace.span("explain") as sp:
            def work(rec: Recommendation):
                contrib = sorted(outputs, key=lambda e: -weights.get(e, 0) * rec.expert_scores[e])[:2]
                rec.reasons = [self.composer.expert_note(e, rec.city, outputs[e].reasons[rec.dest_id], trace)
                               for e in contrib]
                plan = self.planner.plan(rec.dest_id, intent, rec.cost, interest, self.store)
                rec.itinerary = plan["days"]
                rec.explanation = self.planner.narrate(rec.city, plan, trace)
            with ThreadPoolExecutor(max_workers=max(1, n)) as ex:
                list(ex.map(work, resp.recommendations[:n]))
            sp["explained"] = min(n, len(resp.recommendations))
        with trace.span("compose"):
            for rec in resp.recommendations[n:]:
                rec.reasons = [render_note({"role": "interest", "city": rec.city,
                                            "detail": outputs["interest"].reasons[rec.dest_id]})]
            resp.answer_text = self.composer.compose(intent, resp.recommendations, resp.warnings, trace, resp.anchor,
                                                     resp.debate)

    @classmethod
    def from_settings(cls, settings: Settings) -> "RecoPipeline":
        sub = "images_real" if settings.data.image_source == "real" else "images"
        return cls(DataStore(settings.data_path, sub), settings)
