"""Evaluation harness: protocols, baselines, ablations, gate tuning, intent-extraction accuracy, latency."""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import GateSettings
from ..constants import CURRENCY_TO_EUR, ORIGINS
from ..orchestrator import PipelineOptions, RecoPipeline
from ..retrieval import CollabModel
from ..schemas import TripRequest
from . import metrics as M

log = logging.getLogger("eval")
EXPERTS = ["interest", "collab", "cost", "context", "vision"]
VIOLATION_PENALTY = 0.5          # tuning objective = NDCG@10 - 0.5 * BudgetViol@5 - 0.3 * CostRatio@5
COST_RATIO_PENALTY = 0.3         # affordability proxy for conversion / margin: cheaper packages are rewarded


@dataclass
class Splits:
    cold_test: pd.DataFrame      # all events of held-out users, evaluated with no history (PRIMARY)
    cold_tune: pd.DataFrame      # separate held-out users, used only for gate tuning
    warm_val: pd.DataFrame
    warm_test: pd.DataFrame
    cold_users: set


def make_splits(store) -> Splits:
    ev = store.interactions
    bucket = ev.user_id % 20
    cold_test_users = set(ev.user_id[bucket < 5])
    cold_tune_users = set(ev.user_id[(bucket >= 5) & (bucket < 8)])
    cold = cold_test_users | cold_tune_users
    warm = ev[~ev.user_id.isin(cold)]
    return Splits(ev[ev.user_id.isin(cold_test_users)], ev[ev.user_id.isin(cold_tune_users)],
                  warm[warm.split == "val"], warm[warm.split == "test"], cold)


def build_eval_pipeline(settings, store, splits: Splits) -> RecoPipeline:
    """Collaborative model trained on warm users' train events only: cold users never leak into it."""
    settings.pipeline.parallel_experts = False            # tiny numpy ops: threads only add overhead
    collab = CollabModel(store, exclude_users=splits.cold_users)
    return RecoPipeline(store, settings, collab=collab)


def _request(row, protocol: str) -> TripRequest:
    # text only: origin, budget, month, days and travellers must be recovered by the Intent agent
    return TripRequest(text=row.query_text, user_id=int(row.user_id) if protocol == "warm" else None)


def run_split(pipe: RecoPipeline, df: pd.DataFrame, protocol: str, options: Optional[PipelineOptions] = None,
              k: int = 10, baseline: Optional[str] = None, seed: int = 0) -> Dict[str, float]:
    store, rng = pipe.store, np.random.default_rng(seed)
    pop = {d: float(p) for d, p in zip(store.dest_ids, pipe.collab.popularity() / max(1e-9, pipe.collab.popularity().sum()))}
    hits5, hits10, ndcg, rr, lists = [], [], [], [], []
    div, nov, viol1, viol5, cost_ratio, cand_hit, lat, feas = [], [], [], [], [], [], [], []
    for row in df.itertuples():
        t0 = time.perf_counter()
        resp = pipe.recommend(_request(row, protocol), top_k=k, explain=False, options=options)
        lat.append((time.perf_counter() - t0) * 1000)
        if baseline:                                       # model-free baselines reuse the eligible candidates
            ranking = _baseline_ranking(pipe, resp, baseline, rng)
        else:
            ranking = resp.ranking
        truth = row.dest_id
        hits5.append(M.hit_at_k(ranking, truth, 5))
        hits10.append(M.hit_at_k(ranking, truth, 10))
        ndcg.append(M.ndcg_at_k(ranking, truth, 10))
        rr.append(M.reciprocal_rank(ranking, truth))
        lists.append(ranking)
        div.append(M.intra_list_diversity(ranking, store.theme_matrix, store.idx, 5))
        nov.append(M.novelty(ranking, pop, 5))
        cand_hit.append(float(truth in resp.candidates))
        budget = resp.intent.budget_eur if resp.intent else None
        feasible = bool(budget) and any(                  # is there ANY package that fits? (method-independent)
            (q := _quote_for(pipe, resp, d)) is not None and q.min_total_eur <= budget for d in store.dest_ids)
        feas.append(float(feasible))
        if feasible:
            totals = [q.total_eur for q in (_quote_for(pipe, resp, d) for d in ranking[:5]) if q]
            if totals:
                viol1.append(float(totals[0] > budget))
                viol5.append(float(np.mean([t > budget for t in totals])))
                cost_ratio.append(float(np.mean(totals)) / budget)
    n = len(df)
    out = {"n": n, "HR@5": np.mean(hits5), "HR@10": np.mean(hits10), "NDCG@10": np.mean(ndcg),
           "NDCG@10_se": float(np.std(ndcg) / math.sqrt(n)), "MRR": np.mean(rr),
           "Coverage@5": M.coverage(lists, len(store.dest_ids), 5), "Diversity@5": np.mean(div),
           "Novelty@5": np.mean(nov), "BudgetViol@1": np.mean(viol1) if viol1 else 0.0,
           "BudgetViol@5": np.mean(viol5) if viol5 else 0.0, "CostRatio@5": np.mean(cost_ratio) if cost_ratio else 0.0,
           "FeasibleRate": np.mean(feas), "CandidateRecall": np.mean(cand_hit),
           "lat_p50_ms": M.percentile(lat, 50), "lat_p95_ms": M.percentile(lat, 95)}
    out["Objective"] = (out["NDCG@10"] - VIOLATION_PENALTY * out["BudgetViol@5"]
                        - COST_RATIO_PENALTY * out["CostRatio@5"])
    return {k_: (float(v) if not isinstance(v, int) else v) for k_, v in out.items()}


def _quote_for(pipe, resp, dest_id):
    q = pipe.store.prices.quote(resp.intent.origin, dest_id, resp.intent.month, resp.intent.days,
                                resp.intent.travelers, resp.intent.budget_eur, resp.intent.hotel_pref, 0)
    return q


def _baseline_ranking(pipe, resp, baseline: str, rng) -> List[str]:
    cands = list(resp.candidates)
    if baseline == "random":
        return list(rng.permutation(cands))
    pop = pipe.collab.popularity() + 0.3 * pipe.store.popularity       # same prior the collab expert uses
    return sorted(cands, key=lambda d: -pop[pipe.store.idx[d]])


def evaluate_methods(pipe: RecoPipeline, df: pd.DataFrame, protocol: str, tuned: Dict[str, float]) -> pd.DataFrame:
    base = dict(GateSettings().base_weights)              # the original hand-set weights, independent of any tuned file
    rows = {}

    def add(name, **kw):
        rows[name] = run_split(pipe, df, protocol, **kw)
        log.info("[%s] %-28s NDCG@10=%.3f HR@5=%.3f viol@5=%.3f", protocol, name, rows[name]["NDCG@10"],
                 rows[name]["HR@5"], rows[name]["BudgetViol@5"])

    raw = dict(guardrails=False, diversity=False, adaptive=False)
    add("random", options=PipelineOptions(**raw), baseline="random")
    add("popularity", options=PipelineOptions(**raw), baseline="popularity")
    for e in EXPERTS:
        add(f"only_{e}", options=PipelineOptions(weights={x: float(x == e) for x in EXPERTS}, **raw))
    add("moe_hand_weights", options=PipelineOptions(weights=base))
    add("moe_tuned", options=PipelineOptions(weights=tuned))
    add("moe_tuned_static_gate", options=PipelineOptions(weights=tuned, adaptive=False))
    add("moe_tuned_no_guardrails", options=PipelineOptions(weights=tuned, guardrails=False))
    add("moe_tuned_no_diversity", options=PipelineOptions(weights=tuned, diversity=False))
    add("moe_tuned_plus_debate", options=PipelineOptions(weights=tuned, debate=True))
    for e in EXPERTS:
        add(f"moe_tuned_minus_{e}", options=PipelineOptions(weights=tuned, disabled_experts={e}))
    return pd.DataFrame(rows).T


def tune_gate(pipe: RecoPipeline, splits: Splits, trials: int = 40, seed: int = 7):
    """Random search over the gate's base weights; objective averaged over ALL cold-tune and warm-val events.
    (An earlier version tuned on 120 events and overfit: tuned < default on held-out users.)"""
    rng = np.random.default_rng(seed)
    cold, warm = splits.cold_tune, splits.warm_val

    def score(w: Dict[str, float]) -> float:
        opt = PipelineOptions(weights=w)
        return 0.5 * run_split(pipe, cold, "cold", opt)["Objective"] + 0.5 * run_split(pipe, warm, "warm", opt)["Objective"]

    best_w = dict(GateSettings().base_weights)
    best = score(best_w)
    history = [("default", best)]
    log.info("tuning gate: start objective %.4f", best)
    for t in range(trials):
        w = dict(zip(EXPERTS, rng.dirichlet(np.ones(len(EXPERTS)))))
        s = score(w)
        history.append((t, s))
        if s > best:
            best, best_w = s, w
            log.info("  trial %2d improved objective -> %.4f weights=%s", t, s, {k: round(v, 2) for k, v in w.items()})
    return best_w, best, history


def intent_accuracy(pipe: RecoPipeline, df: pd.DataFrame, n: int = 300) -> Dict[str, float]:
    """How often does the Intent agent recover the ground-truth trip parameters from text alone (cold requests)?"""
    from ..guardrails import check_input
    from ..logging_utils import Trace
    hits = {"days": [], "month": [], "budget": [], "origin": [], "travelers": []}
    users = pipe.store.users
    for row in df.head(n).itertuples():
        text = check_input(row.query_text, pipe.settings.guardrails).text
        it = pipe.intent_agent.run(text, TripRequest(text=text), pipe.store, Trace())
        hits["days"].append(it.days == row.days)
        hits["month"].append(it.month == row.month)
        hits["budget"].append(bool(it.budget_eur) and abs(it.budget_eur - row.budget_eur) / row.budget_eur < 0.01)
        hits["origin"].append(it.origin == users.loc[row.user_id, "origin"])
        hits["travelers"].append(it.travelers == row.travelers)
    return {k: float(np.mean(v)) for k, v in hits.items()}


def end_to_end_latency(pipe: RecoPipeline, df: pd.DataFrame, n: int = 100) -> Dict[str, float]:
    """Per-stage latency with explanations on (mock LLM), the realistic serving path."""
    stages: Dict[str, List[float]] = {}
    total = []
    for row in df.head(n).itertuples():
        t0 = time.perf_counter()
        r = pipe.recommend(_request(row, "cold"), explain=True)
        total.append((time.perf_counter() - t0) * 1000)
        for s, ms in r.stage_ms.items():
            stages.setdefault(s, []).append(ms)
    out = {f"{s}_p50_ms": M.percentile(v, 50) for s, v in stages.items()}
    out.update({"total_p50_ms": M.percentile(total, 50), "total_p95_ms": M.percentile(total, 95)})
    return out
