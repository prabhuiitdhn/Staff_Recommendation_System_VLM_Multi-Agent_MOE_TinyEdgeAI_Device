"""Image-query benchmark: does a reference photo (VLM, VLM + detector) help when the text names no theme?

Protocol (cold users, no history): take requests whose text says 'Surprise me' (no theme words). The reference image is
the catalogue photo of a *different* destination the same user booked earlier ('a place I loved'); it never shows the
held-out answer. Variants: text only / text + VLM image / text + VLM + detector image.
"""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import pandas as pd

from ..agents.intent_rules import extract_intent_rules
from ..orchestrator import PipelineOptions, RecoPipeline
from ..schemas import TripRequest
from . import metrics as M


def _reference_image(store, row, rng) -> str | None:
    others = store.interactions[(store.interactions.user_id == row.user_id) & (store.interactions.dest_id != row.dest_id)]
    return None if others.empty else str(rng.choice(others.dest_id.values))


def evaluate_image_queries(pipe: RecoPipeline, df: pd.DataFrame, tuned: Dict[str, float], seed: int = 3,
                           max_events: int = 400) -> pd.DataFrame:
    store, rng = pipe.store, np.random.default_rng(seed)
    no_theme = df[[not extract_intent_rules(t)["themes"] for t in df.query_text]].head(max_events)

    s_vlm = copy.deepcopy(pipe.settings)
    s_vlm.vlm.detector_backend = "none"
    pipe_vlm = RecoPipeline(store, s_vlm, collab=pipe.collab)

    variants = {"text_only": (pipe, False), "text+vlm_image": (pipe_vlm, True), "text+vlm+detector_image": (pipe, True)}
    rows = {}
    for name, (p, use_img) in variants.items():
        hit5, ndcg, theme_match, viol, n = [], [], [], [], 0
        rng_v = np.random.default_rng(seed)
        for row in no_theme.itertuples():
            ref = _reference_image(store, row, rng_v)
            if ref is None:
                continue
            req = TripRequest(text=row.query_text, image_path=str(store.image_path(ref)) if use_img else None)
            resp = p.recommend(req, top_k=10, explain=False, options=PipelineOptions(weights=tuned))
            ranking = resp.ranking
            hit5.append(M.hit_at_k(ranking, row.dest_id, 5))
            ndcg.append(M.ndcg_at_k(ranking, row.dest_id, 10))
            theme_match.append(np.mean([store.true_dominant[d] == store.true_dominant[ref] for d in ranking[:5]])
                               if ranking else 0.0)
            budget = resp.intent.budget_eur
            qs = [store.prices.quote(resp.intent.origin, d, resp.intent.month, resp.intent.days, resp.intent.travelers,
                                     budget, resp.intent.hotel_pref, 0) for d in ranking[:5]]
            viol.append(np.mean([q.total_eur > budget for q in qs if q]) if budget and qs else 0.0)
            n += 1
        rows[name] = {"n": n, "HR@5": np.mean(hit5), "NDCG@10": np.mean(ndcg),
                      "SameThemeAsPhoto@5": np.mean(theme_match), "BudgetViol@5": np.mean(viol)}
    return pd.DataFrame(rows).T
