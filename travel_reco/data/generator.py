"""Synthetic dataset generator: catalogue tables, prices, images, users and booking histories.

Ground truth: each user has a *latent* taste vector. Bookings are sampled from a utility that mixes taste,
season, popularity, safety and a cost penalty. The system never sees the latent taste (users_latent.csv is
only for debugging), so offline metrics measure how well the pipeline recovers intent from text + history.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..constants import CURRENCY_SYMBOL, CURRENCY_TO_EUR, HOTEL_TIER_FACTOR, MONTH_NAMES, ORIGINS, THEMES
from ..pricing import PriceBook, base_flight_price, flight_profile, season_fit
from ..schemas import Destination
from .catalog import ACTIVITY_TEMPLATES, DESTINATIONS
from .images import render_scene

log = logging.getLogger("data.generator")

ORIGIN_WEIGHTS = {"AMS": .20, "LHR": .15, "FRA": .10, "DEL": .15, "BLR": .15, "BOM": .08, "JFK": .10, "SFO": .07}
THEME_WORDS = {
    "beach": ["beaches and sun", "a relaxing beach getaway", "sea and sand"],
    "culture": ["history and museums", "culture and architecture", "old towns and heritage"],
    "nightlife": ["great nightlife", "bars and clubs", "lively evenings"],
    "nature": ["mountains and nature", "hiking and scenery", "wild landscapes"],
    "food": ["amazing food", "street food and local cuisine", "food experiences"],
    "adventure": ["adventure activities", "adrenaline and outdoor sports", "adventure and trekking"],
    "shopping": ["shopping", "markets and fashion", "shopping and city life"],
    "family": ["kid-friendly activities", "a family-friendly trip", "things to do with children"],
}
PARTY_WORDS = {1: ["a solo trip", "just me"], 2: ["the two of us", "me and my partner", "a couple"],
               3: ["3 of us"], 4: ["family with kids", "4 friends"]}


def _make_destinations(rng: np.random.Generator) -> Tuple[List[Destination], np.ndarray]:
    dests, true_themes = [], []
    for (i, city, country, region, lat, lon, daily, safety, pop, months, th) in DESTINATIONS:
        true = np.array(th, dtype=float) / 10.0
        meta = np.clip(true + rng.normal(0, 0.12, size=true.shape), 0, 1).round(2)  # noisy catalogue metadata
        dests.append(Destination(i, city, country, region, lat, lon, float(daily), safety, pop, list(months), meta))
        true_themes.append(true)
    return dests, np.stack(true_themes)


def _flights(dests: List[Destination], rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for o in ORIGINS:
        for d in dests:
            km, stops, hours = flight_profile(o, d)
            if km < 150:
                continue
            for m in range(1, 13):
                price = base_flight_price(o, d, m) * float(np.clip(1 + rng.normal(0, 0.08), 0.8, 1.25))
                rows.append((o, d.id, m, round(price, 2), stops, round(hours, 1), round(km)))
    return pd.DataFrame(rows, columns=["origin", "dest_id", "month", "price_eur", "stops", "duration_h", "km"])


def _activities(dests: List[Destination]) -> pd.DataFrame:
    rows = []
    for d in dests:
        for ti, theme in enumerate(THEMES):
            if d.themes[ti] < 0.5:
                continue
            for name, cf, hours in ACTIVITY_TEMPLATES[theme]:
                rows.append((d.id, f"{d.city}: {name}", theme, round(cf * d.daily_cost, 1), hours))
    return pd.DataFrame(rows, columns=["dest_id", "name", "theme", "cost_eur", "hours"])


def _render_images(dests: List[Destination], true_themes: np.ndarray, out: Path, rng: np.random.Generator) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for d, t in zip(dests, true_themes):
        render_scene(THEMES[int(np.argmax(t))], rng).save(out / f"{d.id}.png")


def _query_text(rng, origin: str, month: int, days: int, travelers: int, themes: List[str],
                amount_local: int, cur: str, cost_sens: float) -> str:
    sym, code = CURRENCY_SYMBOL[cur], cur.upper()
    amt = f"{amount_local:,}"
    money = [f"{sym}{amt}", f"{amt} {code}", f"{sym}{amt}"][int(rng.integers(0, 3))]
    if cur == "inr" and rng.random() < 0.4:
        money = f"{amount_local // 1000}k INR"
    city, mname = ORIGINS[origin][0], MONTH_NAMES[month - 1]
    dur = "a long weekend" if days == 3 and rng.random() < .5 else "one week" if days == 7 and rng.random() < .5 \
        else f"{days} days"
    tw = " and ".join(THEME_WORDS[t][int(rng.integers(0, 3))] for t in themes)
    party = PARTY_WORDS[travelers][int(rng.integers(0, len(PARTY_WORDS[travelers])))]
    no_theme = rng.random() < 0.2
    templates = [
        f"{dur.capitalize()} in {mname} from {city}, {party}. I want {tw}. Budget about {money}.",
        f"Planning {dur} around {mname}, flying out of {city}; into {tw}. Max spend {money} for {party}.",
        f"Need a holiday for {party}, {dur}, {mname}, from {city} under {money}. Interested in {tw}.",
    ]
    if no_theme:
        templates = [f"Surprise me! {dur.capitalize()} in {mname} from {city}, {party}. Budget {money}."]
    text = templates[int(rng.integers(0, len(templates)))]
    if cost_sens > 1.1 and rng.random() < 0.7:
        text += " Prefer cheap options."
    return text


def generate_dataset(out_dir: str | Path, n_users: int = 400, seed: int = 42, held_out: int = 2) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("vision_*.json"):          # cached image analyses belong to the old catalogue
        stale.unlink()
    rng = np.random.default_rng(seed)
    dests, true_themes = _make_destinations(rng)
    dmap: Dict[str, Destination] = {d.id: d for d in dests}

    dest_df = pd.DataFrame([{
        "id": d.id, "city": d.city, "country": d.country, "region": d.region, "lat": d.lat, "lon": d.lon,
        "daily_cost": d.daily_cost, "safety": d.safety, "popularity": d.popularity,
        "best_months": "|".join(map(str, d.best_months)),
        **{f"theme_{t}": float(d.themes[i]) for i, t in enumerate(THEMES)},
        "true_dominant_theme": THEMES[int(np.argmax(true_themes[k]))]} for k, d in enumerate(dests)])
    dest_df.to_csv(out / "destinations.csv", index=False)

    flights = _flights(dests, rng)
    flights.to_csv(out / "flights.csv", index=False)
    hotels = pd.DataFrame([(d.id, t, round(d.daily_cost * f + 15, 2)) for d in dests for t, f in HOTEL_TIER_FACTOR.items()],
                          columns=["dest_id", "tier", "base_night_eur"])
    hotels.to_csv(out / "hotels.csv", index=False)
    _activities(dests).to_csv(out / "activities.csv", index=False)
    _render_images(dests, true_themes, out / "images", rng)

    fl = {(r.origin, r.dest_id, int(r.month)): (r.price_eur, int(r.stops), r.duration_h) for r in flights.itertuples()}
    hl = {(r.dest_id, r.tier): r.base_night_eur for r in hotels.itertuples()}
    pb = PriceBook(fl, hl, dmap)

    users, latent, events = [], [], []
    origins, w = list(ORIGIN_WEIGHTS), np.array(list(ORIGIN_WEIGHTS.values()))
    for uid in range(n_users):
        origin = str(rng.choice(origins, p=w / w.sum()))
        cur = ORIGINS[origin][4]
        favs = rng.choice(len(THEMES), size=int(rng.integers(1, 3)), replace=False)
        alpha = np.full(len(THEMES), 0.25)
        alpha[favs] = 3.0
        pref = rng.dirichlet(alpha)
        cost_sens = float(rng.uniform(0.3, 1.5))
        budget_pp = float(np.exp(rng.normal(np.log(1100), 0.45)))
        typical_trav = int(rng.choice([1, 2, 3, 4], p=[.3, .4, .1, .2]))
        users.append((uid, origin, typical_trav))
        latent.append((uid, cost_sens, round(budget_pp, 1), *np.round(pref, 3)))
        booked: set = set()
        n_ev = held_out + int(rng.integers(6, 11))
        order = np.argsort(-pref)
        for t in range(n_ev):
            month, days = int(rng.integers(1, 13)), int(rng.choice([3, 4, 5, 6, 7, 8, 10, 12]))
            trav = typical_trav if rng.random() < 0.8 else int(rng.integers(1, 5))
            step = 5000 if cur == "inr" else 50
            amount_local = max(step, int(round(budget_pp * trav * float(np.exp(rng.normal(0, .25)))
                                               / CURRENCY_TO_EUR[cur] / step)) * step)
            budget = amount_local * CURRENCY_TO_EUR[cur]
            util = np.full(len(dests), -1e9)
            for k, d in enumerate(dests):
                if d.id in booked:
                    continue
                q = pb.quote(origin, d.id, month, days, trav, budget, None, 0)
                if q is None:
                    continue
                r = q.total_eur / budget
                pen = cost_sens * (2.2 * max(0, r - 0.5) + 6.0 * max(0, r - 1.0))
                util[k] = (5.0 * float(pref @ true_themes[k]) + 0.9 * season_fit(d.best_months, month)
                           + 0.5 * d.popularity + 0.5 * d.safety - pen + rng.gumbel(0, 0.5))
            k = int(np.argmax(util))
            booked.add(dests[k].id)
            n_theme = 2 if (len(favs) > 1 and rng.random() < 0.6) else 1
            text = _query_text(rng, origin, month, days, trav, [THEMES[i] for i in order[:n_theme]],
                               amount_local, cur, cost_sens)
            split = "test" if t == n_ev - 1 else "val" if t == n_ev - 2 else "train"
            events.append((uid, t, dests[k].id, month, days, trav, round(budget, 2), split, text))

    pd.DataFrame(users, columns=["user_id", "origin", "travelers"]).to_csv(out / "users.csv", index=False)
    pd.DataFrame(latent, columns=["user_id", "cost_sensitivity", "budget_pp_eur", *[f"pref_{t}" for t in THEMES]]
                 ).to_csv(out / "users_latent.csv", index=False)
    pd.DataFrame(events, columns=["user_id", "t", "dest_id", "month", "days", "travelers", "budget_eur", "split",
                                  "query_text"]).to_csv(out / "interactions.csv", index=False)
    log.info("dataset written to %s: %d dests, %d flights, %d users, %d bookings", out, len(dests), len(flights),
             n_users, len(events))
    return out
