"""Deterministic text -> structured-intent extractor.

Used three ways: (1) the offline MockLLM answers the intent prompt with it, (2) fallback when a real LLM returns
invalid JSON, (3) a cross-check for numbers (budget, days) that LLMs sometimes get wrong.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from ..constants import MONTHS, MONTH_NAMES, ORIGINS, THEMES
from ..data.catalog import DESTINATIONS

LEXICON = {
    "beach": ["beach", "beaches", "sea", "sand", "sun", "island", "islands", "snorkelling", "snorkeling", "coast",
              "seaside", "tropical", "resort"],
    "culture": ["history", "historic", "museum", "museums", "culture", "cultural", "architecture", "heritage",
                "old town", "old towns", "temples", "art", "castle", "castles"],
    "nightlife": ["nightlife", "club", "clubs", "bars", "party", "parties", "evenings", "music"],
    "nature": ["nature", "hiking", "hike", "mountain", "mountains", "scenery", "landscape", "landscapes",
               "wildlife", "national park", "lakes", "waterfall", "waterfalls", "glacier", "glaciers"],
    "food": ["food", "cuisine", "street food", "restaurants", "culinary", "wine", "foodie", "gastronomy"],
    "adventure": ["adventure", "adrenaline", "trekking", "trek", "diving", "rafting", "climbing", "outdoor sports",
                  "skiing", "extreme"],
    "shopping": ["shopping", "markets", "fashion", "boutiques", "mall", "malls"],
    "family": ["kid-friendly", "family-friendly", "children", "toddlers", "kids activities", "theme park"],
}
_THEME_RE = {t: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(ws, key=len, reverse=True)) + r")\b", re.I)
             for t, ws in LEXICON.items()}

CITY_SYNONYMS = {"bangalore": "BLR", "bombay": "BOM", "new delhi": "DEL", "nyc": "NYC", "new york": "NYC",
                 "mallorca": "PMI", "majorca": "PMI", "sf": "SFO", "bengaluru": "BLR", "delhi": "DEL"}
DEST_NAMES = {d[1].lower(): d[0] for d in DESTINATIONS}
DEST_NAMES.update({"mallorca": "PMI", "majorca": "PMI", "new york": "NYC", "rio": "GIG", "cape town": "CPT"})
ORIGIN_NAMES = {v[0].lower(): k for k, v in ORIGINS.items()}
ORIGIN_NAMES.update({"bangalore": "BLR", "bombay": "BOM", "new delhi": "DEL", "delhi": "DEL", "nyc": "JFK",
                     "new york": "JFK", "san francisco": "SFO", "sf": "SFO"})

CUR_WORDS = {"₹": "inr", "rs": "inr", "inr": "inr", "rupees": "inr", "rupee": "inr", "€": "eur", "eur": "eur",
             "euro": "eur", "euros": "eur", "$": "usd", "usd": "usd", "dollars": "usd", "dollar": "usd",
             "£": "gbp", "gbp": "gbp", "pounds": "gbp", "pound": "gbp"}
_CUR = r"₹|€|\$|£|rs\.?|inr|eur|usd|gbp|euros?|dollars?|pounds?|rupees?"
_NUM = r"\d[\d,]*(?:\.\d+)?"
_MONEY_PRE = re.compile(rf"({_CUR})\s*({_NUM})\s*(k\b)?", re.I)
_MONEY_POST = re.compile(rf"({_NUM})\s*(k\b)?\s*({_CUR})(?![a-z])", re.I)
_AVOID = re.compile(r"\b(avoid|skip|exclude|except|without|not into|no|not)\b([^.;,!?]{0,40})", re.I)
_WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ten": 10}
_PARTY = [
    (re.compile(r"\b(solo|alone|just me|by myself)\b", re.I), 1),
    (re.compile(r"\b(couple|partner|wife|husband|girlfriend|boyfriend|honeymoon|(?:the )?two of us|2 of us)\b", re.I), 2),
    (re.compile(r"\b(?:family with kids|family of \d|my family|with (?:my )?kids)\b", re.I), 4),
]
_COUNT = re.compile(r"\b(\d)\s*(?:of us|people|friends|adults|travell?ers)\b", re.I)


def _money(text: str) -> tuple[float | None, str | None]:
    m = _MONEY_PRE.search(text)
    if m:
        cur, num, k = m.group(1), m.group(2), m.group(3)
    else:
        m = _MONEY_POST.search(text)
        if not m:
            return None, None
        num, k, cur = m.group(1), m.group(2), m.group(3)
    value = float(num.replace(",", "")) * (1000 if k else 1)
    return value, CUR_WORDS.get(cur.lower().rstrip("."), None)


def _days(text: str) -> int | None:
    low = text.lower()
    m = re.search(r"(\d+)\s*-?\s*(day|night)s?", low)
    if m:
        return int(m.group(1)) + (1 if m.group(2) == "night" else 0)
    m = re.search(r"\b(one|two|three|four|five|six|seven|eight|ten)\s*-?\s*(day|week)s?", low)
    if m:
        n = _WORD_NUM[m.group(1)]
        return n * (7 if m.group(2) == "week" else 1)
    if re.search(r"\b(a|one|1)\s+week\b", low):
        return 7
    if "weekend" in low:
        return 3
    return None


def _month(text: str) -> int | None:
    for i, (abbr, full) in enumerate(zip(MONTHS, MONTH_NAMES)):
        hit = re.search(rf"\b(?:{full}|{abbr}(?:\.|\b))", text, re.I)
        if hit and (abbr != "may" or "May" in text):   # lowercase 'may' is usually the verb
            return i + 1
    return None


def _avoid(text: str) -> tuple[List[str], List[str], str]:
    cities, themes, kept, last = [], [], [], 0
    for m in _AVOID.finditer(text):
        seg = m.group(2).lower()
        cities += [DEST_NAMES[n] for n in sorted(DEST_NAMES, key=len, reverse=True) if re.search(rf"\b{n}\b", seg)]
        themes += [t for t, rx in _THEME_RE.items() if rx.search(seg)]
        kept.append((last, m.start()))
        last = m.end()
    kept.append((last, len(text)))
    return list(dict.fromkeys(cities)), list(dict.fromkeys(themes)), " ".join(text[a:b] for a, b in kept)


def extract_intent_rules(text: str) -> Dict[str, Any]:
    """Return the raw intent dict (schema shared with the LLM prompt)."""
    avoid_cities, avoid_themes, pos_text = _avoid(text)
    low = text.lower()
    amount, cur = _money(text)

    counts = {t: len(rx.findall(pos_text)) for t, rx in _THEME_RE.items()}
    themes = [t for t, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c > 0 and t not in avoid_themes]

    origin = None
    m = re.search(r"\b(?:from|out of|leaving|departing|starting in|based in)\s+([A-Za-z ]{2,20})", text)
    if m:
        chunk = m.group(1).lower()
        for name in sorted(ORIGIN_NAMES, key=len, reverse=True):
            if re.search(rf"\b{name}\b", chunk):
                origin = ORIGIN_NAMES[name]
                break
        if origin is None:
            for code in ORIGINS:
                if re.search(rf"\b{code}\b", m.group(1)):
                    origin = code
                    break

    travelers = None
    for rx, n in _PARTY:
        if rx.search(text):
            travelers = n
            break
    c = _COUNT.search(text)
    if c:
        travelers = int(c.group(1))
    elif travelers is None and re.search(r"\bfriends\b", low):
        travelers = 4

    max_h = None
    m = re.search(r"(?:under|max(?:imum)?|less than|no more than|within|up to|at most)\s*(\d{1,2})\s*(?:h|hr|hrs|hours?)\b", low) \
        or re.search(r"(\d{1,2})\s*(?:h|hr|hrs|hours?)\s*(?:max|or less|flights?)\b", low)
    if m:
        max_h = float(m.group(1))
    elif re.search(r"\b(short|nearby|close)\s+flights?\b|\bno long flights?\b|\bavoid long flights?\b", low):
        max_h = 7.0

    cost_sens = 0.5
    if re.search(r"\b(cheap|cheaper|cheapest|affordable|budget-friendly|low[- ]cost|save money|bargain|economical|tight budget|on a budget)\b", low):
        cost_sens = 0.9
    elif re.search(r"\b(luxury|luxurious|5-star|five-star|premium|splurge|money is no object)\b", low):
        cost_sens = 0.2

    hotel = None
    if re.search(r"\b(luxury|5-star|five-star|boutique hotel)\b", low):
        hotel = "luxury"
    elif re.search(r"\b(hostel|budget hotel|cheap hotel|budget stay)\b", low):
        hotel = "budget"
    elif re.search(r"\b(comfortable|mid-range|midrange)\b", low):
        hotel = "mid"

    return {
        "themes": [t for t in themes if t in THEMES],
        "avoid_themes": avoid_themes,
        "avoid_cities": [next(d[1] for d in DESTINATIONS if d[0] == i) for i in avoid_cities],
        "budget_amount": amount, "budget_currency": cur,
        "days": _days(text), "month": _month(text), "travelers": travelers, "origin": origin,
        "max_flight_hours": max_h, "cost_sensitivity": cost_sens, "hotel_pref": hotel,
        "same_price": bool(re.search(r"\b(same|similar|equal)\s+(price|budget|cost)\b|\bsame as (that|this|the) trip\b", low)),
    }
