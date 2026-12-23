"""Plain dataclasses passed between pipeline stages (the 'contracts' between agents)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Destination:
    id: str
    city: str
    country: str
    region: str
    lat: float
    lon: float
    daily_cost: float          # EUR per person per day (food, local transport, misc)
    safety: float              # 0-1
    popularity: float          # 0-1
    best_months: List[int]
    themes: np.ndarray         # (8,) metadata theme scores in 0-1 (noisy by design)


@dataclass
class TripRequest:
    """What the caller sends. Everything except `text` is optional; text fills the gaps."""
    text: str = ""
    user_id: Optional[int] = None
    origin: Optional[str] = None
    budget_eur: Optional[float] = None
    days: Optional[int] = None
    month: Optional[int] = None
    travelers: Optional[int] = None
    image_path: Optional[str] = None
    image_paths: List[str] = field(default_factory=list)   # reference photos ("places I want to visit")

    def all_images(self) -> List[str]:
        return ([self.image_path] if self.image_path else []) + list(self.image_paths)


@dataclass
class Intent:
    """Structured, validated understanding of the request (output of the Intent agent)."""
    themes: Dict[str, float] = field(default_factory=dict)      # session interest, sums to 1
    avoid_themes: List[str] = field(default_factory=list)
    avoid_dests: List[str] = field(default_factory=list)
    budget_eur: Optional[float] = None
    days: int = 5
    month: Optional[int] = None
    travelers: int = 1
    origin: str = "AMS"
    max_flight_hours: Optional[float] = None
    cost_sensitivity: float = 0.5                               # 0 = price-insensitive, 1 = very
    hotel_pref: Optional[str] = None                            # budget | mid | luxury
    image_vibe: Dict[str, float] = field(default_factory=dict)  # fused VLM + detector theme vibe of the query image
    image_objects: List[str] = field(default_factory=list)      # objects the detector found in the query image(s)
    image_captions: List[str] = field(default_factory=list)     # VLM captions of the query image(s)
    reference_dests: Dict[str, float] = field(default_factory=dict)  # destinations the VLM recognised in the photos
    same_price: bool = False                                    # "same price as that trip"
    warnings: List[str] = field(default_factory=list)
    source: str = "rules"                                       # llm | rules


@dataclass
class CostQuote:
    dest_id: str
    month: int
    flight_eur: float          # per person, return
    flight_hours: float
    stops: int
    hotel_tier: str
    hotel_night_eur: float     # per room
    nights: int
    rooms: int
    daily_eur: float           # per person per day
    total_eur: float
    min_total_eur: float       # cheapest feasible combination (budget tier, requested month)
    cheapest_month: int
    cheapest_month_total_eur: float

    @property
    def month_saving_eur(self) -> float:
        return max(0.0, self.total_eur - self.cheapest_month_total_eur)


@dataclass
class ExpertOutput:
    name: str
    scores: Dict[str, float]                       # dest_id -> score in [0, 1]
    reasons: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Recommendation:
    rank: int
    dest_id: str
    city: str
    country: str
    score: float
    expert_scores: Dict[str, float]
    cost: CostQuote
    reasons: List[str] = field(default_factory=list)
    itinerary: List[Dict[str, Any]] = field(default_factory=list)
    explanation: str = ""
    cheaper_than_anchor_eur: Optional[float] = None   # positive = this option costs less than the photo's city


@dataclass
class RecoResponse:
    request_id: str
    intent: Optional[Intent]
    recommendations: List[Recommendation]
    answer_text: str = ""
    warnings: List[str] = field(default_factory=list)
    blocked: bool = False
    relaxed: Optional[str] = None                  # set when constraints were relaxed to return something
    gate_weights: Dict[str, float] = field(default_factory=dict)
    anchor: Optional[Dict[str, Any]] = None        # the city recognised in the reference photo(s) + its own quote
    debate: Optional[Dict[str, Any]] = None        # transcript + verdict when the expert debate ran
    ranking: List[str] = field(default_factory=list)   # full ordered dest ids (used by evaluation)
    candidates: List[str] = field(default_factory=list)
    stage_ms: Dict[str, float] = field(default_factory=dict)
