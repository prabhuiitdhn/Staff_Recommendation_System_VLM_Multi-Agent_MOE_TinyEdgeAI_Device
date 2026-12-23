"""Expert interface + the shared request context every expert reads."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..config import Settings
from ..schemas import CostQuote, ExpertOutput, Intent


@dataclass
class Context:
    store: object
    settings: Settings
    intent: Intent
    candidates: List[str]
    quotes: Dict[str, CostQuote]
    interest_vec: np.ndarray                 # blended long-term + session interest (8,)
    user_id: Optional[int]
    history: List[str]
    collab: object
    vision: object
    extra: Dict[str, object] = field(default_factory=dict)


class Expert(ABC):
    """One expert = one independent viewpoint. Returns a score in [0,1] per candidate + a short factual reason."""
    name = "expert"
    normalize = True        # True: gate min-max normalises scores over candidates; False: score is already absolute

    @abstractmethod
    def run(self, ctx: Context) -> ExpertOutput: ...
