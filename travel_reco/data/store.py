"""DataStore: loads the generated tables into fast in-memory structures used by every agent."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..constants import THEMES
from ..pricing import PriceBook
from ..schemas import Destination


class DataStore:
    def __init__(self, data_dir: str | Path, image_subdir: str = "images"):
        self.dir = Path(data_dir)
        if not (self.dir / "destinations.csv").exists():
            raise FileNotFoundError(f"No dataset in {self.dir}. Run: python -m travel_reco.cli generate-data")
        df = pd.read_csv(self.dir / "destinations.csv")
        self.dest_df = df
        self.dests: Dict[str, Destination] = {
            r["id"]: Destination(r["id"], r["city"], r["country"], r["region"], r["lat"], r["lon"], r["daily_cost"],
                                 r["safety"], r["popularity"], [int(x) for x in str(r["best_months"]).split("|")],
                                 np.array([r[f"theme_{t}"] for t in THEMES], dtype=float))
            for _, r in df.iterrows()}
        self.dest_ids: List[str] = list(df["id"])
        self.idx = {d: i for i, d in enumerate(self.dest_ids)}
        self.theme_matrix = np.stack([self.dests[d].themes for d in self.dest_ids])
        self.popularity = np.array([self.dests[d].popularity for d in self.dest_ids])
        self.true_dominant = dict(zip(df["id"], df["true_dominant_theme"]))   # only for VLM accuracy checks

        fl = pd.read_csv(self.dir / "flights.csv")
        flights = {(o, d, int(m)): (p, int(s), h)
                   for o, d, m, p, s, h in zip(fl.origin, fl.dest_id, fl.month, fl.price_eur, fl.stops, fl.duration_h)}
        hl = pd.read_csv(self.dir / "hotels.csv")
        hotels = {(d, t): p for d, t, p in zip(hl.dest_id, hl.tier, hl.base_night_eur)}
        self.prices = PriceBook(flights, hotels, self.dests)
        self.activities = pd.read_csv(self.dir / "activities.csv")
        self.users = pd.read_csv(self.dir / "users.csv").set_index("user_id")
        self.interactions = pd.read_csv(self.dir / "interactions.csv")
        self.image_dir = self.dir / image_subdir          # "images" (synthetic) or "images_real" (Places365 photos)

    def image_path(self, dest_id: str) -> Path:
        png = self.image_dir / f"{dest_id}.png"
        return png if png.exists() or self.image_dir.name == "images" else self.image_dir / f"{dest_id}.jpg"

    def train_history(self, user_id: int, exclude_splits=("val", "test")) -> List[str]:
        df = self.interactions
        return list(df[(df.user_id == user_id) & (~df.split.isin(exclude_splits))].sort_values("t").dest_id)

    def user_origin(self, user_id: int) -> str:
        return str(self.users.loc[user_id, "origin"])

    def user_travelers(self, user_id: int) -> int:
        return int(self.users.loc[user_id, "travelers"])

    def events(self, split: str) -> pd.DataFrame:
        return self.interactions[self.interactions.split == split]
