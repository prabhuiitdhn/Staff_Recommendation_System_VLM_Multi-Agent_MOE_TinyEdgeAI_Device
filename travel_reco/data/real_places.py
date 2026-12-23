"""Small REAL labelled photo sample from Places365 (MIT CSAIL, research/education use).

Streams the label list, then range-downloads only the first N MB of val_256.tar and keeps a few photos per travel theme.
Output: <out>/images/*.jpg, labels.csv (file,category,theme), SOURCE.md.  Set TRAVEL_RECO_REAL_DIR to store it elsewhere.
"""
from __future__ import annotations

import csv
import io
import logging
import os
import tarfile
from pathlib import Path
from typing import Dict, List

import httpx

from ..constants import THEMES

log = logging.getLogger("data.real_places")
BASE = "https://data.csail.mit.edu/places/places365"
CATEGORIES_URL = "https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt"

# Places365 category -> travel theme (hand-made, so labels are noisy by design)
THEME_CATEGORIES: Dict[str, List[str]] = {
    "beach": ["beach", "coast", "beach_house", "lagoon", "harbor", "pier"],
    "culture": ["castle", "palace", "temple/asia", "church/outdoor", "cathedral/outdoor", "mosque/outdoor", "ruin",
                "pagoda", "museum/indoor", "art_gallery", "plaza", "bridge", "canal/urban"],
    "nightlife": ["bar", "discotheque", "pub/indoor", "nightclub", "casino/indoor", "beer_hall"],
    "nature": ["mountain", "mountain_path", "forest_path", "forest/broadleaf", "valley", "lake/natural", "waterfall",
               "field/wild", "rainforest", "river", "cliff", "snowfield", "volcano"],
    "food": ["restaurant", "restaurant_kitchen", "bakery/shop", "food_court", "pizzeria", "sushi_bar", "cafeteria",
             "coffee_shop", "fastfood_restaurant", "delicatessen"],
    "adventure": ["ski_slope", "ski_resort", "badlands", "desert/sand", "desert_road", "raft", "crevasse",
                  "ice_skating_rink/outdoor", "hot_spring", "boat_deck", "rock_arch", "canyon", "glacier", "iceberg"],
    "shopping": ["market/outdoor", "market/indoor", "shopping_mall/indoor", "boutique", "street", "bazaar/outdoor",
                 "clothing_store", "gift_shop", "flea_market/indoor"],
    "family": ["amusement_park", "playground", "zoo", "aquarium", "water_park", "campsite", "farm", "park"],
}


def default_dir(root: Path) -> Path:
    return Path(os.environ.get("TRAVEL_RECO_REAL_DIR", root / "data" / "real")) / "places365_sample"


def _categories() -> Dict[int, str]:
    text = httpx.get(CATEGORIES_URL, timeout=30, follow_redirects=True).text
    out = {}
    for line in text.splitlines():
        name, idx = line.rsplit(" ", 1)
        out[int(idx)] = name[3:]                          # strip "/x/"
    return out


def _val_labels() -> Dict[str, int]:
    """Read places365_val.txt (file -> class id) from the filelist tar, streaming, then stop."""
    labels: Dict[str, int] = {}
    with httpx.stream("GET", f"{BASE}/filelist_places365-standard.tar", timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        with tarfile.open(fileobj=io.BufferedReader(_Iter(r.iter_bytes(1 << 16))), mode="r|") as tf:
            for m in tf:
                if m.name.endswith("places365_val.txt"):
                    for ln in tf.extractfile(m).read().decode().splitlines():
                        f, c = ln.split()
                        labels[f] = int(c)
                    return labels
    raise RuntimeError("places365_val.txt not found in the filelist tar")


class _Iter(io.RawIOBase):
    """File-like wrapper over an HTTP byte iterator, so tarfile can stream it."""

    def __init__(self, it):
        self.it, self.rest = it, b""

    def readable(self):
        return True

    def readinto(self, b):
        while not self.rest:
            try:
                self.rest = next(self.it)
            except StopIteration:
                return 0
        n = min(len(b), len(self.rest))
        b[:n], self.rest = self.rest[:n], self.rest[n:]
        return n


def fetch_sample(out_dir: Path, max_mb: int = 55, per_theme: int = 40) -> Path:
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    cats = _categories()
    by_name = {c: th for th, names in THEME_CATEGORIES.items() for c in names}
    wanted = {i: by_name[n] for i, n in cats.items() if n in by_name}
    labels = _val_labels()
    log.info("val labels: %d, mapped classes: %d", len(labels), len(wanted))
    rows, count = [], {t: 0 for t in THEMES}
    headers = {"Range": f"bytes=0-{max_mb * 1024 * 1024 - 1}"}
    with httpx.stream("GET", f"{BASE}/val_256.tar", headers=headers, timeout=300, follow_redirects=True) as r:
        r.raise_for_status()
        try:
            with tarfile.open(fileobj=io.BufferedReader(_Iter(r.iter_bytes(1 << 16))), mode="r|") as tf:
                for m in tf:
                    fname = Path(m.name).name
                    cid = labels.get(fname)
                    theme = wanted.get(cid) if cid is not None else None
                    if not m.isfile() or theme is None or count[theme] >= per_theme:
                        continue
                    (out_dir / "images" / fname).write_bytes(tf.extractfile(m).read())
                    rows.append({"file": fname, "category": cats[cid], "theme": theme})
                    count[theme] += 1
        except (tarfile.ReadError, EOFError, httpx.HTTPError) as e:   # the range ends mid-file by design
            log.info("range ended (%s)", type(e).__name__)
    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "category", "theme"])
        w.writeheader()
        w.writerows(rows)
    (out_dir / "SOURCE.md").write_text(
        "# Places365 sample\n\nSource: Places365-Standard validation set (256x256), MIT CSAIL, http://places2.csail.mit.edu/ .\n"
        "Research/education use only. Labels = hand-made category->theme mapping (noisy).\n", encoding="utf-8")
    log.info("kept per theme: %s", count)
    return out_dir


def build_real_catalogue(data_dir: Path, sample_dir: Path) -> int:
    """Give each catalogue destination a REAL photo of its dominant theme (taken from the Places365 sample)."""
    import shutil
    import pandas as pd
    dests = pd.read_csv(Path(data_dir) / "destinations.csv")
    pool: Dict[str, List[Dict[str, str]]] = {t: [] for t in THEMES}
    for r in load_sample(sample_dir):
        pool[r["theme"]].append(r)
    out = Path(data_dir) / "images_real"
    out.mkdir(parents=True, exist_ok=True)
    used = {t: 0 for t in THEMES}
    for d in dests.itertuples():
        t = d.true_dominant_theme
        r = pool[t][used[t] % len(pool[t])]                # distinct photos per theme, wraps if the theme has many destinations
        used[t] += 1
        shutil.copyfile(r["path"], out / f"{d.id}.jpg")
    return len(dests)


def load_sample(out_dir: Path) -> List[Dict[str, str]]:
    out_dir = Path(out_dir)
    with open(out_dir / "labels.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["path"] = str(out_dir / "images" / r["file"])
    return rows
