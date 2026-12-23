"""Offline checks for the real-photo path (no network, no model files needed)."""
from pathlib import Path

from travel_reco.constants import THEMES
from travel_reco.data.real_places import THEME_CATEGORIES, build_real_catalogue
from travel_reco.vlm.smolvlm_onnx import VISUAL_LEX


def test_every_theme_has_categories_and_visual_words():
    assert set(THEME_CATEGORIES) == set(THEMES) == set(VISUAL_LEX)


def test_visual_lexicon_reads_captions():
    assert VISUAL_LEX["nature"].search("a waterfall in the forest")
    assert VISUAL_LEX["family"].search("a blue tent is pitched")
    assert not VISUAL_LEX["beach"].search("people eating in a kitchen")


def test_real_catalogue_gives_each_destination_a_photo(tmp_path: Path):
    import pandas as pd
    data, sample = tmp_path / "data", tmp_path / "sample"
    (sample / "images").mkdir(parents=True)
    data.mkdir()
    rows = ["file,category,theme"]
    for t in THEMES:
        (sample / "images" / f"{t}.jpg").write_bytes(b"x")
        rows.append(f"{t}.jpg,c,{t}")
    (sample / "labels.csv").write_text("\n".join(rows), encoding="utf-8")
    pd.DataFrame({"id": ["A", "B", "C"], "true_dominant_theme": ["beach", "beach", "food"]}).to_csv(data / "destinations.csv", index=False)
    assert build_real_catalogue(data, sample) == 3
    assert {p.name for p in (data / "images_real").iterdir()} == {"A.jpg", "B.jpg", "C.jpg"}
