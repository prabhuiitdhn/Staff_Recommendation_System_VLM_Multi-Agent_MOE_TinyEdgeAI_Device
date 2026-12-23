"""REST API (FastAPI):  python -m travel_reco.cli serve   ->  POST /recommend, GET /health"""
from __future__ import annotations

import base64
import tempfile
from dataclasses import asdict
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from .config import ROOT, load_settings
from .orchestrator import RecoPipeline
from .schemas import TripRequest

app = FastAPI(title="Travel Reco (multi-agent MoE)", version="0.1.0")
_pipe: Optional[RecoPipeline] = None


def pipeline() -> RecoPipeline:
    global _pipe
    if _pipe is None:
        _pipe = RecoPipeline.from_settings(load_settings())
    return _pipe


class RecommendBody(BaseModel):
    text: str
    user_id: Optional[int] = None
    top_k: int = 5
    image_b64: Optional[str] = None       # optional reference photo (base64 PNG/JPEG)


@app.get("/health")
def health() -> dict:
    p = pipeline()
    return {"status": "ok", "destinations": len(p.store.dest_ids), "llm": p.settings.llm.backend,
            "vlm": p.analyzer.name}


@app.post("/recommend")
def recommend(body: RecommendBody) -> dict:
    img_path = None
    if body.image_b64:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False, dir=ROOT / "outputs") as fh:
            fh.write(base64.b64decode(body.image_b64))
            img_path = fh.name
    resp = pipeline().recommend(TripRequest(text=body.text, user_id=body.user_id, image_path=img_path),
                                top_k=body.top_k, trace_path=ROOT / "logs" / "traces.jsonl")
    d = asdict(resp)
    d.pop("candidates", None)
    return d
