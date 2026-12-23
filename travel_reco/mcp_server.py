"""MCP server: exposes each expert capability as a tool so any MCP client (Copilot, Claude Desktop, agents on Ollama)
can call them independently.   python -m travel_reco.cli mcp   (stdio transport)

Requires `pip install mcp`.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Optional

from .config import ROOT, load_settings
from .guardrails import check_input
from .orchestrator import RecoPipeline
from .schemas import TripRequest

_pipe: Optional[RecoPipeline] = None


def _p() -> RecoPipeline:
    global _pipe
    if _pipe is None:
        _pipe = RecoPipeline.from_settings(load_settings())
    return _pipe


def recommend_trips(text: str, user_id: Optional[int] = None, image_path: Optional[str] = None, top_k: int = 5) -> str:
    """Full pipeline: guardrails -> intent -> experts -> gate -> guardrails -> plan -> answer (JSON)."""
    r = _p().recommend(TripRequest(text=text, user_id=user_id, image_path=image_path), top_k=top_k,
                       trace_path=ROOT / "logs" / "traces.jsonl")
    d = asdict(r)
    d.pop("candidates", None)
    return json.dumps(d, default=str, ensure_ascii=False)


def quote_trip_cost(origin: str, dest_id: str, month: int, days: int, travelers: int = 1,
                    budget_eur: Optional[float] = None) -> str:
    """Cost expert as a tool: cheapest sensible package + cheaper-month tip for one destination (JSON)."""
    p = _p()
    q = p.store.prices.quote(origin, dest_id, month, days, travelers, budget_eur, None, p.settings.pipeline.flex_months)
    return json.dumps(asdict(q) if q else {"error": "no flight for this origin/destination"})


def tag_image(image_path: str) -> str:
    """Vision expert as a tool: VLM + detector evidence for a photo (JSON)."""
    e = _p().analyzer.analyze(image_path)
    return json.dumps({"vibe": e.vibe, "objects": e.objects, "vlm": e.vlm_tags, "detector": e.det_tags})


def check_guardrails(text: str) -> str:
    """Guardrail as a tool: sanitise a request and report injection / PII flags (JSON)."""
    g = check_input(text, _p().settings.guardrails)
    return json.dumps({"blocked": g.blocked, "reason": g.reason, "clean_text": g.text, "flags": g.flags,
                       "warnings": g.warnings})


def main() -> None:
    from mcp.server.fastmcp import FastMCP
    server = FastMCP("travel-reco")
    for fn in (recommend_trips, quote_trip_cost, tag_image, check_guardrails):
        server.tool()(fn)
    server.run()


if __name__ == "__main__":
    main()
