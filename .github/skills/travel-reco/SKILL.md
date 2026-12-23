---
name: travel-reco
description: Run, evaluate and extend the multi-agent MoE travel recommender (text + reference-photo requests, guardrails, cost optimisation, on-device SmolVLM/YOLOX). Use when asked to get trip recommendations, reproduce metrics, add an expert/agent, or switch LLM/VLM backends.
---

# travel-reco skill

Project root contains the `travel_reco` package. Use the Marigold conda env (or any env with `requirements.txt`).

## Common tasks
- Generate data (deterministic): `python -m travel_reco.cli generate-data`
- Ask for trips: `python -m travel_reco.cli recommend --text "6 days in June from Amsterdam, beaches and food, 2500 euro"`
- With reference photos (real on-device models): add `--image a.jpg b.jpg --vlm smolvlm_onnx --detector yolox_onnx`
- Full demo transcript: `python -m travel_reco.cli demo` -> `outputs/demo_transcript.md`, `logs/demo_run.log`
- Metrics: `python -m travel_reco.cli evaluate --trials 40` -> `outputs/metrics_report.md` (also writes `configs/tuned_weights.yaml`)
- Tests: `python -m pytest tests -q`
- MCP tools (needs `pip install mcp`): `python -m travel_reco.cli mcp` exposes `recommend_trips`, `quote_trip_cost`, `tag_image`, `check_guardrails`.

## Where things live
- Pipeline: `travel_reco/orchestrator/pipeline.py`; gate: `orchestrator/gate.py`
- Experts: `travel_reco/agents/experts.py` (add a new `Expert` subclass, register it in `default_experts`, give it a persona in `prompts/templates.py`)
- Guardrails: `travel_reco/guardrails/`; prompts: `travel_reco/prompts/templates.py`
- Config: `configs/default.yaml` (per-agent LLM routing under `llm.per_agent`; models folder under `vlm.models_dir`)

## Rules
- Numbers and scores come from deterministic code; the LLM only parses text and phrases verified facts (grounding check enforces it).
- Never download models: SmolVLM and YOLOX ONNX files are read from `vlm.models_dir` / env `TRAVEL_RECO_MODELS_DIR`.
- Dataset and queries are synthetic; do not present metrics as real-world performance.
