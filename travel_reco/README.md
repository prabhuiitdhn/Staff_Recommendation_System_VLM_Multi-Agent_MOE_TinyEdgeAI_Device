# `travel_reco/` at a glance

The whole recommender: a request goes in (text + optional reference photos), a guarded, cost-optimised, debated trip list comes out.
About 3,000 lines of Python in 11 small packages; each package has one job.

## Block diagram

```
                         cli.py  /  api.py  /  mcp_server.py          <- entry points
                                        |
                                        v
              +-----------------------------------------------------------+
              |  orchestrator/pipeline.py   (supervisor, ~200 lines)      |
              +-----------------------------------------------------------+
                |        |         |          |          |        |
   (1) guardrails/   (2) vlm/    (3) agents/   (4) retrieval/  (5) orchestrator/  (6) debate/
    input_guard      analyzer     intent         collaborative    gate              room
    output_guard     smolvlm_onnx intent_rules   (SVD, fold-in)   (MoE weights)     (7 agents,
                     detector     experts x6                                         5 rounds)
                     (YOLOX)      planner                                              |
                        |         composer                                             v
                        v            |                                          (7) agents/composer
                   runtime/          v                                           + guardrails/output_guard
                   ort_session    llm/ (mock | ollama | openai)                  (grounding check)
                                  prompts/ (personas, JSON contracts)

   data/  (catalogue, generator, store)     pricing.py (one price model)     schemas.py (contracts)
   config.py + configs/*.yaml               logging_utils.py (spans, traces)  evaluation/ (metrics, ablations)
```

## Packages

| Package / file | Job | Key files |
|---|---|---|
| `orchestrator/` | Runs the request end to end; the gate mixes expert scores | `pipeline.py`, `gate.py` |
| `guardrails/` | Input: injection, PII, length. Output: hard constraints, relaxation, diversity (MMR), grounding check | `input_guard.py`, `output_guard.py` |
| `vlm/` | Photo understanding: SmolVLM captions/place, YOLOX objects, fused "vibe" + reference city | `analyzer.py`, `smolvlm_onnx.py`, `detector.py` |
| `runtime/` | Thin ONNX Runtime session shared by VLM and detector | `ort_session.py` |
| `agents/` | Intent parsing (LLM + rules), six scoring experts, planner, composer | `intent.py`, `experts.py`, `planner.py`, `composer.py` |
| `debate/` | Seven agents propose, object, rebut, vote; moderator verdict | `room.py` |
| `retrieval/` | SVD collaborative filtering, cold-start fold-in, candidate pool | `collaborative.py` |
| `llm/`, `prompts/` | One LLM interface (mock / Ollama / OpenAI), per-agent routing, prompt templates | `base.py`, `templating.py`, `templates.py` |
| `data/` | Synthetic world: catalogue, flights, users, bookings, photos | `generator.py`, `store.py`, `catalog.py` |
| `evaluation/` | Cold/warm protocols, baselines, ablations, tuning, guardrail suite | `harness.py`, `metrics.py` |
| top level | `pricing.py` (price model), `schemas.py` (dataclass contracts), `config.py`, `logging_utils.py`, `report.py`, `cli.py`, `api.py`, `mcp_server.py` | |

## Request flow in one line each

1. **Guard** the text. 2. **Analyse** photos (VLM + detector) into a vibe and a reference city. 3. **Parse** intent (LLM + rules), build the interest vector.
4. **Quote** every destination, **retrieve** candidates. 5. Six **experts** score; the **gate** fuses. 6. **Hard constraints** (relax if nothing fits).
7. **Debate** the finalists, **plan** days, **compose** a grounded answer.

## Rules the code follows

- Numbers and scores come from deterministic code; the LLM only parses and phrases (grounding check enforces it).
- Every model call has a fallback; mock backends make everything runnable offline.
- Behaviour is configured in `configs/` (backends, weights, debate mode), not hard-coded.
- Dependencies point one way: `orchestrator` -> `agents`/`debate`/`guardrails`/`vlm`/`retrieval` -> `llm`/`runtime`/`data` -> `schemas`/`constants`.

Full guides: `../docs/STEP_BY_STEP_GUIDE.md`, `../docs/SYSTEM_DESIGN.md`, big diagram `../docs/architecture.png`.
