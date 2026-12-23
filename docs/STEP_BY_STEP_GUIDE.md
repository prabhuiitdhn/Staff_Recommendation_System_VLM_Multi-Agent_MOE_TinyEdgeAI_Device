# Step-by-step guide: understand the whole project

Learn it in this order. Each step says **what the block does, why it exists, where the code is, and what to look at**.
Figures are in `docs/figures/`; the big picture is `docs/architecture.png` (editable: `docs/architecture.drawio`).

![architecture](architecture.png)

## 0. Concepts you need first (5 minutes)

| Term | Meaning here |
|---|---|
| Recommender | Ranks destinations for a request. We predict the user's **next booked destination** |
| Cold start | A user with **no history**. This is the primary benchmark |
| Collaborative filtering (CF) | "Travellers like you booked X". Truncated SVD on the user x destination matrix |
| Content-based | Match the user's interest vector with destination theme metadata |
| Expert / agent | One viewpoint (cost, context, interest, collab, vision, reference...) that scores candidates in [0,1] and explains why |
| Mixture of experts (MoE) gate | Per-request weights that mix expert scores |
| Guardrail | A rule the ranking can never break (budget, flight limit, avoid lists, injection defence) |
| Grounding | Every number in a generated answer must exist in the tool facts |
| VLM | Vision-language model (SmolVLM-256M): answers questions about a photo |
| Detector | YOLOX: boxes + COCO labels for objects in a photo |
| Debate | Experts propose, object, rebut and vote; a moderator issues a verdict |
| NDCG@k / HR@k / MRR | Ranking metrics for "is the true item near the top?" |

## 1. Run it (Marigold interpreter)

```bash
python -m travel_reco.cli generate-data        # synthetic catalogue, users, bookings, photos (deterministic)
python -m travel_reco.cli demo                 # 6 scenarios incl. your Venice photos -> outputs/demo_transcript.md
python -m travel_reco.cli evaluate --trials 40 # metrics, ablations, tuning -> outputs/metrics_report.md
python -m pytest tests amba/tests -q           # 30 tests (amba/tests is optional: hardware path)
```

Read `outputs/demo_transcript.md` once: it shows every block's output for real requests.

## 2. The data (`travel_reco/data/`)

42 destinations, 8 origins, flight prices per month, hotel tiers, activities, 400 users with **latent** tastes, ~4000 bookings with a
cost-aware utility, procedural photos. The system never sees the latent taste. Catalogue theme scores are deliberately noisy.
**Synthetic data shows the pipeline works, not real-world lift.**

## 3. Block by block

### Block 1 - Input guard  (`guardrails/input_guard.py`)
Sanitise, cap length, block prompt injection (>= 2 pattern hits), strip a single hit, mask PII, neutralise `<tags>`.
![](figures/fig01_input_guard.png)

### Block 2 - Photo analyzer  (`vlm/`, `runtime/`)
SmolVLM-256M (ONNX) answers three short questions per photo; YOLOX-tiny (ONNX) finds objects; both fuse into a theme "vibe";
the place answers vote for a **reference city (anchor)**. Real models read from the local models folder, nothing is downloaded.
![](figures/fig02_photo_analyzer.png)

### Block 3 - Intent agent  (`agents/intent.py`, `intent_rules.py`, `prompts/`)
Free text -> strict JSON via the LLM (Ollama/mock), schema-checked, numbers cross-checked by regex rules, currency converted in code.
![](figures/fig03_intent_agent.png)

### Block 4 - Interest vector  (`agents/experts.py: build_interest_vector`)
Long-term history blended with the session intent (and the anchor city's themes) into one 8-theme vector.

### Blocks 5-6 - Quotes and candidates  (`pricing.py`, `retrieval/`)
One deterministic price model: flights + hotel + daily costs, season multipliers, cheaper-month search. Candidates via reciprocal-rank
fusion of SVD, content match and popularity (cold start uses a fold-in of the intent).
![](figures/fig04_quote_engine.png)

### Blocks 7-8 - Experts and gate  (`agents/experts.py`, `orchestrator/gate.py`)
Six experts: interest, collab, cost, context, vision, reference. The gate mixes them; weights live in `configs/tuned_weights.yaml`.
![](figures/fig05_experts_gate.png)

### Blocks 9-10 - Output guardrails  (`guardrails/output_guard.py`)
Hard constraints on the cheapest feasible package; a relaxation ladder when nothing fits; grounding check on generated text.
![](figures/fig07_output_guardrails.png)

### Block 11 - Expert debate  (`debate/room.py`)
Seven agents (perception, interest, collab, cost, context, planner, skeptic): R0 briefing, R1 proposals, R2 objections,
R3 rebuttals + mitigation, R4 revised vote, moderator verdict (winner, confidence, dissent, changed vs pre-debate?).
![](figures/fig06_debate.png)

### Blocks 12-15 - Plan, explain, answer  (`agents/planner.py`, `composer.py`)
Greedy-knapsack itinerary, one grounded sentence per top expert, composer text checked by the grounding guard (template fallback).

## 4. Measure it
![](figures/fig08_metrics.png)
Read `docs/METRICS_ANALYSIS.md` for the honest reading (what is signal, what is noise).

## 5. Make it small: tiny-device design
![](figures/fig09_on_device_budget.png)
![](figures/fig10_system_design.png)

## 6. Put it on the hardware (Amba)
![](figures/fig11_amba_deployment.png)
`amba/README.md` explains the Python port of the C++ wrapper, the config file, the simulator and the converter script.

## 7. Exercises (do these to really own it)

1. Turn the debate off (`debate.mode: off`) and compare the Venice answer.
2. Remove one expert from `default_experts()` and re-run `evaluate`; predict the change first.
3. Add a new expert (e.g. "crowd level"): subclass `Expert`, register it, add a persona in `prompts/templates.py`, add an objection rule in `debate/room.py`.
4. Point `llm.per_agent` at two different Ollama models and read `logs/traces.jsonl` to see the prompts.
5. Change `max_past` in `amba_config.yaml` and see which requests now return code 2.
6. Break the grounding check on purpose (return a made-up price) and watch the template fallback fire.
