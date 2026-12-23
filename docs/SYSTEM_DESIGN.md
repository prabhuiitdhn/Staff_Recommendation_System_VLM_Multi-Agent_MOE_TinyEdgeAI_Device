# System design: on-device multi-agent VLM recommender - problem and solutions

An interview-style walk-through. Each section is **Problem -> Solution -> Trade-off -> What I measured or would measure**.

## 1. Problem

Given a traveller's text and **reference photos** ("somewhere like this"), recommend trips that fit the budget, season and constraints,
explain why, and do it **on a tiny device** (phone/embedded) with bounded latency, privacy and graceful failure.

Functional: parse intent, understand photos, rank destinations, price trips, respect hard constraints, plan days, explain.
Non-functional: cold-start quality, no hallucinated prices, offline-capable, memory/latency budget, auditable decisions, safe against prompt injection.

## 2. High-level architecture

![](architecture.png)

Perception (VLM + detector) -> intent (LLM) -> retrieval + quotes -> six experts -> gate -> hard guardrails -> **expert debate** -> plan -> grounded answer.

## 3. Key decisions (with alternatives)

| Decision | Chosen | Alternatives | Why / trade-off |
|---|---|---|---|
| Numbers and scores | Deterministic code | Let the LLM compute | LLMs mis-add, hallucinate, are untestable and slow; grounding guard enforces it |
| Ranker | Hand-built experts + gate | One learned ranker (GBDT / neural) | Explainable, cold-start friendly, testable. Replace the gate by a learned one when click data exists |
| Cold start | Intent-driven content + fold-in + popularity | Questionnaire, bandits, two-tower | Text already carries the intent; bandits come with live traffic |
| Photos | VLM (open vocabulary) + detector (boxes, fast) | VLM only / CLIP zero-shot | Complementary evidence; both run on device in ONNX |
| Debate | Deterministic arguments + LLM only re-voices | LLM-written debate | Auditable, cheap, bounded; LLM voice is optional per agent |
| Hard vs soft rules | Hard filter + relaxation ladder | Soft penalties only | Safety/avoid lists must never be violated; budget degrades gracefully |
| LLM placement | Per-agent routing (Ollama local or cloud) | One model for all | Small model for parsing, larger for the final answer; every call has a fallback |
| Static graph on the NPU | 1 token / run + fixed KV window | Dynamic shapes | The accelerator compiles one static graph; cost = one run per prompt token |

## 4. Tiny-device budget (measured, desktop CPU; re-measure on the target)

![](figures/fig09_on_device_budget.png)

| Item | Value |
|---|---|
| Model files | 486 MB (YOLOX-tiny 19 MB, SmolVLM vision fp32 357 MB, embed int8 27 MB, decoder q4 83 MB) |
| Load | YOLOX 0.2 s, SmolVLM about 6 s |
| Memory | 879 MB after load, **1.36 GB peak** (the fp32 vision encoder + a 2200 px photo) |
| Photo analysis | YOLOX about 90 ms; caption about 1.7 s; place about 0.35 s; theme about 0.3 s; **about 2.3 s per photo** |
| Rest of the pipeline | about 7-9 ms p50 in Python/numpy (mock LLM) |

**Levers when too heavy:** quantised vision encoder (size vs speed measured), downscale photos before preprocessing (cuts peak memory),
fewer questions per photo, cache by image hash, analyse once per session, move only the LLM to the cloud.

## 5. Device / cloud split

![](figures/fig10_system_design.png)

On device: photos, perception, ranking, guardrails, debate, planner. In the cloud (optional): LLM phrasing, live prices, tuning, A/B tests.
Privacy rule: **photos never leave the device**; only text and verified facts go to a language model.

## 6. Failure modes and fallbacks

| Failure | Behaviour |
|---|---|
| LLM down / bad JSON | Rule-based intent; template answer |
| LLM invents a price | Grounding check rejects it -> template answer |
| VLM unavailable | Skip the photo, text-only path (mock/none backend) |
| Nothing satisfies constraints | Relaxation ladder, and the user is told what was relaxed |
| Prompt injection | Block (>= 2 hits) or strip (1 hit); user text is fenced as data |
| Unrealistic budget | Warn, show cheapest options |
| Low debate confidence | Reported as "low confidence", dissent listed |

## 7. Latency-aware decisions

Run the **fast detector first**, map to a severity, spend only what it justifies: critical -> act on the detector alone; high -> short
VLM answer; medium -> normal; low -> skip (`amba/decision_router.py`). Every stage is timed against a budget.

## 8. Evaluation and experimentation plan

Offline: cold-start protocol (whole users held out), ablations, baselines, guardrail suite, image-query benchmark. Online (next): A/B with
conversion, price-regret, constraint-violation and latency guardrail metrics; shadow-mode the debate first; per-segment monitoring.

## 9. Scaling to production

100k+ destinations: ANN retrieval (two-tower / embeddings) before the experts; learned ranker on logged data; feature store; cached
price/availability API; per-market models; the debate runs only on the top handful. JEPA-style latent predictor = a future expert behind the same interface.

## 10. Hardware path

ONNX -> static shapes -> quantisation -> flexibin -> board; Python port of the wrapper with a host simulator (`amba/`).
![](figures/fig11_amba_deployment.png)

## 11. Risks and honest limits

Synthetic data; intent accuracy is optimistic (parser and generator share phrasing); the vision expert shows no measurable lift on synthetic
photos; the real Amba SDK binding and the flexibin conversion script are **unverified** until run where the SDK exists.
