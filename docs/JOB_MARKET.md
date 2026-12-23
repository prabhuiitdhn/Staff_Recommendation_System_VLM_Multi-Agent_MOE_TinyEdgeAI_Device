# Job-market focus: where this project points

**Headline for a resume/LinkedIn line:** *Built an on-device multi-agent VLM travel recommender where perception, cost, planning and skeptic agents
debate a user's photos into a guarded, budget-optimised trip, running on SmolVLM and YOLOX ONNX with a mixture-of-experts gate, grounding checks
and measured cold-start evaluation.*

![](skillset_resume.png)

## Why aim at high-paying roles in the VLM era

- Recommendation and ranking drive conversion and margin at travel marketplaces, so those teams are well funded. Photos ("somewhere like this") turn a text-ranking job into a multimodal one.
- The scarce skill is the **system**: multi-agent orchestration, guardrails, grounded outputs, offline evaluation (cold start, ablations, constraint violations) and edge deployment. Many can call a VLM; few can own all of that.
- Your edge is the combination: machine-vision deployment on tiny devices (ONNX, quantisation, a hardware wrapper) plus recommender evaluation.
- On-device VLMs matter for privacy, latency and inference cost.

## Target roles and keywords

| Role | Keywords to search |
|---|---|
| Senior / Staff ML Engineer - Recommendation, Ranking, Personalization | recommendation, ranking, personalization, learning to rank, retrieval, A/B testing |
| Applied Scientist - Multimodal / Vision-Language | VLM, multimodal, vision-language, CLIP, captioning, grounding |
| ML Engineer - Agentic AI / LLM applications | agentic, tool use, RAG, guardrails, evaluation, LLM routing |
| Edge / On-device ML Engineer (CV) | ONNX, quantisation, TensorRT/NPU, latency, embedded |

Boolean string (LinkedIn / Google Jobs):
`("recommendation" OR "ranking" OR "personalization" OR "personalisation") AND ("multimodal" OR "vision-language" OR "VLM" OR "agentic" OR "LLM") AND ("Senior" OR "Staff" OR "Applied Scientist" OR "ML Engineer") AND ("visa sponsorship" OR "relocation" OR "remote EU")`

Typical employers to watch (not a claim that they are hiring): Booking.com, Expedia, Skyscanner, Trip.com, MakeMyTrip, Airbnb, GetYourGuide, Tripadvisor, plus European travel/mobility startups.

## Compensation: verify, do not trust this document

I could not retrieve current compensation data during this project, so **no salary figures are given here**. Fill this table yourself:

| Company / role | Level | Location | Source (levels.fyi / Glassdoor / posting) | Date checked | Base | Total comp |
|---|---|---|---|---|---|---|
| | | | | | | |

Also verify from official sources: work-permit routes and sponsorship for your target country, tax treatment, relocation support, and remote-work rules (EU, UK, US).

## Positioning

- Lead with the **system and its measurements**, not the model: cold-start NDCG@10 0.299 vs 0.212 (popularity) vs 0.113 (random); budget violations 23% -> 0.1% with guardrails; 14/14 adversarial cases; 27 tests. Always add "on synthetic data".
- Show **honest null results** (vision expert, adaptive gate, debate not improving accuracy): this is what senior reviewers look for.
- Show the **hardware path**: ONNX models, quantisation choices, measured memory/latency, a Python port of the board wrapper with a host simulator.
- Be ready for: ranking metrics and cold start, experiment design, LLM guardrails and evaluation, system design for a device/cloud split (see `INTERVIEW_PREP.md`).

## Resume bullets (edit to your voice)

- Designed an on-device multi-agent VLM recommender (SmolVLM-256M + YOLOX in ONNX Runtime) that turns reference photos and text into budget-constrained trips; photo analysis about 2.3 s on a desktop CPU, 486 MB of models.
- Built a mixture-of-experts ranker with an expert debate layer and deterministic guardrails; on a held-out-user cold-start benchmark NDCG@10 reached 0.299 vs 0.212 for popularity, with budget violations cut from 23% to 0.1% (synthetic data).
- Added grounding checks that reject any price not produced by tools, a prompt-injection defence with a 14-case adversarial suite, and graceful degradation for every model call.
- Ported a C++ Amba board wrapper for a static-graph VLM decoder (fixed KV window) to Python with a host simulator, config-driven SDK bindings and a latency-aware severity router.
