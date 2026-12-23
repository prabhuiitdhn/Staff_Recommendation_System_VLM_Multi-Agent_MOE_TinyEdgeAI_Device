# Project log: what was built, what happened, what was decided

A chronological record to relate back to when studying. Real outputs live in `outputs/` (metrics, demo transcript) and `logs/` (run logs, traces).

## Timeline

1. **Foundation.** Typed config, logging with per-request traces, dataclass contracts between agents, a deterministic price model.
2. **Synthetic world.** 42 destinations, flights per month, hotels, activities, 400 users with latent tastes, ~4000 bookings from a cost-aware utility, procedural photos. The system never sees the latent taste.
3. **LLM and prompts.** One interface; Mock (offline), Ollama and OpenAI-compatible backends; per-agent routing from config; personas + strict JSON contracts + a fenced-untrusted-text rule.
4. **Guardrails.** Input (injection, PII, tags, length) and output (hard constraints, relaxation ladder, MMR, grounding check).
5. **Experts + gate + pipeline.** Interest, collab, cost, context, vision, reference; a context-adaptive gate; candidates via reciprocal-rank fusion.
6. **Evaluation harness.** Cold-start protocol (primary), warm protocol, baselines, ablations, gate tuning, intent accuracy, guardrail suite, image-query benchmark.
7. **Your real photos.** Venice reference photos -> real SmolVLM-256M + YOLOX (ONNX Runtime, local files, no downloads). Added the reference-city "anchor", "same price" budget and price differences versus the pictured city.
8. **Expert debate.** Seven agents argue the finalists; the verdict decides the top pick; transcript saved in `outputs/demo_transcript.md`.
9. **Figures, diagrams, PDFs, docs, hardware path.** Study figures, draw.io diagram, Amba Python port + simulator, ONNX-to-flexibin driver script, interview material.
10. **Real photos (inference only).** A 55 MB Places365 sample (320 labelled photos), a 160-photo benchmark of the on-device stack (v1 16 % = collapse to "culture"; v2 39 % after switching to caption + visual lexicon), and a real-photo catalogue demo. Details and limits: `docs/REAL_DATA.md`. Added `vlm.allow_huggingface: false` (hub never contacted) and `TRAVEL_RECO_REAL_DIR` (store the sample on another drive; D: ran out of space during this step).

## Bugs and surprises found by reading the outputs (and fixed)

| What I saw | Cause | Fix |
|---|---|---|
| Budget violations stuck at 10.6% even with guardrails | Requests where nothing fits the budget (synthetic users sometimes book over budget); counted against the guardrail | Measure violations only where a feasible package exists; report FeasibleRate |
| Over-budget Bali in the top 5 | 15% budget tolerance | Tolerance 1.0 (cheapest feasible package must fit) |
| Tuned gate worse than hand-set | Tuned on 120 events: overfit | Tune on all tune users; cost-aware objective |
| Grounding check rejected a true "EUR 55" | Number lived inside a warning string | Count numbers inside strings too; compare absolute values |
| "Same price" Venice looked infeasible | Budget = bare trip cost leaves 0 for activities | Budget = photo-city cost + 15% allowance |
| Planner objected "no activity budget" everywhere | Measured leftover after the planner spent it | Measure spare before activities |
| MMR reshuffled the debate order | Diversity term | After a debate, only the country cap applies |
| Photo analysis 12 s for 3 photos | Caption computed twice per photo | Memoise VLM answers per photo |
| Memory probe returned 0 | ctypes call without types | Proper argtypes; real numbers: 879 MB after load, 1.36 GB peak |

## Honest results (synthetic data)

Cold-start NDCG@10: random 0.113, popularity 0.212, best single expert 0.230, MoE 0.299, MoE + debate 0.305. Guardrails: violations 23% -> 0.1%.
Null results reported: vision expert, adaptive gate, detector fusion, debate (accuracy). See `METRICS_ANALYSIS.md`.

## Decisions you made (discussion log)

Tuning metric blend (D1), cold-start as the primary protocol (D2), shipping weights via a re-tuned cost-aware objective and a config file (D3),
real reference photos as the primary vision input, debate as the decision mechanism, Amba deployment as a Python port with a config file (D4).

## Where to look

| I want to see | File |
|---|---|
| A real request, step by step | `outputs/demo_transcript.md` |
| All metrics | `outputs/metrics_report.md`, `outputs/metrics_*.csv`, `outputs/metrics.json` |
| Prompts and agent spans | `logs/traces.jsonl` |
| Run logs | `logs/*.log` |
| On-device numbers | `outputs/on_device_profile.json` |
| Big diagram | `docs/architecture.png`, `docs/architecture.drawio` |
