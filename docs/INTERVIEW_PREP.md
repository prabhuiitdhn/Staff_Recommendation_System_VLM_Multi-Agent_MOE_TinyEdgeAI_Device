# Interview preparation: questions, answers and concepts

Use with `docs/STEP_BY_STEP_GUIDE.md` and `docs/SYSTEM_DESIGN.md`. Each answer is short on purpose: say it in 60-90 seconds.

## A. Project pitch

**30 seconds.** "I built an on-device, multi-agent VLM travel recommender. A user sends text and reference photos; SmolVLM and YOLOX (ONNX) read the photos,
an intent agent parses the text, six experts score destinations, a gate mixes them, hard guardrails enforce budget and constraints, and then seven agents debate
the finalists before a moderator decides. Every number comes from deterministic tools and is grounding-checked. I evaluated it on a cold-start protocol with ablations."

**2 minutes.** Add: the cold-start result (NDCG@10 0.299 vs 0.212 popularity, 0.113 random), guardrails cutting budget violations from 23% to 0.1%, the honest null results
(vision expert, adaptive gate), the on-device budget (486 MB, about 2.3 s per photo), and the Amba port with a host simulator.

**STAR.** *Situation:* travel marketplaces want "inspiration from a photo" with cost control. *Task:* a trustworthy, small, measurable system. *Action:* tools for numbers,
LLM only for language, expert gate, debate, guardrails, offline evaluation, ONNX deployment. *Result:* measured gains over baselines, 27 tests, honest limits.

## B. Recommender fundamentals

1. **What is cold start and how did you handle it?** No history. Intent-driven content matching, a fold-in of the intent into the SVD item space, a popularity prior, and a gate that cuts the collaborative weight to 30%. Other options: questionnaire, bandits, two-tower with side information, zero-shot LLM re-ranking.
2. **Why NDCG, HR and MRR?** One relevant item per request; NDCG rewards a higher rank, HR@k says "is it in the top k", MRR is the mean of 1/rank. I report standard errors because differences under 0.02 are noise.
3. **How did you split data and why?** Whole users held out (cold) as the primary protocol, plus leave-last-out for warm users. Random splits leak the future into the past.
4. **Why a mixture of experts instead of one model?** Interpretability, testability and cold start; the gate re-weights per request. With real click data I would replace the gate by a learned ranker.
5. **How does collaborative filtering work here?** Truncated SVD on log(1+counts); user score = user factors times item factors; cold users via fold-in of a pseudo-history.
6. **Candidate generation vs ranking?** Cheap retrievers (SVD, content, popularity) fused by reciprocal rank, then expensive experts on the pool. With 42 items pruning is a no-op, but the stage exists for scale (ANN, two-tower).
7. **How do you balance accuracy and diversity?** MMR with a per-country cap; measured: diversity changed NDCG within noise.
8. **Popularity bias?** A popularity prior exists but is weak; coverage@5 and novelty are reported; random coverage is 1.0, popularity 0.14.
9. **Offline vs online metrics?** Offline for iteration (cheap), online A/B for truth (conversion, price regret, constraint violations, latency). Offline wins can vanish online.
10. **Why is the vision expert useless in the ablation?** Synthetic photos add little beyond catalogue metadata and the VLM/detector are not trained for them. It is a limit of the data, not necessarily of the idea; I would test on real catalogue photos. I kept it because photo queries need it, and I report the null result.

## C. Agents, debate, LLMs

11. **Why keep numbers out of the LLM?** LLMs mis-add and hallucinate; code is exact, testable and cheap; a grounding check rejects any EUR amount not in the facts.
12. **What exactly is "agentic" here?** Specialised agents with their own prompts/personas and optionally their own models (per-agent routing), orchestrated by a supervisor with a gate, a debate and a moderator, with tools for facts.
13. **How does the debate work?** R0 briefing, R1 proposals (top-3 per expert), R2 objections with severity, R3 rebuttals with mitigation (other experts + concrete fixes such as a cheaper month), R4 vote: score = fused + 0.2 champions - 0.6 objection x (1 - mitigation). Moderator reports winner, confidence, dissent and whether the debate changed the winner.
14. **Is the debate just theatre?** It must change outcomes or add value. It moves scores and reports dissent; on held-out users it matched the plain gate within noise (0.305 vs 0.299), so its value is auditability, not accuracy. I would A/B it before claiming more.
15. **How do you prevent prompt injection?** Layers: pattern block/strip, fence user text in tags and tell the model it is data, neutralise `<` `>`, keep numbers and decisions in code, verify outputs. 14 adversarial cases pass; no single layer is enough.
16. **What if the LLM returns bad JSON?** Schema-check, drop wrong types, fill numbers from regex rules, fall back to rules entirely.
17. **How would you evaluate explanations?** Faithfulness (grounding rate), human or LLM-judge ratings, and whether users act on them; not implemented yet.
18. **Per-agent LLM routing?** Config maps each agent to a backend/model (Ollama small model for parsing and notes, larger for the composer). Every call has a deterministic fallback.
19. **Where could JEPA fit?** As another expert: a latent next-destination predictor over trip histories, or an image encoder instead of SmolVLM tags. It sits behind the same expert interface; the gate still decides.

## D. Vision and on-device

20. **Why a detector AND a VLM?** Detector: fast, closed-vocabulary, boxes. VLM: open-vocabulary scene/place understanding. Fuse them (75/25) and keep per-photo confidence.
21. **How does the place recognition work?** Three short questions per photo; "which city?" answers are matched to catalogue cities; votes across photos give a confidence (2 of 3 photos named Venice -> 0.60).
22. **Why short questions?** A 256M model rambles on long JSON prompts; short single-fact questions with token caps are faster and more reliable.
23. **ONNX quantisation choices?** fp32 vision encoder (quantised ones were slower/unsupported on the CPU provider), int8 embeddings, q4 decoder. A real trade-off between size and speed.
24. **What dominates latency and memory?** Caption decode (about 1.7 s) and the vision encoder; peak memory 1.36 GB because of the fp32 encoder and a large input photo. Levers: downscale, quantise, fewer questions, cache by hash.
25. **How would you fit it on a phone?** Budget memory/latency/battery per stage, quantise, cache, batch questions per image, keep fallbacks, measure on the target device.
26. **Why one token per run and a fixed KV window on Amba?** The accelerator compiles one static graph: no dynamic shapes. The cache is a 256-slot left-padded window with a mask; the host loops and slides present into past.
27. **What does the Python port change?** Same logic method by method; a `FlexiModule` interface with an SDK adapter and an ONNX simulator, config-driven names/paths. The simulator makes the control flow testable without the board (exact prompt-token parity with the HF processor).
28. **What is unverified?** The real SDK binding names and the conversion script's make targets: both are configuration and must be checked where the SDK exists.
29. **Latency-critical decisions by severity?** Detector first (milliseconds); severity maps to how much VLM to spend: critical acts on the detector alone, high gets a short answer, low skips. Budgets are monitored per stage.

## E. System design and production

30. **How would you scale to 100k destinations?** ANN retrieval (two-tower/embeddings), a learned ranker on logs, a feature store, cached price APIs, per-market models; debate only on the top handful.
31. **How do you keep prices correct?** One quote function is the source of truth; experts, planner and answer read it; live prices replace the tables behind the same interface; stale cache fallback.
32. **What are the failure modes?** See the table in `SYSTEM_DESIGN.md`: LLM down, invented prices, VLM unavailable, nothing fits, injection, bad budget, low debate confidence.
33. **How do you roll it out?** Shadow mode, then a small A/B with guardrail metrics (violations, latency), monitor by segment, rollback switch.
34. **What would you do with real data?** Replace the hand gate with a learned ranker, add position-bias correction, evaluate with counterfactual (IPS) estimators, calibrate confidence.

## F. Honesty questions (say these confidently)

35. **What are the weaknesses?** Synthetic data; optimistic intent accuracy; vision expert null; adaptive gate not better than static; debate not shown to improve accuracy; SDK path unverified.
36. **What did you get wrong first?** Tuning on 120 events overfit; the "no activity budget" objection was wrong by construction (measured leftover after spending); "same price" left no money for activities. I found each by reading outputs and fixed it.
37. **What would you do next?** Real logs, multi-seed confidence intervals, human-judged explanations, a learned ranker, board measurements.

## G. Discussion log (your own answers, refined)

- **D1.** *Why keep numbers out of the LLM?* (above, Q11). Tuning metric chosen: a business-aware blend, later extended with a cost-ratio term.
- **D2.** *Cold-start techniques besides down-weighting CF:* content/intent retrieval, contextual popularity, bandits, onboarding questionnaire, side-information models, zero-shot LLM reasoning. Split chosen: whole users held out.
- **D3.** *Vision expert shows no lift - bug, bad expert, or limit of the evaluation?* You pointed to using the real reference photos as the user input and extracting predicted features from them: done (caption, place, theme, objects). Shipping weights: re-tuned with a cost-aware objective and shipped via a config file.

## H. Concept checklist (tick before the interview)

- [ ] Explain NDCG with a worked example  - [ ] Draw the cold-start flow  - [ ] State why guardrails raise NDCG here and why that may not transfer
- [ ] Walk through one debate round with real numbers  - [ ] Explain the static KV window  - [ ] Give three fallbacks and when each fires
- [ ] Quote the on-device budget  - [ ] Name two things you would not claim from synthetic data
