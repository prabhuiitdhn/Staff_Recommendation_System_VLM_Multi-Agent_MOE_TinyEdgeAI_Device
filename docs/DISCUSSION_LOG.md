# Discussion Log

A running record of design discussions between you and the assistant while the project was built.
Each entry: what was asked, what was decided, and why. These feed into `INTERVIEW_PREP.md`.

---

## D0 - Early scope decisions

- Per-agent LLM routing via config (small model for intent and notes, larger for the composer), Ollama as the target backend.
- MCP server and a `SKILL.md` to be added once the core pipeline works.
- JEPA-style latent predictor: documented as a Phase 2 extension behind the same expert interface, not in the core.
  JEPA predicts in latent space, so it fits as a next-destination embedding predictor or as an image encoder
  replacing SmolVLM tags. It is an expert, not the decision-maker; the gate still decides.

---

## D1 - LLM vs deterministic tools, and the tuning metric

**Context:** The LLM does language work (intent parsing, notes, final answer); deterministic code produces every
number (prices, totals, scores).

**Q1 (interview-style): Why keep numbers and scores out of the LLM?**
You asked for the full answer to be written up in the interview-prep doc (see `INTERVIEW_PREP.md`). Short version:
1. LLMs are unreliable at arithmetic and exact state (flight x travellers + hotel x nights x rooms + daily x days x travellers).
2. They hallucinate prices that are not in the catalogue.
3. They are non-deterministic, so you cannot unit-test or regression-test them.
4. Scoring 30 candidates with an LLM costs 30 slow, expensive calls; vectorised code takes microseconds.
5. Deterministic numbers are auditable: a grounding check can verify that every number in the final text came from a tool.

**Q2 (decision): Which metric should gate tuning optimise?**
Decision (chosen by you): **Blend = NDCG@10 minus a penalty for budget violations.**
Why: a pure accuracy metric can reward expensive destinations the user would never book. The blend encodes the
business rule that over-budget recommendations are harmful even when they match taste.

---

## D2 - Cold start and the evaluation split

**Q1 (interview-style): A brand-new user asks for "somewhere warm and cheap in March". Name two cold-start techniques besides down-weighting collaborative filtering.**
You asked what would be better. For this exact case the best stack is:
1. **Content / intent-based retrieval** (what we do): the text gives themes, budget and month, so match them to destination metadata and VLM image tags. No history needed.
2. **Contextual popularity**: popular destinations for similar context (origin, month, party size) as a prior.
3. **Exploration (bandits, e.g. Thompson sampling)**: show a diverse first slate, learn from clicks, shift to exploitation quickly.
4. **Short onboarding questionnaire or imported signals** (saved places, social profile) to seed the profile.
5. **Side-information models** (two-tower or LLM embeddings of item metadata) so new users and items get vectors from features, not interactions.
6. **Zero-shot LLM reasoning** over item metadata, as a re-ranker or explanation layer.

Our pipeline uses 1, 2 (popularity prior) and a form of 5 (`fold_in`: a pseudo-history built from the intent is projected into the SVD item space).

**Q2 (decision): How to split data for offline evaluation?**
Decision (chosen by you): **hold out whole users, so pure cold start is the PRIMARY benchmark.**
- 25% of users = `cold-test` (never in training, no history passed to the pipeline).
- 15% of users = `cold-tune` (used only for gate tuning).
- 60% of users = warm, with leave-last-out (`val` = second-last booking, `test` = last booking). Reported as the secondary result.

Why it matters: it matches a new visitor, which is where text-intent plus multi-agent systems should beat pure collaborative filtering.

---

## D3 - Reading the metrics; shipping weights

**Q1 (interview-style): The vision expert shows no lift in the ablation. Bug, bad expert, or limit of the evaluation?**
Your reply pointed to using the real reference photos as the user's input and extracting predicted features from them. Done: caption, place, theme and objects from SmolVLM + YOLOX,
fused into a vibe and a reference city. Interview answer: the synthetic catalogue photos add little beyond metadata, so it is a limit of the evaluation first; test on real catalogue photos before judging the idea.

**Q2 (decision): Which weights ship?** You chose "complex but easier to deploy and better for market profits". Implemented: re-tune with an objective that also rewards cheaper packages
(NDCG@10 - 0.5 x budget violations - 0.3 x cost ratio) and ship through `configs/tuned_weights.yaml`, loaded automatically, deletable to fall back.

---

## D4 - Scope additions

- **Debate:** experts debate the finalists; the verdict decides the top pick (config: auto when photos are present).
- **Hardware:** Amba deployment as a Python port of the board wrapper with a config file for SDK path, models and tensor layout; a host simulator; a latency-aware severity router.
- **Conversion:** one driver script for ONNX to flexibin (never run here) and a separate explanatory guide.
- **Privacy rule:** nothing from private SDK material is stored in this project; the guides are written in general terms.
