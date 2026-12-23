# Career kit: resume, LinkedIn and Naukri text

Copy, then adapt. Every number below is from this repository's own runs (`outputs/metrics_report.md`, `outputs/real_photo_benchmark.json`).
Users, bookings and prices are **synthetic**; say so if asked. No salary figures are given here (verify on levels.fyi / Glassdoor / the posting).

## 1. Resume bullets (pick 3-4)

- Built an on-device multi-agent travel recommender: SmolVLM-256M and YOLOX-tiny (ONNX Runtime) read a user's reference photos, and seven expert agents (perception, interest, collaborative, cost, context, planner, skeptic) debate to a guarded, budget-optimised trip.
- Designed a mixture-of-experts ranker with a context-adaptive gate, tuned on held-out users; cold-start NDCG@10 0.299 vs 0.212 popularity and 0.113 random (synthetic data, standard error about 0.01).
- Cut budget violations from 23% to 0.1% with hard-constraint guardrails, a relaxation ladder and a grounding check that rejects any EUR amount the LLM invents; 14/14 adversarial guardrail cases and 30 automated tests pass.
- Benchmarked the vision stack on 160 real Places365 photos (39% theme accuracy vs 12.5% chance), found and fixed a "predicts culture for everything" collapse with a confusion matrix.
- Profiled edge deployment (about 2.3 s per photo, under 1.4 GB peak on a desktop CPU) and wrote an ONNX-to-flexibin conversion guide for large VLMs, including a measured static-shape KV-cache pitfall.

## 2. LinkedIn post

> I built a travel recommender where the "experts" argue.
>
> You attach a few photos of places you love and write "same price as this, 6 days in June from Amsterdam". A small on-device vision-language model (SmolVLM-256M) and an object detector (YOLOX) read the photos. Then seven agents (perception, interest, collaborative, cost, context, planner and a skeptic) propose, object, rebut and vote. Guardrails enforce budget and safety, and the final answer comes with a cost breakdown, a cheaper-month tip and the full debate transcript.
>
> What I learned:
> - Numbers come from code, not the LLM. The model only phrases verified facts, and a grounding check rejects invented prices.
> - Guardrails cut budget violations from 23% to 0.1%.
> - Cold-start NDCG@10: 0.299 vs 0.212 for popularity (synthetic users, so it shows the pipeline works, not real-world lift).
> - On 160 real photos the tiny VLM got 39% theme accuracy (chance 12.5%). My first version collapsed to "culture" for everything; a confusion matrix showed it, a caption-based lexicon fixed most of it.
> - The debate did not improve accuracy. It gave an audit trail. I reported that as a null result.
>
> Stack: Python, ONNX Runtime, SmolVLM, YOLOX, Ollama, FastAPI, MCP, pytest. Built with a machine-vision background in edge deployment.
>
> Looking for senior recommendation / ranking / agentic-AI roles in Europe, the UK, the US or remote.
>
> #RecommenderSystems #AgenticAI #VisionLanguageModels #EdgeAI #MachineLearning

## 3. Naukri project description

**Project title:** Multi-Agent VLM Travel Recommendation System (On-Device)

**Role:** Machine Learning Engineer (individual project, design to evaluation)

**Duration:** add your dates

**Skills:** Python, Recommender Systems, Vision-Language Models, ONNX Runtime, Agentic AI, LLM, Ollama, FastAPI, Docker, pytest, Computer Vision, Edge AI

**Description (about 900 characters):**
Designed and built a multi-agent travel recommendation system that turns text plus reference photos into guarded, cost-optimised trips. On-device SmolVLM-256M and YOLOX-tiny (ONNX Runtime) analyse photos; six scoring experts feed a context-adaptive mixture-of-experts gate; a seven-agent debate (propose, object, rebut, vote) picks the final trip. Guardrails cover prompt injection, PII, budget, safety and avoid-lists, and a grounding check keeps LLM text faithful to computed prices. Evaluated with a cold-start protocol, ablations and standard errors: NDCG@10 0.299 vs 0.212 popularity; budget violations 23% to 0.1%; 14/14 adversarial cases; 30 tests. Benchmarked on 160 real Places365 photos. Documented edge deployment (ONNX to flexibin, KV-cache constraints). Built on synthetic user data.

## 4. One-line headline

Staff-level ML engineer: recommender systems + agentic AI + on-device vision-language models.

## 5. Interview honesty checklist

- Behavioural data (users, bookings, prices) is synthetic; photos and model weights are real.
- The debate and the vision expert show no accuracy lift; they add explainability and photo-following.
- The Amba SDK binding, the ONNX-to-flexibin script and the Docker files were not run in this environment.
