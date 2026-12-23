# Multi-agent MoE travel recommender (VLM + detector + debate)

Photo in, expert debate out: an on-device, multi-agent recommender that turns text and reference photos into guarded, cost-optimised trips.
Interpreter used throughout: **Marigold** (conda). Everything runs offline by default (mock LLM, synthetic data); real on-device models are plug-ins.

## In short

**What it is.** You write "6 days in June from Amsterdam, beaches and food, same price as this photo" and attach photos. A small on-device VLM
(SmolVLM-256M) and detector (YOLOX-tiny) read the photos; seven expert agents (perception, interest, collaborative, cost, context, planner, skeptic)
propose, object, rebut and vote; guardrails enforce budget, safety and avoid-lists; the answer comes with a cost breakdown, a cheaper-month tip and a
debate transcript. Prices and scores come from deterministic code, and the LLM only phrases verified facts.

**What is measured.** Cold-start NDCG@10 0.299 vs popularity 0.212 and random 0.113 (synthetic users, 1019 held-out requests); budget violations
23% -> 0.1%; guardrail suite 14/14; 30 tests; real-photo theme accuracy 39% vs 12.5% chance (160 Places365 photos); about 2.3 s per photo on a desktop CPU.
Honest limits: users, bookings and prices are synthetic, and the debate does not raise accuracy (it adds an audit trail).

### High-level block diagram

```
 INPUTS            UNDERSTAND (on device)        DECIDE                         DELIVER            DEPLOY
+-----------+     +-----------------------+     +--------------------------+   +-------------+    +----------------------+
| text      | --> | input guard           | --> | quotes + candidates      |   | ranked trips|    | ONNX -> flexibin     |
| photos    |     | intent (LLM + rules)  |     | 6 experts + MoE gate     | ->| cost split  | -> | (board toolchain)    |
| history   |     | SmolVLM + YOLOX ONNX  |     | hard constraints + relax |   | cheaper     |    | Python host wrapper  |
| (cold ok) |     | interest vector       |     | 7-agent debate + verdict |   | month tip   |    | severity router      |
+-----------+     +-----------------------+     | planner + grounded text  |   | transcript  |    +----------------------+
                                                +--------------------------+   +-------------+
        evaluation (cold start, ablations)  |  logs + traces  |  CLI / API / MCP / Docker
```

Full diagrams: [docs/architecture.png](docs/architecture.png) (editable: `docs/architecture.drawio`) and [docs/figures/fig13_real_data_to_device.png](docs/figures/fig13_real_data_to_device.png).

### Skills this project demonstrates (for high-paying recommendation / agentic-AI / edge-ML roles)

| Area | Evidence in the repo |
|---|---|
| Recommender systems | cold-start protocol, SVD collaborative filtering, content + popularity fusion, mixture-of-experts gate, NDCG / HR / MRR, ablations, standard errors |
| Agentic AI | multi-agent debate (propose / object / rebut / vote), tool use, per-agent LLM routing (Ollama), MCP server |
| Vision-language models | SmolVLM captioning + place recognition, YOLOX detection, fusion, real-photo benchmark with a confusion matrix |
| Edge / on-device ML | ONNX Runtime, q4/int8 variants, latency and memory budget, ONNX-to-flexibin conversion guide, board wrapper in Python |
| Trust and safety | prompt-injection defence, PII masking, hard constraints with a relaxation ladder, grounding check, adversarial test suite |
| Engineering | modular Python package, config-driven, pytest, JSONL tracing, FastAPI, Docker (unbuilt), reproducible evaluation |

Resume bullets, a LinkedIn post and a Naukri project description are in [docs/CAREER_KIT.md](docs/CAREER_KIT.md); job-market notes are in [docs/JOB_MARKET.md](docs/JOB_MARKET.md).

![architecture](docs/architecture.png)

## Quick start

```bash
python -m travel_reco.cli generate-data            # deterministic synthetic dataset -> data/generated
python -m travel_reco.cli demo                     # 6 scenarios, incl. real photos -> outputs/demo_transcript.md
python -m travel_reco.cli recommend --text "6 days in June from Amsterdam, beaches and food, 2500 euro"
python -m travel_reco.cli recommend --text "same price, lowest cost, 6 days June from Amsterdam for 2" \
        --image data/input_image_reference/*.jpg --vlm smolvlm_onnx --detector yolox_onnx
python -m travel_reco.cli evaluate --trials 40     # metrics, ablations, tuning -> outputs/metrics_report.md
python -m pytest tests amba/tests -q               # 30 tests
```

Real photos (inference only, small download, see `docs/REAL_DATA.md`):

```bash
python -m travel_reco.cli fetch-real-sample        # ~55 MB Places365 sample, 320 labelled photos
python -m travel_reco.cli real-benchmark           # on-device VLM + detector vs labels (39 % vs 12.5 % chance)
python -m travel_reco.cli build-real-catalogue     # one real photo per destination, then TRAVEL_RECO_IMAGE_SOURCE=real
```

Backends (`configs/default.yaml`, env overrides `TRAVEL_RECO_*`): LLM `mock | ollama | openai` (per-agent routing under `llm.per_agent`);
query-photo VLM `mock | smolvlm_onnx`; detector `mock | yolox_onnx | none`. Model files are read from `vlm.models_dir`
(default `models/` inside this repo: `models/vlm/SmolVLM-256M-Instruct` + `models/detector/yolox_tiny.onnx`, bundled with Git LFS; never downloaded).
`vlm.allow_huggingface: false` (default) keeps everything local; huggingface.co is never contacted. Set `TRAVEL_RECO_REAL_DIR` to keep the real sample on another drive.
Debate: `debate.mode: auto | always | off`. Tuned gate weights: `configs/tuned_weights.yaml` (delete it to use the hand-set ones).

## Layout

| Folder | What |
|---|---|
| `travel_reco/` | The system: `data`, `vlm`, `llm`, `prompts`, `guardrails`, `retrieval`, `agents`, `debate`, `orchestrator`, `evaluation`, `runtime`, `cli`, `api`, `mcp_server` |
| `amba/` | Hardware path: Python port of the board wrapper, host simulator, severity router, `onnx_to_flexibin/` driver script, tests |
| `configs/` | `default.yaml`, auto-generated `tuned_weights.yaml` |
| `tests/` | 20 tests (parser, guardrails, metrics, pipeline, debate, anchor, real-photo helpers) |
| `docs/` | Guides, figures, diagram, PDFs |
| `outputs/`, `logs/` | Metrics, transcripts, traces, on-device profile |
| `Dockerfile`, `docker-compose.yml` | Container (not built in the authoring environment: no Docker there) |
| `.github/skills/travel-reco/` | Agent skill describing how to run and extend the project |

## Documents (start with the PDF)

| File | Purpose |
|---|---|
| `docs/Travel_Reco_Project_Guide.pdf` | Everything in one place: concepts, step-by-step, system design, metrics, interview prep |
| `docs/ONNX_to_Flexibin_Guide.pdf` | Conversion techniques, Makefile basics, large-VLM specifics |
| `docs/STEP_BY_STEP_GUIDE.md`, `SYSTEM_DESIGN.md`, `METRICS_ANALYSIS.md`, `INTERVIEW_PREP.md`, `JOB_MARKET.md`, `PROJECT_LOG.md`, `DISCUSSION_LOG.md`, `ONNX_TO_FLEXIBIN_GUIDE.md`, `REAL_DATA.md` | Sources of the PDFs |
| `docs/architecture.drawio` / `.png` | Editable and print-quality workflow diagram |
| `docs/figures/` | One study figure per block (3200 x 1800) |
| `docs/skillset_resume.png` | One-page skill-set image for the resume / job search |
| `docs/CAREER_KIT.md` | Resume bullets, LinkedIn post, Naukri project description (copy and adapt) |
| `amba/README.md` | Short hardware deployment guide |

Rebuild: `python docs/build_diagram.py`, `python docs/build_figures.py`, `python docs/build_skillset_image.py`, `python docs/build_pdf.py`.

## Design rules

1. Numbers and scores come from deterministic code; the LLM only parses text and phrases verified facts (grounding check enforces it).
2. Hard constraints are never soft; when nothing fits, relax in a defined order and say so.
3. Every model call has a fallback; the system degrades, it does not fail.
4. Photos stay on the device.
5. Report null results. The data is synthetic: metrics show that the pipeline works, not real-world lift.

## Honest limits

Synthetic users, bookings and prices (only the photo-theme benchmark uses real photos); intent accuracy is optimistic (parser and generator share phrasing); the vision expert shows no measurable lift on synthetic photos;
the real Amba SDK binding and the ONNX-to-flexibin script are unverified until run where the SDK exists; Docker files were not built here.

## Troubleshooting

- `numpy 2` / `_ARRAY_API not found` warnings in the base interpreter: use the Marigold environment (numpy 1.26).
- Models not found: the VLM files are bundled in **`models/vlm/SmolVLM-256M-Instruct`** (SmolVLM ONNX + tokenizer) and the detector in `models/detector/yolox_tiny.onnx`; see `models/README.md`. After cloning run `git lfs install` and `git lfs pull` if the `.onnx` files are only a few hundred bytes (LFS pointers). To use another folder set `vlm.models_dir` in `configs/default.yaml` or env `TRAVEL_RECO_MODELS_DIR` (the folder that contains `vlm/` and `detector/`). The Amba simulator reads the same folder via `sim.model_dir` in `amba/amba_config.yaml` (relative to the repo root; env `AMBA_SIM_MODEL_DIR`). Nothing is ever downloaded.
- Windows console shows `?` instead of symbols: `set PYTHONIOENCODING=utf-8`.
