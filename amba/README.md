# Amba CV deployment - Python port of the VLM wrapper

A short guide to how the SmolVLM-256M pipeline runs on an Ambarella CV-class board, ported from your public C++ wrapper
(`VLMAmbaFwk`) to Python. Interpreter for everything here: **Marigold**.

> **Status.** The Python port, the host simulator and the tests run today (10 tests pass, including exact prompt-token
> parity with the Hugging Face processor). The **real SDK binding is assumed** (names live in `amba_config.yaml`), and
> `onnx_to_flexibin/onnx_to_flexibin.sh` was **never run** (no SDK here). Verify both on the machine that has the SDK.

## Folder

| File | Role |
|---|---|
| `amba_config.yaml` | **One place to configure everything**: backend, SDK path + binding names, flexibin/tokenizer paths, model geometry, dtypes, tensor order, latency budgets |
| `amba_config.py` | Loads the YAML, applies env overrides, derives the tensor-spec table |
| `host_core.py` | CPU side: tokenizer, prompt ids, image preprocessing |
| `flexi_backend.py` | `FlexiModule` interface + `AmbaSdkModule` (real board) + `OnnxSimModule` (host simulator) |
| `vlm_amba_wrapper.py` | `VLMAmbaFwk`: the port of the C++ class, method by method |
| `decision_router.py` | Latency-aware routing by severity (detector first, VLM only when it pays) |
| `run_vlm.py` | Command-line runner |
| `onnx_to_flexibin/onnx_to_flexibin.sh` | ONNX -> flexibin conversion driver (single file, run it where the SDK is installed) |
| `tests/` | Control-flow tests on a fake flexibin, prompt parity, simulator end-to-end, router |

## Pipeline (what runs where)

**Build (PC with the SDK)** - ONNX x3 -> static shapes -> DRA quantisation (fp16 default) -> `vas` compile -> FlexiDAG
generation -> `vision_encoder.flexibin`, `embed_tokens.flexibin`, `decoder_model_merged.flexibin`.

**Run (board)**

| Step | C++ method | Python method | Notes |
|---|---|---|---|
| Paths | `SetPaths`, env `VLM_FLEXIBIN_*` | `set_paths`, `load_config` | env wins over file |
| Init | `VLM_AmbaInit`, `InitOne` | `vlm_amba_init`, `_init_one` | 3 flexibins + tokenizer |
| Image | `RunVision` | `_run_vision` | Lanczos 512x512, `(x/255-0.5)/0.5`, all-ones pixel mask -> `[64, 576]` features |
| Token embed | `EmbedToken` | `_embed_token` | one token per run |
| KV reset / slide | `ResetKv`, `UpdateKv` | `_reset_kv`, `_update_kv` | past <- present, newest last |
| Decoder | `DecoderStep` | `_decoder_step` | 1 token / run, left-padded mask, position id |
| Main | `VLM_Amba_Main` | `vlm_amba_main` | prefill (82 runs) then greedy decode |

Why the decoder looks odd: the accelerator compiles **one static graph**. So it takes one token per run, the KV cache is a
fixed 256-slot window, a mask hides the unused slots, and the host loops. The cost is one decoder run per prompt token.

Return codes: `0` ok, `1` init/tokenizer, `2` prompt too long, `3` too many `<image>` tokens, `4` no logits, anything else = SDK error.

## Run it

```bash
# host simulator (same graphs through ONNX Runtime, emulating the static contract)
python -m amba.run_vlm --image photo.jpg --backend onnx_sim

# on the board (set sdk.path / sdk.python_module / paths.* in amba_config.yaml first)
python -m amba.run_vlm --image photo.jpg --backend amba_sdk

# severity routing: detector -> severity -> how much VLM to run
python -m amba.run_vlm --image photo.jpg --severity
```

Environment overrides: `AMBA_BACKEND`, `AMBA_SDK_PATH`, `VLM_FLEXIBIN_VISION|EMBED|DECODER`, `VLM_TOKENIZER_JSON`, `AMBA_SIM_MODEL_DIR`.

## Latency-aware decisions

`decision_router.py` runs the fast detector first, maps detections to a severity, then spends only what the severity justifies:
**critical** -> act on the detector alone, **high** -> short VLM answer (few tokens, bounded latency), **medium** -> normal answer,
**low** -> skip the VLM. Every stage is timed against a budget (`decision.budgets_ms`), so a slow run is visible.

## Measured on the host simulator (desktop CPU; re-measure on the board)

Vision about 0.9 s, prefill about 1.3 s (82 single-token runs, about 15 ms each), decode about 14 ms per generated token.

> **Simulator note.** The shipped optimised ONNX decoder uses fused attention that does **not** reliably ignore a zero-padded KV window
> (measured: max logit difference 23.5 and a different argmax when the dims are simply fixed). The simulator therefore slices the window to the
> valid tokens before calling the dynamic graph. That is right for testing the host control flow, but it is not what the board runs: the compiled
> flexibin must come from a decoder exported with explicit masked attention. See `docs/ONNX_TO_FLEXIBIN_GUIDE.md`, section 5.2b.

## Checklist for the first run on the board

1. Install/enable the SDK in the interpreter; set `sdk.path` and `sdk.python_module`.
2. Correct the binding names in `sdk:` (class, config fields, methods, buffer attribute, trigger constant).
3. Convert the ONNX files (`onnx_to_flexibin.sh --dry-run` first, then for real); copy the flexibins to the board.
4. Compare tensor order/shape with the flexibin shape files and fix `tensors:` / `dtypes:` if needed.
5. Run the simulator and the board on the same photo and compare the answer text.
6. Re-measure the budgets and edit `decision:`.
