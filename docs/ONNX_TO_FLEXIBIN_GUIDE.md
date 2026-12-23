# ONNX to flexibin: conversion techniques, Makefile basics, and what changes for large VLMs

A study guide written in general terms (no vendor documents are reproduced). **Verify every tool name and option against your SDK's own
documentation**: the stage names below are the common shape of a CVflow-style toolchain, and `amba/onnx_to_flexibin/onnx_to_flexibin.sh` was
**never run** in this project (no SDK available). Treat both as a map, not a certificate.

![](figures/fig12_onnx_to_flexibin.png)

## 1. The conversion in one picture

An accelerator toolchain turns a framework graph into a **binary the chip can schedule**. The usual stages:

| Stage | Input -> output | What it does | Typical failure |
|---|---|---|---|
| (Optional) prepare | trained model -> exportable model | Pruning, quantisation-aware training, export to ONNX with static shapes | Dynamic axes, fused ops the toolchain cannot parse |
| Parse | `.onnx` -> internal graph | Reads operators and weights (frameworks other than ONNX have their own parsers) | Unsupported operator, dynamic shape |
| Optimise / graph surgery (optional) | graph -> edited graph | Layer optimiser fuses/rewrites layers; you can fix input dims, replace/remove ops, cut sub-graphs | Wrong tensor names, dims in the wrong layout |
| Dynamic range analysis (quantisation) | graph + calibration data -> per-layer number formats | Chooses fixed-point or fp16 per layer | Accuracy drop, NaN/Inf in fp16 |
| Compile | graph -> hardware program | Generates vector-engine code, then the vector-processor compiler schedules it | Out of memory, layer not supported on the engine |
| Package (FlexiDAG) | program -> `.flexibin` (+ io description) | Wraps tasks, buffers, priorities, metadata into a DAG binary | Buffer size / tensor-order mismatch with the host code |
| Host application | C/C++/Python on the ARM cores | Built separately with the CPU toolchain; loads the flexibin and feeds buffers | Wrong path, wrong dtype at the buffer |
| Check | simulator, then board | Run the same inputs through the toolchain simulator before the board | Simulator and board disagree: buffer layout, framework folder |

If post-training quantisation loses too much accuracy, **quantisation-aware training** (train with simulated low precision, then export) is the usual next step; it is a model-side change, not a toolchain option.

The result is **one static graph per flexibin**: every shape is fixed at conversion time. That single fact drives most VLM-specific work (section 5).

## 2. Makefile basics you actually need

Many vendor flows are driven by `make` with a **configuration-only file** that sets variables and then includes the vendor's rules.

```make
# config.mk  (configuration only: variables, no rules)
NETWORK    = my_net                       # a plain variable
QUANT_OPT  = act-fp16,coeff-fp16          # option strings are just text to make
include rules.mk                          # the toolchain's rules file reads the variables above
```

| Concept | Syntax | Meaning / gotcha |
|---|---|---|
| Variable | `A = x` | Recursive: expanded when used. `A := x` expands now; `A ?= x` sets only if unset |
| Trailing spaces | `A = x   ` | The spaces become part of the value. A classic source of "file not found" |
| Target | `name: prerequisites` + tab-indented recipe | **Recipe lines must start with a TAB**, not spaces |
| Timestamps | automatic | `make` rebuilds a target only if a prerequisite is newer: incremental builds, but stale outputs if timestamps lie |
| Include | `include file` | Splits configuration from rules; a missing include is an error |
| Multi-line macro | `define NAME` ... `endef` | Used for callbacks (pre/post-processing hooks) |
| Dollar signs | `$$x` | A literal `$` in a recipe; `$(VAR)` expands a make variable |
| Useful flags | `-C dir` (change dir), `-f file` (use this makefile), `-j N` (parallel), `-n` (print, do not run), `-B` (force rebuild), `VAR=value` on the command line (overrides the file) | `make -n` is the safest first run |
| Discover targets | `make help` / `make -pn` | Many SDKs print their targets with `help` |

Debugging recipe: `make -n <target>` to see commands; add `V=1` or the SDK's verbose flag; read the **first** error, not the last.

## 3. What a per-network configuration usually contains

Group the variables by purpose (names differ by SDK; the ideas do not):

1. **Identity:** toolchain path, network name (length-limited, becomes the flexibin component name), parser type (ONNX), model file.
2. **Graph edits:** a switch + options + input tensor names + fixed dimensions + output names (graph surgery).
3. **Quantisation:** analysis version/mode, per-activation and per-coefficient format forcing (fixed-point 8/16-bit or fp16), optional calibration data folder, optional per-layer precision override file to pin chosen layers to a precision, GPU use.
4. **Compiler options:** extra flags for the vector-engine compiler.
5. **Runtime packaging:** framework folder (chip + OS specific), API version, DAG type (raw-buffer "plain" mode vs camera-pipeline modes), batch size, output as fp32, output header on/off, task priority/deadline, metadata blob, optional obfuscation password.
6. **Test settings:** input/output layer names and files for the simulator or board check.

Rules of thumb: keep all of these in **one generated file per model** (the script does), commit the generated file next to the flexibin, and never hand-edit it.

## 4. Conversion techniques that save days

- **Convert the smallest model first** (embedding) to validate the toolchain, paths and licences, then the vision encoder, then the decoder.
- **Static-shape check before the toolchain** (the script prints every ONNX input shape and fails on dynamic dims). Fix in the export, not downstream.
- **Simplify the graph** (constant folding, shape-op removal) before parsing; many "unsupported op" errors are really shape arithmetic that folds away.
- **Name your tensors** at export (`input_ids`, `pixel_values`, `past_key_values.N.key`...); graph surgery and the host code both depend on names and on **order**.
- **Calibrate with real data:** vision encoder with a few hundred representative images; the decoder with activations recorded from real prompts. Random data gives confident but wrong ranges.
- **Validate numerically at each stage:** ONNX Runtime output vs simulator output vs board output on the same inputs (section 6).
- **Keep every intermediate** (surgery output, quantisation report, compile log) in the work folder; they are your evidence when accuracy drops.

## 5. Large VLMs: what is different

A VLM = vision encoder + language model. Three problems appear that a small CNN never has.

### 5.1 Split the model into separately compiled graphs

| Graph | Why separate | Runs |
|---|---|---|
| Vision encoder | Image-sized input, runs once per image (a ViT in SmolVLM) | 1 per image |
| Token embedding | A big lookup table; tiny compute | 1 per token (or on the CPU) |
| Decoder (merged) | Transformer with a KV cache | 1 per token |

### 5.2 The decoder must be static: one token per run + a fixed KV window

A text decoder normally grows its cache each step (dynamic shapes). An accelerator compiles **one** shape. The standard answer:

- Input is **one token** (`[1,1,hidden]`), position `[1,1]`.
- The KV cache is a **fixed window** of `max_past` slots per layer/key/value: `[1, kv_heads, max_past, head_dim]`.
- An **attention mask** of length `max_past + 1` hides unused slots; the window is left-padded and slides one slot per token.
- The graph returns `present.*`; the host copies it back as the next step's `past_key_values.*`.

Sizing (SmolVLM-256M): 30 layers x 2 (key, value) x 3 kv-heads x 256 slots x 64 dims x 4 bytes = **about 11.8 MB** of KV cache (fp32), and the
same again for the `present.*` outputs when the graph returns the full cache (257 slots); logits 49,280 x 4 B = 197 KB; vision input
3x512x512x4 B = 3.1 MB. Choose `max_past` >= prompt length + longest answer (prompt is 82 tokens here, so 256 leaves room for about 170 new tokens).

Export recipe: fix batch to 1, remove dynamic axes, export one decode step (not the loop), precompute rotary tables or make them inputs,
express the mask as a plain input tensor, avoid `If`/`Loop` ops, then simplify.

### 5.2b Static dimensions are necessary, not sufficient (a measured pitfall)

It is tempting to take the optimised decoder you already run in ONNX Runtime and just declare fixed dimensions on its inputs. I tried this
**in memory** on the shipped 4-bit decoder of this project. Two findings:

1. The standard helper (`onnx.tools.update_model_dims`) **fails**: it runs the ONNX checker, which rejects runtime-specific operators
   (the optimised graph uses ONNX Runtime contrib operators). Edit the dims directly, or do the shape fixing on the clean fp32 export before any optimisation or quantisation.
2. Editing the dims directly gives a graph that **runs but computes something different** once the cache is a zero-padded window
   (random inputs, 5 valid tokens in a 256-slot window): max absolute logit difference **23.5** and a **different argmax**, versus the dynamic run.
   Reason (to confirm on your graph): fused attention operators derive the valid length from the mask and expect a compact cache, so
   padded slots are not reliably ignored.

Therefore: **re-export the decoder with attention that applies an explicit additive mask over the fixed window** (plain matmul + mask + softmax,
no fused variable-length attention), and prove equivalence with a parity test before spending time on the toolchain:

```python
# parity: dynamic reference vs static window (n valid tokens in a W-slot, left-padded window)
dyn_out = dyn.run(None, {"inputs_embeds": emb, "attention_mask": np.ones((1, n + 1), np.int64),
                         "position_ids": [[n]], **past})                       # past: [1, kv, n, hd] per tensor
window  = {k: np.concatenate([np.zeros((1, KV, W - n, HD), np.float32), v], axis=2) for k, v in past.items()}
mask    = np.zeros((1, W + 1), np.int64); mask[:, W - n:] = 1                 # n past slots + the current token
sta_out = sta.run(None, {"inputs_embeds": emb, "attention_mask": mask, "position_ids": [[n]], **window})
assert np.abs(dyn_out[0] - sta_out[0]).max() < tol and dyn_out[0].argmax() == sta_out[0].argmax()   # logits
assert np.abs(sta_out[1][:, :, -(n + 1):, :] - dyn_out[1]).max() < tol                              # present tail
```

Run it for several `n` (0, 1, 5, 80, 200) and several random seeds. The project's host simulator avoids the problem differently: it slices the
window down to the valid tokens before calling the dynamic graph, which is correct for testing control flow but is **not** what the board executes.

### 5.3 Precision: be careful with decoders

Convolutional layers (patch embedding, CNN backbones) often survive 8-bit fixed point; **transformer blocks, in the vision encoder and in the decoder, are more sensitive**
(outlier activations), and the decoder also has a large vocabulary projection.
Start with fp16 for activations and weights (safe baseline), measure, then try mixed precision on the largest layers only. Signs of trouble:
repeated tokens, early stop tokens, NaN/Inf in fp16 (overflow in attention scores or the final norm), cosine similarity of logits vs ONNX below about 0.99.
Use a per-layer precision override file to keep sensitive layers in higher precision.

### 5.4 Where the time goes and what to optimise

| Cost | Why | Option (trade-off) |
|---|---|---|
| Prefill = one run per prompt token (82 here) | The graph accepts 1 token | Compile a second **chunked prefill** graph (e.g. 16 tokens); more graphs to maintain |
| Embedding runs | One accelerator run per token | Keep the embedding table on the **CPU** (a gather) and send vectors; costs host RAM (about 57 MB at fp16 for 49,280 x 576) |
| LM head (hidden -> 49k logits) | Largest matmul per step | Greedy argmax on the host; optionally top-k on device |
| KV window copy | `present` -> `past` after each token | Ping-pong buffers or in-place update if the SDK allows |
| Vision encoder | Fixed 512x512 input | Smaller input resolution (re-train/re-export) if quality allows |

### 5.5 Memory and buffers

Add up: weights (per precision) + activations + KV window + input/output buffers + each flexibin's own allocation. Large VLMs often fail
at **allocation**, not at compile. Reduce: lower `max_past`, quantise weights, drop unused outputs (only what the host reads), share buffers between graphs that never overlap.

### 5.6 Interface contract with the host (the part that breaks quietly)

Tensor **order**, **dtype** and **shape** in the flexibin must match the host code and config: ids (int64/int32/uint16), mask (int64/int8), position
(int8 only valid up to 127!), pixel mask (bool), outputs fp32 (if the output-fp32 switch is on). Read the io/shape description the toolchain
writes next to the flexibin and diff it against `amba_config.yaml` before the first run.

## 6. Validation ladder

1. **Graph level:** ONNX Runtime on fixed inputs = reference outputs (save them).
2. **Simulator level:** the toolchain's simulator on the same inputs: cosine similarity and max-abs-diff per output tensor.
3. **Token level:** run 20-50 prompts end to end; compare generated tokens (greedy) to the ONNX pipeline: exact-match rate and first-divergence position.
4. **Board level:** same prompts on hardware; also latency per graph, peak memory, stability over 1000 requests.
5. **Regression:** keep the prompts, expected text and thresholds in the repo; re-run after every re-conversion.

## 7. Troubleshooting table

| Symptom | Likely cause | Fix |
|---|---|---|
| "unsupported operator" | Op not on the engine, or shape arithmetic not folded | Simplify/fold; replace the op with supported ones; custom node if the SDK offers one |
| "dynamic dimension" / shape errors | Export kept dynamic axes | Fix at export; or graph-surgery input dims |
| Output is garbage but runs | Tensor order/dtype mismatch with the host | Diff io description vs config; check mask/position dtypes |
| Accuracy drop | Over-aggressive quantisation, bad calibration data | fp16 baseline; real calibration; pin sensitive layers |
| NaN / Inf | fp16 overflow | Higher precision for norms/attention; clamp; rescale |
| Repeats the same token | Wrong mask/position or KV slide direction | Test the control flow on the simulator (fake flexibin tests in `amba/tests`) |
| Allocation failure | Weights + KV + buffers too large | Lower `max_past`, quantise, trim outputs |
| Works but the text is wrong after "fixing dims" | Fused attention ignores the padded window (section 5.2b) | Re-export with explicit additive-mask attention; run the parity test |
| Name too long / rejected | Network name length limit | Shorten (the script checks a length limit) |
| Build "up to date" but stale | Timestamp problems | `make -B` or clean the work folder (`--clean`) |
| Works on the simulator, not on the board | Buffer layout/alignment, wrong framework folder or API version | Check the framework folder for the chip + OS and the API version |

## 8. Using the converter script

```bash
export ADK_PATH=...   FWK_DIR=...   CVAPI_VER=...   ONNX_DIR=...
./onnx_to_flexibin.sh --dry-run          # prints every command, runs nothing
./onnx_to_flexibin.sh --list-targets     # the SDK's make targets
./onnx_to_flexibin.sh --only embed       # smallest first
./onnx_to_flexibin.sh                    # all three, then sha256 manifest
```

Everything site-specific is an environment variable at the top of the script (paths, quantisation options, per-model calibration folders,
graph-surgery options, make targets). Requirements: **bash 4 or newer** (associative arrays), GNU `find`, `make`. A `--dry-run` prints every
command and writes **nothing** to disk; real runs write to `./flexibin_out` and `./flexibin_work` in the current directory (override with `OUT_DIR` / `WORK_DIR`).
The make targets used by default are an **assumption**; confirm with `--list-targets`. The script has **never been run or tested** here (no SDK).

## 8b. Verify and profile on the board (general workflow)

1. **Build output = a run folder.** Besides the `.flexibin`, the toolchain writes a JSON description (tensor names, shapes, dtypes, task split). Keep it with the binary: it is the contract with the host code.
2. **Move it to the board.** Either over the network (`scp`, which `--push` does) or by copying the run folder to removable storage (SD card) that the board mounts. Run the toolchain's test application there, then copy the result files back to the build machine and compare with the ONNX reference.
3. **Profile.** Most toolchains offer a profiling build: run it on the board, copy the profile output back, and open the per-layer report (usually a spreadsheet): time per layer, engine utilisation, DRAM traffic. Look for the few layers that dominate before optimising anything else (likely candidates for a VLM decoder: the final vocabulary projection and the attention blocks; confirm with your own report).
4. **Compare predicted vs measured.** A large gap usually means DRAM-bound layers or unnecessary buffer copies, not too little compute.

### Streaming, partial buffers and why decode is memory-bound (general NPU concepts)

Many vision accelerators use a **streaming architecture**: instead of writing every layer's full output to DRAM and reading it back, the compiler
splits big tensors into tiles ("**partial buffers**") that live in small **on-chip memory**, and runs several consecutive layers tile by tile.
A **full vector** is the whole tensor (an entire image or activation) in DRAM. The goal is to minimise DRAM traffic, because DRAM bandwidth and
energy, not arithmetic, usually limit performance. Partial buffers are managed by the compiler; they are **not** something the host addresses.

What this means for a VLM:

- **Layer fusion is not guaranteed.** Operators the streaming engines cannot tile (some reductions, large transposes, unsupported ops that fall back to a general engine or the CPU) break the chain and force a DRAM round trip. Op choice and graph shape change speed, not just correctness.
- **Decode is DRAM-bound.** For every generated token the weights of all layers and the whole KV window are read from DRAM while the arithmetic per byte is tiny. Smaller weights (lower precision), a smaller `max_past` and fewer outputs directly raise tokens per second.
- **Prefill one token at a time repeats that cost** 82 times for an 82-token prompt; a chunked prefill graph amortises the weight reads over several tokens.
- **Host-side copies cost DRAM traffic too** (the KV `present` to `past` copy each step). Use ping-pong buffers or an in-place update if your SDK exposes host buffers that allow it, and profile before optimising.

Confirm buffer types, tiling limits and alignment rules in your SDK documentation.

## 9. Checklist before the first real conversion

- [ ] ONNX inputs are static; names and order written down
- [ ] Decoder re-exported with explicit masked attention; parity test (section 5.2b) passes for several `n`
- [ ] Reference outputs saved from ONNX Runtime for 20+ prompts/images
- [ ] Calibration data prepared (vision) and recorded activations (decoder), or fp16 for everything
- [ ] Framework folder and API version match the chip and OS
- [ ] `--dry-run` reviewed; `--only embed` converted and loaded on the board first
- [ ] io description diffed against `amba_config.yaml`
- [ ] Token-level parity and latency/memory numbers recorded
