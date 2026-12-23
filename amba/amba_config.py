"""Config loader (Python port of vlm_amba_cfg.h) + the tensor-spec table derived from it."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "amba_config.yaml"

_DT = {"int64": np.int64, "int32": np.int32, "int8": np.int8, "uint16": np.uint16}


@dataclass
class SdkCfg:
    path: str = ""
    python_module: str = "amba_flexidag"
    class_name: str = "AmbaFlexi"
    cfg_class_name: str = "AmbaFlexiCfg"
    cfg_fields: Dict[str, str] = field(default_factory=lambda: {
        "batch": "batchSize_requested", "alloc_input": "alloc_input", "flexibin_path": "flexibin_path", "comp_name": "comp_name"})
    methods: Dict[str, str] = field(default_factory=lambda: {
        "init": "AmbaFlexiInit", "run": "AmbaFlexiRun", "get_input": "AmbaFlexiGetNnInputBufInfo",
        "get_output": "AmbaFlexiGetNnOutputBufInfo"})
    buffer_attr: str = "pBuffer"
    trigger_block: str = "FD_TGR_MODE_BLOCK"
    trigger_enum: str = "flexidag_trigger_type_t"


@dataclass
class ModelGeometry:
    image_size: int = 512
    image_tokens: int = 64
    hidden: int = 576
    vocab: int = 49280
    layers: int = 30
    kv_heads: int = 3
    head_dim: int = 64
    max_past: int = 256
    present_is_full_cache: bool = True
    image_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_token_text: str = "<image>"
    stop_token_text: str = "<end_of_utterance>"


@dataclass
class TensorSpec:
    name: str
    dtype: Any
    shape: Tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize


@dataclass
class AmbaConfig:
    backend: str = "onnx_sim"
    sdk: SdkCfg = field(default_factory=SdkCfg)
    paths: Dict[str, str] = field(default_factory=dict)
    sim: Dict[str, Any] = field(default_factory=dict)
    model: ModelGeometry = field(default_factory=ModelGeometry)
    dtypes: Dict[str, Any] = field(default_factory=lambda: {"token_id": np.int64, "mask": np.int64, "position": np.int64})
    tensors: Dict[str, Dict[str, int]] = field(default_factory=dict)
    decision: Dict[str, Any] = field(default_factory=dict)

    # -- tensor specs (what each flexibin buffer must look like) ---------------------------------
    def vision_specs(self) -> Tuple[List[TensorSpec], List[TensorSpec]]:
        m = self.model
        ins = [TensorSpec("pixel_values", np.float32, (1, 1, 3, m.image_size, m.image_size)),
               TensorSpec("pixel_attention_mask", np.bool_, (1, 1, m.image_size, m.image_size))]
        outs = [TensorSpec("image_features", np.float32, (1, m.image_tokens, m.hidden))]
        return _ordered(ins, self.tensors["vision"], ("in_pixels", "in_pixel_mask")), outs

    def embed_specs(self) -> Tuple[List[TensorSpec], List[TensorSpec]]:
        return [TensorSpec("input_ids", self.dtypes["token_id"], (1, 1))], [TensorSpec("inputs_embeds", np.float32, (1, 1, self.model.hidden))]

    def decoder_specs(self) -> Tuple[List[TensorSpec], List[TensorSpec]]:
        m, t = self.model, self.tensors["decoder"]
        past = (1, m.kv_heads, m.max_past, m.head_dim)
        pres = (1, m.kv_heads, m.max_past + 1 if m.present_is_full_cache else 1, m.head_dim)
        ins: Dict[int, TensorSpec] = {t["in_embeds"]: TensorSpec("inputs_embeds", np.float32, (1, 1, m.hidden)),
                                      t["in_mask"]: TensorSpec("attention_mask", self.dtypes["mask"], (1, m.max_past + 1)),
                                      t["in_pos"]: TensorSpec("position_ids", self.dtypes["position"], (1, 1))}
        outs: Dict[int, TensorSpec] = {t["out_logits"]: TensorSpec("logits", np.float32, (1, 1, m.vocab))}
        for layer in range(m.layers):
            for k, kind in enumerate(("key", "value")):
                ins[t["in_past_base"] + 2 * layer + k] = TensorSpec(f"past_key_values.{layer}.{kind}", np.float32, past)
                outs[t["out_present_base"] + 2 * layer + k] = TensorSpec(f"present.{layer}.{kind}", np.float32, pres)
        return [ins[i] for i in sorted(ins)], [outs[i] for i in sorted(outs)]


def _ordered(specs: List[TensorSpec], order: Dict[str, int], keys) -> List[TensorSpec]:
    slots = {order[k]: s for k, s in zip(keys, specs)}
    return [slots[i] for i in sorted(slots)]


def load_config(path: str | Path | None = None) -> AmbaConfig:
    """YAML -> AmbaConfig, then env overrides: AMBA_BACKEND, AMBA_SDK_PATH, VLM_FLEXIBIN_*, VLM_TOKENIZER_JSON, AMBA_SIM_MODEL_DIR."""
    raw = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    cfg = AmbaConfig(backend=raw.get("backend", "onnx_sim"), paths=dict(raw.get("paths", {})), sim=dict(raw.get("sim", {})),
                     tensors=raw["tensors"], decision=raw.get("decision", {}))
    for k, v in (raw.get("sdk") or {}).items():
        setattr(cfg.sdk, k, v)
    mdl = raw.get("model", {})
    for k, v in mdl.items():
        setattr(cfg.model, k, tuple(v) if k in ("image_mean", "image_std") else v)
    cfg.dtypes = {k: _DT[v] for k, v in (raw.get("dtypes") or {}).items()} or cfg.dtypes

    env = os.environ
    cfg.backend = env.get("AMBA_BACKEND", cfg.backend)
    cfg.sdk.path = env.get("AMBA_SDK_PATH", cfg.sdk.path)
    for key, var in (("vision_flexibin", "VLM_FLEXIBIN_VISION"), ("embed_flexibin", "VLM_FLEXIBIN_EMBED"),
                     ("decoder_flexibin", "VLM_FLEXIBIN_DECODER"), ("tokenizer_json", "VLM_TOKENIZER_JSON")):
        if env.get(var):
            cfg.paths[key] = env[var]          # env wins over the file, like EnvOr() in the C++ code
    if env.get("AMBA_SIM_MODEL_DIR"):
        cfg.sim["model_dir"] = env["AMBA_SIM_MODEL_DIR"]
    md = Path(str(cfg.sim.get("model_dir", "")))
    if md.parts and not md.is_absolute():
        cfg.sim["model_dir"] = str(HERE.parent / md)     # relative paths are relative to the repo root
    return cfg


def prepare_sdk_environment(sdk_path: str) -> None:
    """Make the installed SDK importable: prepend its folder to sys.path (+ LD_LIBRARY_PATH on Linux)."""
    if not sdk_path:
        return
    p = str(Path(sdk_path))
    if p not in sys.path:
        sys.path.insert(0, p)
    if os.name != "nt":
        ld = os.environ.get("LD_LIBRARY_PATH", "")
        if p not in ld.split(":"):
            os.environ["LD_LIBRARY_PATH"] = p + (":" + ld if ld else "")
