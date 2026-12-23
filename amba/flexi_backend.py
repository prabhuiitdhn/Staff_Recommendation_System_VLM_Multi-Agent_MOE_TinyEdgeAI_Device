"""Flexibin runtimes behind ONE interface.

FlexiModule is the Python view of what the C++ wrapper does with a flexidag object (`AmbaFlexi`):
    init(...)        -> AmbaFlexiInit(&cfg)                  loads the flexibin, allocates input/output CMA buffers
    input_buf(i)     -> AmbaFlexiGetNnInputBufInfo(0, i)     writable buffer of input tensor i
    output_buf(i)    -> AmbaFlexiGetNnOutputBufInfo(0, i)    readable buffer of output tensor i (valid until next run)
    run()            -> AmbaFlexiRun(FD_TGR_MODE_BLOCK)      blocking inference

Backends
    AmbaSdkModule : real board. Wraps the SDK's Python binding (module / class / method names come from amba_config.yaml).
                    ASSUMED binding - not verified against your SDK; adjust the names in the config.
    OnnxSimModule : host simulator. Same graphs through ONNX Runtime, emulating the static flexibin contract.
"""
from __future__ import annotations

import ctypes
import importlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List

import numpy as np

from .amba_config import AmbaConfig, SdkCfg, TensorSpec, prepare_sdk_environment


class FlexiModule(ABC):
    def __init__(self, in_specs: List[TensorSpec], out_specs: List[TensorSpec]):
        self.in_specs, self.out_specs = in_specs, out_specs

    @abstractmethod
    def init(self, flexibin_path: str, comp_name: str, batch: int = 1, alloc_input: bool = True) -> int: ...

    @abstractmethod
    def input_buf(self, idx: int) -> np.ndarray: ...

    @abstractmethod
    def output_buf(self, idx: int) -> np.ndarray: ...

    @abstractmethod
    def run(self) -> int: ...


# ---------------------------------------------------------------------------------------------- real board
def _view(raw, spec: TensorSpec) -> np.ndarray:
    """Typed numpy view over a CMA buffer. Accepts what a Python binding usually hands out for `pBuffer`:
    a numpy array, a buffer-protocol object (memoryview/bytearray), a ctypes pointer, or a plain integer address."""
    dt, shape, n = np.dtype(spec.dtype), spec.shape, int(np.prod(spec.shape))
    if isinstance(raw, np.ndarray):
        return raw.reshape(-1).view(dt)[:n].reshape(shape)
    if isinstance(raw, int):                                   # raw physical/virtual address exposed by the SDK
        buf = (ctypes.c_char * (n * dt.itemsize)).from_address(raw)
        return np.frombuffer(buf, dtype=dt, count=n).reshape(shape)
    try:                                                       # memoryview / bytearray / any buffer-protocol object
        return np.frombuffer(raw, dtype=dt, count=n).reshape(shape)
    except (TypeError, ValueError):
        addr = ctypes.cast(raw, ctypes.c_void_p).value        # ctypes pointer
        buf = (ctypes.c_char * (n * dt.itemsize)).from_address(addr)
        return np.frombuffer(buf, dtype=dt, count=n).reshape(shape)


class AmbaSdkModule(FlexiModule):
    def __init__(self, sdk: SdkCfg, in_specs, out_specs):
        super().__init__(in_specs, out_specs)
        prepare_sdk_environment(sdk.path)
        try:
            self._mod = importlib.import_module(sdk.python_module)
        except ImportError as e:
            raise ImportError(
                f"Cannot import the Amba SDK module '{sdk.python_module}'. Set sdk.path / sdk.python_module in amba_config.yaml "
                f"(or env AMBA_SDK_PATH), or use backend: onnx_sim to test off-board. ({e})") from e
        self.sdk = sdk
        self._obj = getattr(self._mod, sdk.class_name)()
        self._cfg = getattr(self._mod, sdk.cfg_class_name)()
        self._in: Dict[int, np.ndarray] = {}
        self._out: Dict[int, np.ndarray] = {}
        self._trigger = self._resolve_trigger()

    def _resolve_trigger(self):
        enum = getattr(self._mod, self.sdk.trigger_enum, None) if self.sdk.trigger_enum else None
        holder = enum if enum is not None else self._mod
        if not hasattr(holder, self.sdk.trigger_block):
            raise AttributeError(f"trigger constant '{self.sdk.trigger_block}' not found on {holder}; fix sdk.trigger_* in the config")
        return getattr(holder, self.sdk.trigger_block)

    def init(self, flexibin_path, comp_name, batch=1, alloc_input=True) -> int:
        f = self.sdk.cfg_fields
        setattr(self._cfg, f["batch"], batch)
        setattr(self._cfg, f["alloc_input"], alloc_input)       # inputs are copied into flexidag-owned CMA buffers
        setattr(self._cfg, f["flexibin_path"], flexibin_path)
        setattr(self._cfg, f["comp_name"], comp_name)
        return int(getattr(self._obj, self.sdk.methods["init"])(self._cfg))

    def input_buf(self, idx: int) -> np.ndarray:
        if idx not in self._in:                                  # buffers do not move: build the view once
            info = getattr(self._obj, self.sdk.methods["get_input"])(0, idx)
            self._in[idx] = _view(getattr(info, self.sdk.buffer_attr), self.in_specs[idx])
        return self._in[idx]

    def output_buf(self, idx: int) -> np.ndarray:
        if idx not in self._out:
            info = getattr(self._obj, self.sdk.methods["get_output"])(0, idx)
            self._out[idx] = _view(getattr(info, self.sdk.buffer_attr), self.out_specs[idx])
        return self._out[idx]

    def run(self) -> int:
        return int(getattr(self._obj, self.sdk.methods["run"])(self._trigger))


# ---------------------------------------------------------------------------------------------- host simulator
class OnnxSimModule(FlexiModule):
    """Allocates plain numpy buffers per spec (stand-ins for CMA buffers) and runs the matching ONNX graph on run()."""
    kind = "base"

    def __init__(self, cfg: AmbaConfig, in_specs, out_specs, onnx_path: Path):
        super().__init__(in_specs, out_specs)
        from travel_reco.runtime.ort_session import OrtSession      # the same thin ORT wrapper the rest of the project uses
        self.cfg, self.onnx_path = cfg, Path(onnx_path)
        self.sess = OrtSession(self.onnx_path, intra_threads=int(cfg.sim.get("intra_threads", 0)))
        self._in = [np.zeros(s.shape, dtype=s.dtype) for s in in_specs]
        self._out = [np.zeros(s.shape, dtype=s.dtype) for s in out_specs]

    def init(self, flexibin_path, comp_name, batch=1, alloc_input=True) -> int:
        return 0                                                   # nothing to load: the ONNX session is already built

    def input_buf(self, idx: int) -> np.ndarray:
        return self._in[idx]

    def output_buf(self, idx: int) -> np.ndarray:
        return self._out[idx]


class VisionSim(OnnxSimModule):
    kind = "vision"

    def run(self) -> int:
        feats = self.sess.run({"pixel_values": self._in[0], "pixel_attention_mask": self._in[1].astype(np.bool_)})[0]
        self._out[0][...] = feats.reshape(self._out[0].shape)
        return 0


class EmbedSim(OnnxSimModule):
    kind = "embed"

    def run(self) -> int:
        emb = self.sess.run({"input_ids": self._in[0].astype(np.int64)})[0]
        self._out[0][...] = emb.reshape(self._out[0].shape)
        return 0


class DecoderSim(OnnxSimModule):
    """Emulates the STATIC flexibin decoder (1 token / run, fixed left-padded KV window) with the dynamic ONNX decoder.

    The number of cached tokens is recovered from the attention mask (valid slots = pastLen + 1) and exactly those
    slots are fed as the past; present.* is returned left-padded in the full-cache layout, as the real graph does.
    """
    kind = "decoder"

    def __init__(self, cfg, in_specs, out_specs, onnx_path):
        super().__init__(cfg, in_specs, out_specs, onnx_path)
        t, m = cfg.tensors["decoder"], cfg.model
        self.t, self.m = t, m
        names = set(self.sess.input_names)
        for layer in range(m.layers):                               # fail early if the graph and the config disagree
            for kind in ("key", "value"):
                if f"past_key_values.{layer}.{kind}" not in names:
                    raise ValueError(f"decoder ONNX has no input past_key_values.{layer}.{kind}; check model.layers / paths")

    def run(self) -> int:
        t, m = self.t, self.m
        mask = self._in[t["in_mask"]]
        past_len = int(mask.sum()) - 1                               # valid slots minus the current token
        feeds = {"inputs_embeds": self._in[t["in_embeds"]],
                 "attention_mask": np.ones((1, past_len + 1), dtype=np.int64),
                 "position_ids": self._in[t["in_pos"]].astype(np.int64)}
        for layer in range(m.layers):
            for k, kind in enumerate(("key", "value")):
                win = self._in[t["in_past_base"] + 2 * layer + k]
                feeds[f"past_key_values.{layer}.{kind}"] = np.ascontiguousarray(
                    win[:, :, m.max_past - past_len:, :] if past_len else win[:, :, :0, :])
        res = dict(zip(self.sess.output_names, self.sess.run(feeds)))
        self._out[t["out_logits"]][...] = res["logits"].reshape(self._out[t["out_logits"]].shape)
        for layer in range(m.layers):
            for k, kind in enumerate(("key", "value")):
                present = res[f"present.{layer}.{kind}"]             # [1,kv,pastLen+1,hd]
                dst = self._out[t["out_present_base"] + 2 * layer + k]
                if m.present_is_full_cache:
                    dst[...] = 0
                    dst[:, :, dst.shape[2] - present.shape[2]:, :] = present
                else:
                    dst[...] = present[:, :, -1:, :]
        return 0


def make_module(kind: str, cfg: AmbaConfig) -> FlexiModule:
    """Factory used by the wrapper: kind in {vision, embed, decoder}."""
    in_specs, out_specs = {"vision": cfg.vision_specs, "embed": cfg.embed_specs, "decoder": cfg.decoder_specs}[kind]()
    if cfg.backend == "amba_sdk":
        return AmbaSdkModule(cfg.sdk, in_specs, out_specs)
    if cfg.backend == "onnx_sim":
        sim = cfg.sim
        stem = {"vision": ("vision_encoder", sim.get("vision_variant", "")),
                "embed": ("embed_tokens", sim.get("embed_variant", "_int8")),
                "decoder": ("decoder_model_merged", sim.get("decoder_variant", "_q4"))}[kind]
        path = Path(sim["model_dir"]) / "onnx" / f"{stem[0]}{stem[1]}.onnx"
        cls = {"vision": VisionSim, "embed": EmbedSim, "decoder": DecoderSim}[kind]
        return cls(cfg, in_specs, out_specs, path)
    raise ValueError(f"unknown backend '{cfg.backend}' (use amba_sdk or onnx_sim)")
