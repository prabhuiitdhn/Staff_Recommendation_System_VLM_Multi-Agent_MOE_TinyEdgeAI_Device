"""Thin ONNX Runtime session wrapper shared by the detector and the VLM (CPU by default, tiny-device friendly)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

_ORT_TO_NP = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
              "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(int8)": np.int8,
              "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_}


class OrtSession:
    def __init__(self, model_path: str | Path, providers: Sequence[str] = ("CPUExecutionProvider",),
                 intra_threads: int = 0):
        import onnxruntime as ort  # lazy import keeps the base install light
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: {path} (check vlm.models_dir in the config)")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        avail = ort.get_available_providers()
        use = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self._s = ort.InferenceSession(str(path), sess_options=opts, providers=use)
        self._in = {i.name: i for i in self._s.get_inputs()}
        self.input_names: List[str] = list(self._in)
        self.output_names: List[str] = [o.name for o in self._s.get_outputs()]

    def input_shape(self, name: str) -> list:
        return list(self._in[name].shape)

    def input_dtype(self, name: str):
        return _ORT_TO_NP.get(self._in[name].type, np.float32)

    def run(self, feeds: Dict[str, np.ndarray]) -> List[np.ndarray]:
        fixed = {}
        for k, v in feeds.items():
            want = self.input_dtype(k)
            fixed[k] = v.astype(want, copy=False) if v.dtype != want and np.issubdtype(v.dtype, np.floating) else v
        return self._s.run(None, fixed)
