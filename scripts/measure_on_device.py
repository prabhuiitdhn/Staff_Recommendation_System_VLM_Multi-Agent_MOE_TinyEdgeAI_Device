"""Measure on-device cost of the real vision stack: model sizes, load time, per-step latency and peak memory.

Run on a quiet machine:  python scripts/measure_on_device.py   -> outputs/on_device_profile.json
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import statistics
import sys
import time
import warnings
from ctypes import wintypes
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from travel_reco.config import load_settings  # noqa: E402
from travel_reco.vlm.detector import YoloxOnnxDetector  # noqa: E402
from travel_reco.vlm.smolvlm_onnx import CAPTION_Q, PLACE_Q, THEME_Q, SmolVlmOnnx  # noqa: E402


def rss_mb() -> float:
    """Working-set memory of this process in MB (Windows: psapi; elsewhere: /proc)."""
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    return int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1024


def mb(p: Path) -> float:
    return round(p.stat().st_size / 2**20, 1)


def main() -> None:
    s = load_settings()
    models = Path(s.vlm.models_dir)
    vdir = models / s.vlm.vlm_dir / "onnx"
    files = {"yolox_tiny.onnx": models / s.vlm.detector_file,
             f"vision_encoder{s.vlm.vision_variant}.onnx": vdir / f"vision_encoder{s.vlm.vision_variant}.onnx",
             f"embed_tokens{s.vlm.embed_variant}.onnx": vdir / f"embed_tokens{s.vlm.embed_variant}.onnx",
             f"decoder_model_merged{s.vlm.decoder_variant}.onnx": vdir / f"decoder_model_merged{s.vlm.decoder_variant}.onnx"}
    sizes = {k: mb(v) for k, v in files.items()}
    imgs = sorted(glob.glob(str(ROOT / "data" / "input_image_reference" / "*")))
    base = rss_mb()

    t = time.perf_counter()
    det = YoloxOnnxDetector(files["yolox_tiny.onnx"], s.vlm.detector_conf)
    t_det_load = time.perf_counter() - t
    t = time.perf_counter()
    vlm = SmolVlmOnnx(models / s.vlm.vlm_dir, s.vlm.vision_variant, s.vlm.embed_variant, s.vlm.decoder_variant)
    t_vlm_load = time.perf_counter() - t
    after_load = rss_mb()

    det_ms, cap_ms, place_ms, theme_ms = [], [], [], []
    for _ in range(3):                       # 3 passes over the photos; first pass includes warm-up
        for p in imgs:
            t = time.perf_counter(); det.detect(p); det_ms.append((time.perf_counter() - t) * 1000)
            im = Image.open(p)
            vlm._feat_cache = None
            for q, n, bucket in ((CAPTION_Q, 40, cap_ms), (PLACE_Q, 8, place_ms), (THEME_Q, 4, theme_ms)):
                t = time.perf_counter(); vlm.ask(im, q, n); bucket.append((time.perf_counter() - t) * 1000)
    peak = rss_mb()

    def med(x):
        return round(statistics.median(x), 1)

    out = {"model_files_mb": sizes, "model_total_mb": round(sum(sizes.values()), 1),
           "load_s": {"yolox": round(t_det_load, 2), "smolvlm": round(t_vlm_load, 2)},
           "process_mb": {"before_models": round(base), "after_load": round(after_load), "peak": round(peak)},
           "median_ms_per_photo": {"yolox_detect": med(det_ms), "vlm_caption_40tok": med(cap_ms),
                                   "vlm_place_8tok": med(place_ms), "vlm_theme_4tok": med(theme_ms)},
           "photos": len(imgs), "cpu_threads": os.cpu_count(),
           "note": "CPU only, ONNX Runtime, fp32 vision encoder + int8 embeddings + q4 decoder; desktop CPU, not a phone."}
    out["median_ms_full_photo_analysis"] = round(out["median_ms_per_photo"]["yolox_detect"] + out["median_ms_per_photo"]["vlm_caption_40tok"]
                                                  + out["median_ms_per_photo"]["vlm_place_8tok"] + out["median_ms_per_photo"]["vlm_theme_4tok"], 1)
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "on_device_profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
