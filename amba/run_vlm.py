"""Run the Amba pipeline from the command line.

  python -m amba.run_vlm --image photo.jpg --question "Which city is shown in this photo?" --backend onnx_sim
  python -m amba.run_vlm --image photo.jpg --backend amba_sdk --config amba/amba_config.yaml      (on the board)
  python -m amba.run_vlm --image photo.jpg --severity       # detector -> severity -> routed VLM call (latency-aware)

Use the Marigold interpreter (has onnxruntime, tokenizers, Pillow, numpy, PyYAML).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from amba.amba_config import load_config  # noqa: E402
from amba.vlm_amba_wrapper import VLMAmbaFwk  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", default="Which city or landmark is shown in this photo? Answer with the name only.")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", choices=["onnx_sim", "amba_sdk"], default=None)
    ap.add_argument("--severity", action="store_true", help="run the severity router (needs the YOLOX ONNX detector)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)-10s | %(message)s")

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    fwk = VLMAmbaFwk(cfg)
    rc = fwk.vlm_amba_init()
    if rc != 0:
        print(f"init failed rc={rc}")
        return rc
    img = Image.open(args.image).convert("RGB")

    if args.severity:
        from amba.decision_router import Detection, DecisionRouter
        from travel_reco.vlm.detector import YoloxOnnxDetector
        det = YoloxOnnxDetector(Path(os.environ.get("AMBA_SIM_DETECTOR", "D:/innovation/FDE_agenticVLM/models/detector/yolox_tiny.onnx")))
        tmp = Path(args.image)
        router = DecisionRouter(cfg, lambda _im: [Detection(d.label, d.score, d.box) for d in det.detect(tmp)], fwk)
        d = router.decide(img, args.question)
        print(json.dumps(d.__dict__, indent=2, default=str))
        return 0

    rc = fwk.vlm_amba_main(img, args.question, args.max_new_tokens)
    print(json.dumps({"rc": rc, "text": fwk.get_text(), "token_ids": fwk.get_token_ids()[:16],
                      "timings_ms": {k: round(v, 1) for k, v in fwk.timings.items()}}, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
