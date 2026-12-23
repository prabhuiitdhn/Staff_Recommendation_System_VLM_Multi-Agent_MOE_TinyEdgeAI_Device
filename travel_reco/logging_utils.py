"""Logging helpers: human-readable run log + JSONL trace of every agent span."""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

_FMT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"


def setup_logging(log_dir: str | Path, name: str = "run", level: int = logging.INFO) -> Path:
    """Log to console and to <log_dir>/<name>.log (overwritten each run so logs stay readable)."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    path = Path(log_dir) / f"{name}.log"
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter(_FMT))
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter(_FMT))
    root.addHandler(fh)
    root.addHandler(sh)
    return path


@dataclass
class Trace:
    """Per-request trace: ordered spans with latency plus the prompts each agent sent."""
    spans: List[Dict[str, Any]] = field(default_factory=list)
    prompts: List[Dict[str, Any]] = field(default_factory=list)

    @contextmanager
    def span(self, name: str, **info: Any):
        t0 = time.perf_counter()
        rec: Dict[str, Any] = {"stage": name, **info}
        try:
            yield rec
        finally:
            rec["ms"] = round((time.perf_counter() - t0) * 1000, 3)
            self.spans.append(rec)

    def add_prompt(self, agent: str, system: str, user: str, output: str) -> None:
        self.prompts.append({"agent": agent, "system": system, "user": user, "output": output,
                             "approx_tokens": approx_tokens(system) + approx_tokens(user)})

    def stage_ms(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for s in self.spans:
            out[s["stage"]] = out.get(s["stage"], 0.0) + s["ms"]
        return out

    def dump_jsonl(self, path: str | Path, request_id: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"request_id": request_id, "spans": self.spans, "prompts": self.prompts},
                                ensure_ascii=False, default=str) + "\n")


def approx_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) used for prompt-budget tracking."""
    return max(1, len(text) // 4)
