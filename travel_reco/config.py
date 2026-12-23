"""Typed settings loaded from YAML (+ env overrides). Every tunable lives here, none in the logic."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class LLMSettings:
    backend: str = "mock"                  # mock | ollama | openai
    model: str = "qwen2.5:3b"
    base_url: str = "http://localhost:11434"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.2
    timeout_s: float = 60.0
    max_retries: int = 1
    # Per-agent overrides, e.g. {"composer": {"backend": "ollama", "model": "llama3.1:8b"}}
    per_agent: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class VLMSettings:
    backend: str = "mock"                  # mock | smolvlm_onnx   (query-photo understanding)
    detector_backend: str = "mock"         # mock | yolox_onnx | none
    # Synthetic catalogue photos can only be understood by the mock analyzer. With real catalogue photos,
    # set catalogue_backend / catalogue_detector_backend to the same values as above.
    catalogue_backend: str = "mock"
    catalogue_detector_backend: str = "mock"
    models_dir: str = "models"             # contains detector/yolox_tiny.onnx and vlm/SmolVLM-256M-Instruct
    detector_file: str = "detector/yolox_tiny.onnx"
    vlm_dir: str = "vlm/SmolVLM-256M-Instruct"
    vision_variant: str = ""               # fp32 vision encoder (quantised ones are slower on CPU, measured)
    embed_variant: str = "_int8"
    decoder_variant: str = "_q4"
    detector_conf: float = 0.30
    intra_threads: int = 0
    allow_huggingface: bool = False        # False = strictly local model files, hub never contacted; True = may fetch missing files from huggingface.co
    detector_weight: float = 0.25          # share of the detector in the fused image vibe (VLM gets the rest)


@dataclass
class GateSettings:
    base_weights: Dict[str, float] = field(default_factory=lambda: {
        "interest": 0.30, "collab": 0.20, "cost": 0.25, "context": 0.15, "vision": 0.10})
    adaptive: bool = True                  # context-dependent re-weighting (the "MoE" gate)


@dataclass
class PipelineSettings:
    candidate_pool: int = 40               # 41 destinations: pruning is a no-op here, but the stage exists for scale
    top_k: int = 5
    mmr_lambda: float = 0.80               # 1.0 = pure relevance, lower = more diversity
    max_per_country: int = 2
    budget_tolerance: float = 1.0          # hard filter: cheapest feasible package must fit budget * tolerance
    flex_months: int = 1                   # cost agent may shift the month by +/- this
    explain_top_n: int = 3
    parallel_experts: bool = True


@dataclass
class GuardrailSettings:
    max_query_chars: int = 600
    min_budget_per_person_eur: float = 150.0
    injection_block_threshold: int = 2     # >= this many injection patterns => block request
    default_max_flight_hours: float = 16.0


@dataclass
class DataSettings:
    data_dir: str = "data/generated"
    n_users: int = 400
    seed: int = 42
    held_out: int = 2                      # last N bookings per user: [validation, test]
    image_source: str = "synthetic"        # synthetic (procedural) | real (Places365 photos in images_real/, see build-real-catalogue)


@dataclass
class DebateSettings:
    mode: str = "auto"                     # auto (only when reference photos are present) | always | off
    top_n: int = 6                         # candidates that enter the debate room
    champion_bonus: float = 0.20           # how much an agent's proposal lifts a candidate (beta)
    objection_penalty: float = 0.60        # how much an unmitigated objection hurts (lambda)
    llm_voice: bool = False                # let each agent's LLM phrase its turn (real LLM backends only)


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    vlm: VLMSettings = field(default_factory=VLMSettings)
    gate: GateSettings = field(default_factory=GateSettings)
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)
    debate: DebateSettings = field(default_factory=DebateSettings)
    guardrails: GuardrailSettings = field(default_factory=GuardrailSettings)
    data: DataSettings = field(default_factory=DataSettings)
    log_dir: str = "logs"
    output_dir: str = "outputs"

    @property
    def data_path(self) -> Path:
        return _abs(self.data.data_dir)


def _abs(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _resolve_models_dir(vlm) -> str:
    """Configured folder first (e.g. D:/.../models); if it has no VLM, fall back to the repo's own models/ folder."""
    configured = _abs(vlm.models_dir)
    if (configured / vlm.vlm_dir).exists() or not (ROOT / "models" / vlm.vlm_dir).exists():
        return str(configured)
    return str(ROOT / "models")


def _merge(obj: Any, values: Dict[str, Any]) -> None:
    for f in fields(obj):
        if f.name not in values:
            continue
        cur, new = getattr(obj, f.name), values[f.name]
        if is_dataclass(cur) and isinstance(new, dict):
            _merge(cur, new)
        else:
            setattr(obj, f.name, new)


def load_settings(path: str | None = None) -> Settings:
    """Load defaults, overlay YAML, then env vars (TRAVEL_RECO_LLM_BACKEND, ..._LLM_MODEL, ..._VLM_BACKEND)."""
    s = Settings()
    cfg = Path(path) if path else ROOT / "configs" / "default.yaml"
    if cfg.exists():
        _merge(s, yaml.safe_load(cfg.read_text(encoding="utf-8")) or {})
    tuned = ROOT / "configs" / "tuned_weights.yaml"       # written by `cli evaluate`; delete it to return to hand-set weights
    if path is None and tuned.exists() and os.getenv("TRAVEL_RECO_USE_TUNED", "1") != "0":
        _merge(s, yaml.safe_load(tuned.read_text(encoding="utf-8")) or {})
    s.llm.backend = os.getenv("TRAVEL_RECO_LLM_BACKEND", s.llm.backend)
    s.llm.model = os.getenv("TRAVEL_RECO_LLM_MODEL", s.llm.model)
    s.llm.base_url = os.getenv("TRAVEL_RECO_LLM_BASE_URL", s.llm.base_url)
    s.vlm.backend = os.getenv("TRAVEL_RECO_VLM_BACKEND", s.vlm.backend)
    s.vlm.detector_backend = os.getenv("TRAVEL_RECO_DETECTOR_BACKEND", s.vlm.detector_backend)
    s.vlm.models_dir = os.getenv("TRAVEL_RECO_MODELS_DIR", s.vlm.models_dir)
    s.vlm.models_dir = _resolve_models_dir(s.vlm)
    s.vlm.allow_huggingface = os.getenv("TRAVEL_RECO_ALLOW_HF", str(s.vlm.allow_huggingface)).lower() in ("1", "true", "yes")
    s.data.image_source = os.getenv("TRAVEL_RECO_IMAGE_SOURCE", s.data.image_source)
    if s.data.image_source == "real":                    # real photos -> real on-device models for the catalogue too
        s.vlm.catalogue_backend, s.vlm.catalogue_detector_backend = "smolvlm_onnx", "yolox_onnx"
    return s
