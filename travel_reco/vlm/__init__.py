"""Vision stack factory: VLM + detector -> ImageAnalyzer (mock for the synthetic catalogue, real ONNX for user photos)."""
from pathlib import Path

from ..config import VLMSettings
from .analyzer import ImageAnalyzer, ImageEvidence
from .base import BaseVLM, VisionIndex
from .detector import BaseDetector


def build_vlm(cfg: VLMSettings, backend: str | None = None) -> BaseVLM:
    backend = backend or cfg.backend
    if backend == "smolvlm_onnx":
        from .smolvlm_onnx import SmolVlmOnnx
        return SmolVlmOnnx(Path(cfg.models_dir) / cfg.vlm_dir, cfg.vision_variant, cfg.embed_variant,
                           cfg.decoder_variant, cfg.intra_threads, cfg.allow_huggingface)
    from .mock_vlm import MockVLM
    return MockVLM()


def build_detector(cfg: VLMSettings, backend: str | None = None) -> BaseDetector | None:
    backend = backend or cfg.detector_backend
    if backend == "yolox_onnx":
        from .detector import YoloxOnnxDetector
        return YoloxOnnxDetector(Path(cfg.models_dir) / cfg.detector_file, cfg.detector_conf,
                                 intra_threads=cfg.intra_threads)
    if backend == "mock":
        from .detector import MockDetector
        return MockDetector()
    return None   # "none": VLM only


def build_analyzer(cfg: VLMSettings) -> ImageAnalyzer:
    """Analyzer for USER photos."""
    return ImageAnalyzer(build_vlm(cfg), build_detector(cfg), cfg.detector_weight)


def build_catalogue_analyzer(cfg: VLMSettings) -> ImageAnalyzer:
    """Analyzer for the CATALOGUE photos (synthetic here, so mock by default)."""
    return ImageAnalyzer(build_vlm(cfg, cfg.catalogue_backend), build_detector(cfg, cfg.catalogue_detector_backend),
                         cfg.detector_weight)


__all__ = ["build_vlm", "build_detector", "build_analyzer", "build_catalogue_analyzer", "BaseVLM", "BaseDetector",
           "VisionIndex", "ImageAnalyzer", "ImageEvidence"]
