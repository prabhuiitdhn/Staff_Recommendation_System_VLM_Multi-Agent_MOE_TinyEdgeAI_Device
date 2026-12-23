"""Host (CPU) side of the pipeline: tokenizer, prompt ids and image pre-processing.

Python equivalents of the C++ host helpers the wrapper reuses (vlm::Tokenizer, vlm::vlm_prompt_ids, vlm::preprocess).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np
from PIL import Image

from .amba_config import ModelGeometry


class HostTokenizer:
    """tokenizer.json wrapper (HF `tokenizers`, no transformers needed on the board)."""

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer
        self._tok = Tokenizer.from_file(str(path))

    def token_to_id(self, token: str) -> int:
        i = self._tok.token_to_id(token)
        return -1 if i is None else int(i)

    def encode(self, text: str) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens).strip()


def prompt_text(question: str, image_tokens: int) -> str:
    """SmolVLM chat prompt for ONE image + ONE question, image splitting off (global image only).

    Same string the HF chat template + processor produce: the single <image> of the template is expanded to
    <fake_token_around_image><global-img> + <image> x image_tokens + <fake_token_around_image>.
    """
    return ("<|im_start|>User:<fake_token_around_image><global-img>" + "<image>" * image_tokens +
            "<fake_token_around_image>" + question + "<end_of_utterance>\nAssistant:")


def vlm_prompt_ids(tok: HostTokenizer, geo: ModelGeometry, question: str) -> List[int]:
    return tok.encode(prompt_text(question, geo.image_tokens))


def preprocess(image: Image.Image | np.ndarray, size: int, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """RGB image -> Lanczos resize to size x size -> (x/255 - mean)/std -> CHW float32 (same as the C++ host code)."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8), "RGB")
    arr = np.asarray(image.convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))
