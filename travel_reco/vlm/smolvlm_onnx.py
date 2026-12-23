"""SmolVLM-256M on ONNX Runtime: vision encoder + token embedder + merged KV-cache decoder (greedy).

Model files are read from <models_dir>/vlm/SmolVLM-256M-Instruct (nothing is downloaded, HF hub is never contacted).
Decode loop: embed prompt -> splice image features into <image> slots -> prefill -> decode token by token.
Prompting follows what works for a 256M model: ONE short question per fact and tiny answer budgets.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from ..constants import THEMES
from ..runtime.ort_session import OrtSession
from .base import BaseVLM, normalize_tags

CAPTION_Q = "Describe this image in one sentence."
PLACE_Q = "Which city or landmark is shown in this photo? Answer with the name only."
THEME_Q = ("Which word fits this travel photo best: " + ", ".join(THEMES) + "? Answer with one word.")
WORD_VOTE = 0.6      # weight of the one-word answer (small: it is biased towards 'culture' on a 256M model)

# What a caption of each kind of travel photo tends to contain (written from general knowledge of scene vocabulary)
VISUAL_LEX = {t: re.compile(r"\b(?:" + p + r")\b") for t, p in {
    "beach": r"beach|sand|sea|ocean|coast|shore|waves?|harbou?r|pier|boats?|sail\w*|lagoon|palm|swim\w*|surf\w*|sunbath\w*",
    "culture": r"church|cathedral|castle|palace|temple|mosque|tower|statue|museum|gallery|mask\w*|painting\w*|monument|"
               r"historic\w*|ancient|ruins?|bridge|canal|old building|architecture|sculpture|exhibit\w*|display",
    "nightlife": r"night|dark|crowd|club|bar|pub|dance\w*|dancing|party|neon|disco|drinks?|bottles?|concert|stage|casino|lights?",
    "nature": r"mountains?|forest|trees?|waterfall|river|lake|valley|grass|hill\w*|cliff|field|plants?|wood\w*|stream|snow",
    "food": r"food|dish|plate|meal|restaurant|kitchen|table|bread|cake|pizza|coffee|cafe|chef|menu|dessert|bakery|eating|cooking|fruit\w*|vegetables?",
    "adventure": r"kayak\w*|raft\w*|ski\w*|hik\w*|climb\w*|desert|canyon|rocks?|rocky|glacier|ice|cave|trail|camel|dunes?|rapids|snowboard\w*",
    "shopping": r"shops?|stores?|market\w*|stalls?|vendors?|mall|street|clothes|shelves|shopping|boutique|merchandise|goods|customers?",
    "family": r"children|child|kids?|playground|zoo|animals?|tents?|camp\w*|park|slide|swing|family|farm|aquarium|picnic|fire|amusement|ride",
}.items()}


class SmolVlmOnnx(BaseVLM):
    name = "smolvlm_onnx"

    def __init__(self, model_dir: str | Path, vision_variant: str = "", embed_variant: str = "_int8",
                 decoder_variant: str = "_q4", intra_threads: int = 0, allow_huggingface: bool = False):
        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(f"SmolVLM folder not found: {model_dir}")
        onnx = model_dir / "onnx"
        self.vision = OrtSession(onnx / f"vision_encoder{vision_variant}.onnx", intra_threads=intra_threads)
        self.embed = OrtSession(onnx / f"embed_tokens{embed_variant}.onnx", intra_threads=intra_threads)
        self.decoder = OrtSession(onnx / f"decoder_model_merged{decoder_variant}.onnx", intra_threads=intra_threads)
        if not allow_huggingface:
            os.environ["HF_HUB_OFFLINE"] = "1"                # hard offline: never contact huggingface.co
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from transformers import AutoProcessor
            self.proc = AutoProcessor.from_pretrained(str(model_dir), local_files_only=not allow_huggingface)
        ip = getattr(self.proc, "image_processor", None)
        if ip is not None and hasattr(ip, "do_image_splitting"):
            ip.do_image_splitting = False                      # one 512px tile per photo: faster on tiny devices
        self._setup(model_dir)
        self._feat_cache: Optional[tuple] = None
        self._memo: Dict[tuple, str] = {}

    def _setup(self, model_dir: Path) -> None:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        text = cfg.get("text_config", {})
        self.past_names = [n for n in self.decoder.input_names if n.startswith("past_key_values")]
        shp = self.decoder.input_shape(self.past_names[0])
        self.kv_heads = shp[1] if isinstance(shp[1], int) else text["num_key_value_heads"]
        self.head_dim = shp[3] if isinstance(shp[3], int) else text["hidden_size"] // text["num_attention_heads"]
        self.past_dtype = self.decoder.input_dtype(self.past_names[0])
        outs = self.decoder.output_names[1:]
        self.present_to_past = {n: (n.replace("present", "past_key_values", 1)
                                    if n.replace("present", "past_key_values", 1) in self.past_names
                                    else self.past_names[i]) for i, n in enumerate(outs)}
        self.image_token_id = int(cfg["image_token_id"])
        tok = self.proc.tokenizer
        stops = {int(text.get("eos_token_id", tok.eos_token_id))}
        end = tok.convert_tokens_to_ids("<end_of_utterance>")
        if isinstance(end, int) and end >= 0:
            stops.add(end)
        if tok.eos_token_id is not None:
            stops.add(int(tok.eos_token_id))
        self.stop_ids = stops
        self.dec_inputs = set(self.decoder.input_names)

    # ---- generation ----------------------------------------------------------------
    def ask(self, image: Image.Image, question: str, max_new_tokens: int = 40) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = dict(self.proc(text=prompt, images=[image.convert("RGB")], return_tensors="np"))
        return self._generate(inputs, max_new_tokens)

    def _features(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        feeds = {"pixel_values": inputs["pixel_values"]}
        if "pixel_attention_mask" in inputs:
            feeds["pixel_attention_mask"] = inputs["pixel_attention_mask"].astype(np.bool_)
        key = hashlib.blake2b(np.ascontiguousarray(feeds["pixel_values"]).tobytes(), digest_size=16).hexdigest()
        if self._feat_cache and self._feat_cache[0] == key:        # same photo, new question: skip the vision encoder
            return self._feat_cache[1]
        feats = self.vision.run(feeds)[0]
        self._feat_cache = (key, feats)
        return feats

    def _generate(self, inputs: Dict[str, np.ndarray], max_new_tokens: int) -> str:
        ids = inputs["input_ids"].astype(np.int64)
        mask = inputs["attention_mask"].astype(np.int64)
        pos = np.cumsum(mask, axis=-1)
        past = {n: np.zeros([1, self.kv_heads, 0, self.head_dim], dtype=self.past_dtype) for n in self.past_names}
        cur, out = ids, []
        for step in range(max_new_tokens):
            emb = self.embed.run({"input_ids": cur})[0]
            if step == 0 and "pixel_values" in inputs:
                feats = self._features(inputs).reshape(-1, emb.shape[-1])
                slots = ids == self.image_token_id
                if int(slots.sum()) != feats.shape[0]:
                    raise RuntimeError(f"image-token mismatch: {int(slots.sum())} slots vs {feats.shape[0]} features")
                emb = emb.copy()
                emb[slots] = feats.astype(emb.dtype, copy=False)
            feeds = {"inputs_embeds": emb, "attention_mask": mask, "position_ids": pos, **past}
            res = self.decoder.run({k: v for k, v in feeds.items() if k in self.dec_inputs})
            nxt = int(np.argmax(res[0][0, -1]))
            if nxt in self.stop_ids:
                break
            out.append(nxt)
            for n, v in zip(self.decoder.output_names[1:], res[1:]):
                past[self.present_to_past[n]] = v
            cur = np.array([[nxt]], dtype=np.int64)
            mask = np.concatenate([mask, np.ones((1, 1), dtype=np.int64)], axis=1)
            pos = pos[:, -1:] + 1
        return self.proc.batch_decode([out], skip_special_tokens=True)[0].strip() if out else ""

    # ---- BaseVLM API (answers are memoised per photo: one photo = at most one caption/place/theme decode) -------
    def _ask_path(self, path: str | Path, question: str, max_new_tokens: int) -> str:
        p = Path(path)
        key = (str(p), p.stat().st_mtime_ns, question)
        if key not in self._memo:
            with Image.open(p) as im:
                self._memo[key] = self.ask(im, question, max_new_tokens)
        return self._memo[key]

    def caption(self, path: str | Path) -> str:
        return self._ask_path(path, CAPTION_Q, 40)

    def identify_place(self, path: str | Path) -> str:
        return self._ask_path(path, PLACE_Q, 8)

    def tag_image(self, path: str | Path) -> Dict[str, float]:
        """Theme distribution = visual-lexicon hits in the caption + a small vote from the model's one-word answer.

        The one-word answer alone collapsed to 'culture' on real photos (see docs), so the caption carries the weight."""
        cap = self.caption(path).lower()
        word = self._ask_path(path, THEME_Q, 4).lower()
        scores = {t: 0.05 for t in THEMES}
        for t, rx in VISUAL_LEX.items():
            scores[t] += len(rx.findall(cap))
            if re.search(rf"\b{t}\b", word):
                scores[t] += WORD_VOTE
        return normalize_tags(scores)
