"""VLMAmbaFwk (Python port) - SmolVLM-256M on an Amba CV board, run from three pre-built flexibins.

Mirrors the C++ wrapper method by method:
    SetPaths / VLM_AmbaInit / VLM_Amba_Main / InitOne / RunVision / EmbedToken / DecoderStep / ResetKv / UpdateKv

WORKFLOW
  A) vlm_amba_init()  - once at start-up
     1. paths: config file -> set_paths() -> env VLM_FLEXIBIN_* (env wins, applied in load_config)
     2. _init_one() for vision, embed, decoder: configure + AmbaFlexiInit (loads the flexibin, allocates CMA buffers)
     3. tokenizer.json + ids of "<image>" and "<end_of_utterance>"
  B) vlm_amba_main(image, question)  - once per image + question
     1. _run_vision(): RGB -> 512x512 Lanczos, normalise, CHW float -> vision input buffer (+ all-ones pixel mask)
        -> run -> image_features [64, 576]
     2. prompt ids (82 tokens, 64 of them "<image>" placeholders)
     3. _reset_kv(): zero the KV window held in the decoder input buffers
     4. prefill, one token per run: "<image>" -> next feature row (no flexidag run); other -> embed flexibin;
        then decoder step; _update_kv() copies present.* back into past_key_values.*
     5. greedy decode until "<end_of_utterance>" or max_new_tokens (the last token is never fed back)
     6. detokenise on the CPU

Return convention: 0 = success; otherwise an SDK error code or a local code:
    1 init / tokenizer   2 prompt too long   3 too many <image> tokens   4 no logits
The decoder flexibin is a static graph: 1 token per run, fixed KV window of max_past slots, left-padded
(unused slots are zero and masked out by attention_mask).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from .amba_config import AmbaConfig, load_config
from .flexi_backend import FlexiModule, make_module
from .host_core import HostTokenizer, preprocess, vlm_prompt_ids

log = logging.getLogger("amba.vlm")

ERR_INIT, ERR_PROMPT_TOO_LONG, ERR_TOO_MANY_IMAGE_TOKENS, ERR_NO_LOGITS = 1, 2, 3, 4


class VLMAmbaFwk:
    def __init__(self, cfg: Optional[AmbaConfig] = None):
        self.cfg = cfg or load_config()
        self.geo = self.cfg.model
        self.t = self.cfg.tensors
        self._vision: Optional[FlexiModule] = None
        self._embed: Optional[FlexiModule] = None
        self._decoder: Optional[FlexiModule] = None
        self._tok: Optional[HostTokenizer] = None
        self._tok_ready = False
        self._image_token_id = -1
        self._stop_token_id = -1
        self._features = np.zeros((self.geo.image_tokens, self.geo.hidden), dtype=np.float32)
        self._text = ""
        self._out_ids: List[int] = []
        self.timings: Dict[str, float] = {}

    # ------------------------------------------------------------------ public API
    def set_paths(self, vision: str = "", embed: str = "", decoder: str = "", tokenizer_json: str = "") -> None:
        """Override the flexibin / tokenizer paths before vlm_amba_init(). Empty string keeps the current value."""
        for key, val in (("vision_flexibin", vision), ("embed_flexibin", embed), ("decoder_flexibin", decoder),
                         ("tokenizer_json", tokenizer_json)):
            if val:
                self.cfg.paths[key] = val

    def get_text(self) -> str:
        return self._text

    def get_token_ids(self) -> List[int]:
        return list(self._out_ids)

    # ------------------------------------------------------------------ A) init
    def _init_one(self, kind: str, path: str, name: str) -> int:
        """Load one flexibin into its own flexidag object and allocate its in/out buffers (C++ InitOne)."""
        mod = make_module(kind, self.cfg)
        rc = mod.init(path, name, batch=1, alloc_input=True)
        if rc == 0:
            setattr(self, f"_{kind}", mod)
        return rc

    def vlm_amba_init(self) -> int:
        p = self.cfg.paths
        t0 = time.perf_counter()
        rc = self._init_one("vision", p.get("vision_flexibin", ""), "vlm_vision_encoder")
        if rc == 0:
            rc = self._init_one("embed", p.get("embed_flexibin", ""), "vlm_embed_tokens")
        if rc == 0:
            rc = self._init_one("decoder", p.get("decoder_flexibin", ""), "vlm_decoder_merged")
        if rc == 0:
            tok_path = p.get("tokenizer_json", "")
            if self.cfg.backend == "onnx_sim" and self.cfg.sim.get("use_model_tokenizer", True):
                tok_path = str(Path(self.cfg.sim["model_dir"]) / "tokenizer.json")
            self._tok = HostTokenizer(tok_path)
            self._tok_ready = True
            self._image_token_id = self._tok.token_to_id(self.geo.image_token_text)
            self._stop_token_id = self._tok.token_to_id(self.geo.stop_token_text)
            if self._image_token_id < 0 or self._stop_token_id < 0:
                rc = ERR_INIT
        self.timings["init_ms"] = (time.perf_counter() - t0) * 1000
        log.info("vlm_amba_init rc=%d backend=%s (%.0f ms)", rc, self.cfg.backend, self.timings["init_ms"])
        return rc

    # ------------------------------------------------------------------ B1) vision
    def _run_vision(self, image: Image.Image | np.ndarray) -> int:
        g, t = self.geo, self.t["vision"]
        px = preprocess(image, g.image_size, g.image_mean, g.image_std)                 # CPU
        v = self._vision
        v.input_buf(t["in_pixels"])[...] = px.reshape(v.in_specs[t["in_pixels"]].shape)
        v.input_buf(t["in_pixel_mask"])[...] = True                                       # no padding: all ones
        rc = v.run()                                                                      # blocking
        if rc == 0:                                                                       # output valid until next run: copy out
            self._features[...] = v.output_buf(t["out_features"]).reshape(self._features.shape)
        return rc

    # ------------------------------------------------------------------ token -> embedding
    def _embed_token(self, token_id: int, dst: np.ndarray) -> int:
        e, t = self._embed, self.t["embed"]
        e.input_buf(t["in_ids"])[...] = token_id
        rc = e.run()
        if rc == 0:
            dst[...] = e.output_buf(t["out_embeds"]).reshape(dst.shape)
        return rc

    # ------------------------------------------------------------------ KV cache
    def _reset_kv(self) -> None:
        """New sequence: the past_key_values inputs of the decoder become all zeros (masked out anyway)."""
        t, g = self.t["decoder"], self.geo
        for i in range(2 * g.layers):
            self._decoder.input_buf(t["in_past_base"] + i)[...] = 0

    def _update_kv(self) -> None:
        """Slide the KV window by one token: past <- present, newest token last (oldest slot dropped)."""
        t, g, d = self.t["decoder"], self.geo, self._decoder
        for i in range(2 * g.layers):
            past = d.input_buf(t["in_past_base"] + i)            # [1, kv, max_past, hd]
            pres = d.output_buf(t["out_present_base"] + i)       # [1, kv, max_past+1, hd]  or  [1, kv, 1, hd]
            if g.present_is_full_cache:
                past[...] = pres[:, :, 1:, :]
            else:
                past[:, :, :-1, :] = past[:, :, 1:, :].copy()
                past[:, :, -1:, :] = pres

    # ------------------------------------------------------------------ one decoder run for ONE token
    def _decoder_step(self, embed: np.ndarray, position: int, past_len: int) -> tuple[int, Optional[np.ndarray]]:
        """position = absolute position of this token, past_len = tokens already in the KV window.
        Returns (rc, logits view). The logits stay valid until the next run."""
        d, t, g = self._decoder, self.t["decoder"], self.geo
        d.input_buf(t["in_embeds"])[...] = embed.reshape(d.in_specs[t["in_embeds"]].shape)
        mask = d.input_buf(t["in_mask"])
        first_valid = g.max_past - min(past_len, g.max_past)            # left-padded window: last past_len slots + current
        mask[...] = 0
        mask[:, first_valid:] = 1
        d.input_buf(t["in_pos"])[...] = position
        rc = d.run()                                                    # past_key_values.* already hold the window
        if rc != 0:
            return rc, None
        logits = d.output_buf(t["out_logits"]).reshape(-1)
        self._update_kv()                                               # feed present.* back as the next past_key_values.*
        return 0, logits

    # ------------------------------------------------------------------ B) one image + one question
    def vlm_amba_main(self, image: Image.Image | np.ndarray, question: str, max_new_tokens: int = 64) -> int:
        g = self.geo
        self._text, self._out_ids = "", []
        self.timings.update({"vision_ms": 0.0, "prefill_ms": 0.0, "decode_ms": 0.0, "first_token_ms": 0.0, "new_tokens": 0})
        if not self._tok_ready:
            return ERR_INIT

        # 1) image -> features
        t0 = time.perf_counter()
        rc = self._run_vision(image)
        self.timings["vision_ms"] = (time.perf_counter() - t0) * 1000
        if rc != 0:
            return rc

        # 2) prompt ids; the window must hold the prompt plus generated tokens
        ids = vlm_prompt_ids(self._tok, g, question)
        if len(ids) >= g.max_past:
            return ERR_PROMPT_TOO_LONG
        max_new_tokens = min(max_new_tokens, g.max_past - len(ids) + 1)

        # 3) prefill: one token per run; <image> positions take the vision features instead of an embedding lookup
        t1 = time.perf_counter()
        self._reset_kv()
        embed = np.zeros(g.hidden, dtype=np.float32)
        logits: Optional[np.ndarray] = None
        img_idx = 0
        for i, tok_id in enumerate(ids):
            if tok_id == self._image_token_id:
                if img_idx >= g.image_tokens:
                    return ERR_TOO_MANY_IMAGE_TOKENS
                embed[...] = self._features[img_idx]
                img_idx += 1
            else:
                rc = self._embed_token(tok_id, embed)
                if rc != 0:
                    return rc
            rc, logits = self._decoder_step(embed, position=i, past_len=i)
            if rc != 0:
                return rc
        if logits is None:
            return ERR_NO_LOGITS
        self.timings["prefill_ms"] = (time.perf_counter() - t1) * 1000

        # 4) greedy decode: first token from the prefill logits; each later one = embed(prev) -> step -> argmax
        t2 = time.perf_counter()
        past_len = len(ids)
        nxt = int(np.argmax(logits))
        self._out_ids.append(nxt)
        self.timings["first_token_ms"] = self.timings["vision_ms"] + self.timings["prefill_ms"]
        while len(self._out_ids) < max_new_tokens and nxt != self._stop_token_id:
            rc = self._embed_token(nxt, embed)
            if rc == 0:
                rc, logits = self._decoder_step(embed, position=past_len, past_len=past_len)
            if rc != 0:
                break
            past_len += 1
            nxt = int(np.argmax(logits))
            self._out_ids.append(nxt)
        self.timings["decode_ms"] = (time.perf_counter() - t2) * 1000
        self.timings["new_tokens"] = len(self._out_ids)

        # 5) ids -> text (CPU), special tokens skipped
        self._text = self._tok.decode(self._out_ids, skip_special_tokens=True)
        return rc
