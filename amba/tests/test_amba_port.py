"""Tests for the Python Amba port (control flow on a fake flexibin, prompt parity, simulator end-to-end, severity router)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from amba import flexi_backend, vlm_amba_wrapper  # noqa: E402
from amba.amba_config import load_config  # noqa: E402
from amba.decision_router import DecisionRouter, Detection, severity_from_detections  # noqa: E402
from amba.flexi_backend import FlexiModule  # noqa: E402

MODEL_DIR = Path("D:/innovation/FDE_agenticVLM/models/vlm/SmolVLM-256M-Instruct")
PHOTO = ROOT / "data" / "input_image_reference" / "venice.jpg"
needs_models = pytest.mark.skipif(not (MODEL_DIR / "onnx").exists() or not PHOTO.exists(),
                                  reason="local SmolVLM ONNX files / photo missing")


# ---------------------------------------------------------------------------------------------- fake flexibins
class FakeModule(FlexiModule):
    """Records what the wrapper writes; present.* = past + a marker so KV sliding is observable."""
    log: list = []

    def __init__(self, kind, cfg, in_specs, out_specs):
        super().__init__(in_specs, out_specs)
        self.kind, self.cfg = kind, cfg
        self._in = [np.zeros(s.shape, dtype=s.dtype) for s in in_specs]
        self._out = [np.zeros(s.shape, dtype=s.dtype) for s in out_specs]

    def init(self, *a, **k):
        return 0

    def input_buf(self, i):
        return self._in[i]

    def output_buf(self, i):
        return self._out[i]

    def run(self):
        c, t = self.cfg, self.cfg.tensors
        if self.kind == "vision":
            self._out[0][0] = np.arange(c.model.image_tokens, dtype=np.float32)[:, None] + 1000     # row r = 1000 + r
        elif self.kind == "embed":
            self._out[0][...] = float(self._in[0].ravel()[0])                                        # embedding == token id
        else:
            td = t["decoder"]
            emb = float(self._in[td["in_embeds"]].ravel()[0])
            mask, pos = self._in[td["in_mask"]], int(self._in[td["in_pos"]].ravel()[0])
            FakeModule.log.append({"emb": emb, "valid": int(mask.sum()), "pos": pos})
            logits = self._out[td["out_logits"]]
            logits[...] = 0
            logits.reshape(-1)[(pos + 7) % 50 + 100] = 1.0                                           # deterministic next token
            for i in range(2 * c.model.layers):
                past = self._in[td["in_past_base"] + i]
                pres = self._out[td["out_present_base"] + i]
                pres[...] = 0
                pres[:, :, :-1, :] = past                                                             # full-cache layout
                pres[:, :, -1, :] = pos + 1                                                           # marker of this token
        return 0


@pytest.fixture()
def fake_fwk(monkeypatch):
    cfg = load_config()
    cfg.backend = "onnx_sim"
    cfg.model.layers = 2                                       # keep the fake small
    FakeModule.log = []
    monkeypatch.setattr(vlm_amba_wrapper, "make_module", lambda kind, c: FakeModule(
        kind, c, *{"vision": c.vision_specs, "embed": c.embed_specs, "decoder": c.decoder_specs}[kind]()))

    class Tok:                                                  # tiny tokenizer stand-in
        def token_to_id(self, t):
            return {"<image>": 49190, "<end_of_utterance>": 49279}.get(t, 5)

        def encode(self, text):
            return [1, 2] + [49190] * cfg.model.image_tokens + [3, 4]

        def decode(self, ids, skip_special_tokens=True):
            return "ok"
    monkeypatch.setattr(vlm_amba_wrapper, "HostTokenizer", lambda p: Tok())
    monkeypatch.setattr(vlm_amba_wrapper, "preprocess", lambda *a, **k: np.zeros((3, 512, 512), np.float32))
    f = vlm_amba_wrapper.VLMAmbaFwk(cfg)
    assert f.vlm_amba_init() == 0
    return f


def test_prefill_uses_features_for_image_tokens_and_embeddings_otherwise(fake_fwk):
    assert fake_fwk.vlm_amba_main(np.zeros((8, 8, 3), np.uint8), "q", max_new_tokens=3) == 0
    steps = FakeModule.log
    n_prompt = 2 + fake_fwk.geo.image_tokens + 2
    assert [s["pos"] for s in steps[:n_prompt]] == list(range(n_prompt))                  # token i has position i
    assert steps[0]["emb"] == 1 and steps[2]["emb"] == 1000 and steps[3]["emb"] == 1001   # text -> embed, <image> -> feature rows
    assert [s["valid"] for s in steps[:3]] == [1, 2, 3]                                    # mask grows with the KV window


def test_kv_window_slides_and_markers_stay_in_order(fake_fwk):
    fake_fwk.vlm_amba_main(np.zeros((8, 8, 3), np.uint8), "q", max_new_tokens=2)
    past = fake_fwk._decoder.input_buf(fake_fwk.t["decoder"]["in_past_base"])            # layer 0 key window [1,kv,256,hd]
    tail = past[0, 0, -4:, 0]
    assert list(tail) == sorted(tail) and tail[-1] > tail[0] > 0                          # newest token last, order preserved
    assert past[0, 0, 0, 0] == 0                                                           # oldest slots still zero-padded


def test_decode_runs_to_max_new_tokens_when_no_stop_token(fake_fwk):
    fake_fwk.vlm_amba_main(np.zeros((8, 8, 3), np.uint8), "q", max_new_tokens=5)
    assert len(fake_fwk.get_token_ids()) == 5 and fake_fwk.timings["new_tokens"] == 5


def test_error_codes(fake_fwk):
    fresh = vlm_amba_wrapper.VLMAmbaFwk(load_config())
    assert fresh.vlm_amba_main(np.zeros((8, 8, 3), np.uint8), "q") == vlm_amba_wrapper.ERR_INIT   # not initialised
    fake_fwk.geo.max_past = 10                                                                      # prompt cannot fit
    assert fake_fwk.vlm_amba_main(np.zeros((8, 8, 3), np.uint8), "q") == vlm_amba_wrapper.ERR_PROMPT_TOO_LONG


def test_set_paths_and_env_override(monkeypatch):
    f = vlm_amba_wrapper.VLMAmbaFwk(load_config())
    f.set_paths(vision="/a/v.flexibin")
    assert f.cfg.paths["vision_flexibin"] == "/a/v.flexibin" and f.cfg.paths["embed_flexibin"].endswith("embed_tokens.flexibin")
    monkeypatch.setenv("VLM_FLEXIBIN_DECODER", "/env/dec.flexibin")
    assert load_config().paths["decoder_flexibin"] == "/env/dec.flexibin"


def test_tensor_specs_follow_the_config():
    cfg = load_config()
    ins, outs = cfg.decoder_specs()
    assert len(ins) == 3 + 2 * cfg.model.layers and len(outs) == 1 + 2 * cfg.model.layers
    assert ins[cfg.tensors["decoder"]["in_mask"]].shape == (1, cfg.model.max_past + 1)
    assert outs[cfg.tensors["decoder"]["out_present_base"]].shape == (1, cfg.model.kv_heads, cfg.model.max_past + 1, cfg.model.head_dim)
    assert cfg.vision_specs()[0][0].shape == (1, 1, 3, 512, 512)


def test_sdk_backend_gives_a_clear_error_when_the_sdk_is_missing():
    cfg = load_config()
    cfg.backend = "amba_sdk"
    cfg.sdk.python_module = "definitely_not_installed_amba_sdk"
    with pytest.raises(ImportError, match="Cannot import the Amba SDK module"):
        flexi_backend.make_module("vision", cfg)


# ---------------------------------------------------------------------------------------------- prompt parity + simulator
@needs_models
def test_prompt_ids_match_the_hf_processor():
    from PIL import Image
    from transformers import AutoProcessor
    from amba.host_core import HostTokenizer, vlm_prompt_ids
    proc = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    proc.image_processor.do_image_splitting = False
    q = "Describe this image in one sentence."
    text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}],
                                    add_generation_prompt=True)
    want = proc(text=text, images=[Image.open(PHOTO).convert("RGB")], return_tensors="np")["input_ids"][0].tolist()
    got = vlm_prompt_ids(HostTokenizer(MODEL_DIR / "tokenizer.json"), load_config().model, q)
    assert got == want and len(got) == 82


@needs_models
def test_simulator_end_to_end_names_venice():
    from PIL import Image
    cfg = load_config()
    cfg.backend = "onnx_sim"
    cfg.sim["model_dir"] = str(MODEL_DIR)
    f = vlm_amba_wrapper.VLMAmbaFwk(cfg)
    assert f.vlm_amba_init() == 0
    assert f.vlm_amba_main(Image.open(PHOTO).convert("RGB"),
                           "Which city or landmark is shown in this photo? Answer with the name only.", 12) == 0
    assert "Venice" in f.get_text() and f.timings["prefill_ms"] > 0


# ---------------------------------------------------------------------------------------------- severity router
class _FakeVlm:
    def __init__(self):
        self.timings, self.calls = {"vision_ms": 10.0, "first_token_ms": 20.0}, []

    def vlm_amba_main(self, img, q, max_new_tokens=0):
        self.calls.append(max_new_tokens)
        return 0

    def get_text(self):
        return "short answer"


def test_severity_levels_and_routes():
    cfg = load_config()
    rules = cfg.decision["severity_rules"]
    assert severity_from_detections([Detection("car", .9)], rules)[0] == "high"
    assert severity_from_detections([Detection("person", .9)] * 3, rules)[0] == "high"          # crowding raises the level
    assert severity_from_detections([Detection("car", .9)] * 3, rules)[0] == "critical"
    assert severity_from_detections([Detection("kite", .9)], rules)[0] == "low"
    vlm = _FakeVlm()
    low = DecisionRouter(cfg, lambda im: [Detection("kite", .9)], vlm).decide(None)
    crit = DecisionRouter(cfg, lambda im: [Detection("car", .9)] * 3, vlm).decide(None)
    high = DecisionRouter(cfg, lambda im: [Detection("car", .9)], vlm).decide(None)
    assert low.route == "skip" and crit.route == "detector_only" and high.route == "vlm_short"
    assert vlm.calls == [cfg.decision["max_new_tokens"]["high"]]                                # only HIGH waited for the VLM
