"""Shared helpers for the E0 (Phase-0) VLM pipeline measurements.

What this module provides
-------------------------
* ``load_engine(name)``: loads one of the candidate VLMs (see ``MODEL_SPECS``) and wraps it in an
  *engine* exposing the three pipeline stages of the paper's model:

    - ``encode(image)``   : vision encoder (+ projector / merger) -> per-view feature tensor(s)
    - ``prefill(segment)``: append one text/image segment to a KV cache (incremental prefill)
    - ``decode(...)``     : greedy decoding of a short answer from the current KV cache

  plus ``option_probs`` (softmax over the option-letter logits at the answer position = utility probe).

* Prompt construction that inserts ``Image from UAV-k:`` labels before every view and splits the
  prompt into *segments* (label+image segments and a final question segment) so that each view can
  be prefilled as soon as it arrives (mode P) or all at once at answer time (mode E).

Two model families are supported:

* Qwen3-VL (``Qwen3VLForConditionalGeneration``): interleaved M-RoPE (3-D positions for image
  tokens) + DeepStack (ViT features of 3 intermediate layers re-injected at LLM layers 0..2).
  Incremental prefill therefore needs explicit 3-D position ids per chunk; they are generated here
  incrementally (``MRopeCursor``) and verified against the library's ``get_rope_index`` in
  ``smoke_multiimage.py``.
* InternVL3.5-HF (``InternVLForConditionalGeneration``): plain 1-D RoPE, 448x448 tiles -> 256
  tokens per tile; incremental prefill is the ordinary ``past_key_values`` path.

All timings are wall-clock with ``torch.cuda.synchronize()`` around each stage.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

E0 = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(E0 / "models" / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

# --------------------------------------------------------------------------------------------
# Attention backend fix for Windows / RTX 5080 (see ENV.md):
#   * the Windows torch 2.11 cu128 wheel is built WITHOUT the flash-attention SDPA kernel;
#   * the memory-efficient kernel rejects `enable_gqa=True`, which transformers' SDPA path uses for
#     grouped-query models (Qwen3, InternVL3.5/Qwen3) whenever no mask is passed -> silent fallback to
#     the fp32 "math" path (10-15x slower, e.g. 28 ms instead of 2 ms for 4.8k tokens);
#   * cuDNN attention supports GQA + boolean masks and has the fastest kernels, BUT it builds a new
#     execution plan for every new (q_len, kv_len) shape (~300 ms each); in a progressive pipeline the
#     KV length changes with every view and every decoded token, so cuDNN is only fast in a benchmark
#     that repeats identical shapes. The memory-efficient kernel has no per-shape cost.
# We therefore (a) make transformers always repeat KV heads instead of enable_gqa and (b) run every
# forward under an SDPA priority order mem-efficient > cuDNN > math (E0_SDPA=memeff, the default;
# E0_SDPA=cudnn for the fastest-kernel/repeated-shape case; E0_SDPA=default disables (b)).
# --------------------------------------------------------------------------------------------
import transformers.integrations.sdpa_attention as _sdpa  # noqa: E402

_sdpa.use_gqa_in_sdpa = lambda *a, **k: False
_SDPA_ORDER = {
    "cudnn": [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
    "memeff": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH],
    "math": [SDPBackend.MATH],
}
SDPA_CHOICE = os.environ.get("E0_SDPA", "memeff")


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def attn_ctx():
    """Context manager selecting the SDPA kernel priority (no-op when E0_SDPA=default)."""
    if SDPA_CHOICE == "default":
        return _NullCtx()
    return sdpa_kernel(_SDPA_ORDER[SDPA_CHOICE], set_priority=True)

# --------------------------------------------------------------------------------------------
# Candidate models
# --------------------------------------------------------------------------------------------
MODEL_SPECS = {
    # key            repo id,                          family,     quantisation
    "qwen3vl2b":     ("Qwen/Qwen3-VL-2B-Instruct",     "qwen3vl",  "bf16"),
    "qwen3vl2b-nf4": ("Qwen/Qwen3-VL-2B-Instruct",     "qwen3vl",  "nf4"),   # quantisation effect at equal arch
    "qwen3vl8b-nf4": ("Qwen/Qwen3-VL-8B-Instruct",     "qwen3vl",  "nf4"),
    "qwen3vl8b-int8": ("Qwen/Qwen3-VL-8B-Instruct",    "qwen3vl",  "int8"),
    "qwen3vl8b-fp8": ("Qwen/Qwen3-VL-8B-Instruct-FP8", "qwen3vl",  "fp8"),
    "internvl35-4b": ("OpenGVLab/InternVL3_5-4B-hf",   "internvl", "bf16"),
}

SYSTEM_PROMPT = "You are a helpful assistant that answers questions about images taken by UAVs."


def resolve_repo(repo: str) -> str:
    """Prefer the plain local directory written by download_models.py; else the HF cache (offline)."""
    d = Path(os.environ.get("WIFETCH_MODELS", E0 / "models")) / repo.split("/")[-1]
    if (d / "config.json").is_file():
        return str(d)
    return repo


def sync() -> None:
    torch.cuda.synchronize()


def now() -> float:
    sync()
    return time.perf_counter()


def resize_square(img: Image.Image, res: int) -> Image.Image:
    """Uniform input resolution for all views (the paper's fixed visual-token budget)."""
    return img.convert("RGB").resize((res, res), Image.BICUBIC)


@dataclass
class ViewFeature:
    """Output of the vision encoder for one view (lives on the GPU, this is the 'encoder feature buffer')."""
    n_tokens: int
    embeds: torch.Tensor                      # (n_tokens, hidden) LLM-space embeddings
    extra: list[torch.Tensor] = field(default_factory=list)  # Qwen3-VL DeepStack features (3 x (n_tokens, hidden))
    grid_thw: torch.Tensor | None = None      # Qwen3-VL (t, h, w) patch grid

    def nbytes(self) -> int:
        return self.embeds.numel() * self.embeds.element_size() + sum(e.numel() * e.element_size() for e in self.extra)


@dataclass
class Segment:
    """A contiguous chunk of the prompt: text only, or text label(s) + image(s) + closing text.

    ``features`` lists the views whose placeholder tokens appear in ``input_ids`` (in order).
    A per-view segment has exactly one; a merged mode-E segment has several; the question has none.
    """
    name: str
    input_ids: torch.Tensor                   # (1, L)
    image_mask: torch.Tensor                  # (1, L) bool, True at image placeholder tokens
    features: list[ViewFeature] = field(default_factory=list)

    @property
    def length(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def feature(self) -> ViewFeature | None:
        return self.features[0] if self.features else None

    def embeds(self) -> torch.Tensor:
        return torch.cat([f.embeds for f in self.features], 0)

    def extra(self) -> list[torch.Tensor]:
        n = len(self.features[0].extra)
        return [torch.cat([f.extra[i] for f in self.features], 0) for i in range(n)]


def merge_segments(segs: list[Segment], name: str = "merged") -> Segment:
    """Concatenate consecutive segments into one (used for the one-shot prefill of mode E)."""
    return Segment(name, torch.cat([s.input_ids for s in segs], 1), torch.cat([s.image_mask for s in segs], 1),
                   [f for s in segs for f in s.features])


# --------------------------------------------------------------------------------------------
# Base engine
# --------------------------------------------------------------------------------------------
class BaseEngine:
    family = "base"

    def __init__(self, key: str, attn_impl: str = "sdpa"):
        self.key = key
        self.repo, _, self.quant = MODEL_SPECS[key]
        self.path = resolve_repo(self.repo)
        self.attn_impl = attn_impl
        self.device = torch.device("cuda")
        self._load()
        self.cfg_text = self.model.config.text_config
        self.n_layers = self.cfg_text.num_hidden_layers
        self.n_kv_heads = self.cfg_text.num_key_value_heads
        self.head_dim = getattr(self.cfg_text, "head_dim", None) or self.cfg_text.hidden_size // self.cfg_text.num_attention_heads
        self.hidden = self.cfg_text.hidden_size
        self.kv_dtype_bytes = 2  # bf16 KV cache
        self.eos_ids = set()
        gc = getattr(self.model, "generation_config", None)
        if gc is not None and gc.eos_token_id is not None:
            e = gc.eos_token_id
            self.eos_ids |= set(e if isinstance(e, (list, tuple)) else [e])
        if self.tok.eos_token_id is not None:
            self.eos_ids.add(self.tok.eos_token_id)

    # ---- structural accounting -------------------------------------------------------------
    def kv_bytes_per_token(self) -> int:
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_dtype_bytes

    def describe(self) -> dict:
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "model": self.repo, "quant": self.quant, "family": self.family,
            "n_params_total": n_params,
            "n_layers": self.n_layers, "n_kv_heads": self.n_kv_heads, "head_dim": self.head_dim, "hidden": self.hidden,
            "kv_bytes_per_token": self.kv_bytes_per_token(),
            "weights_gpu_bytes": torch.cuda.memory_allocated(),
        }

    # ---- to implement ----------------------------------------------------------------------
    def _load(self):
        raise NotImplementedError

    def image_placeholder(self, feat: ViewFeature) -> str:
        raise NotImplementedError

    def encode(self, img: Image.Image, res: int) -> ViewFeature:
        raise NotImplementedError

    def new_cache(self):
        raise NotImplementedError

    def prefill(self, state, seg: Segment) -> torch.Tensor:
        """Append the segment to the cache. Returns the hidden state of the last token (1, hidden)."""
        raise NotImplementedError

    def _step(self, state, token_id: int) -> torch.Tensor:
        raise NotImplementedError

    # ---- prompt construction ----------------------------------------------------------------
    def chat_wrap(self, user_text: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def build_segments(self, labels: list[str], feats: list[ViewFeature], question: str) -> list[Segment]:
        """Split the chat-formatted prompt into [view_1, ..., view_m, question] segments.

        The segment for view k is  "Image from UAV-k:<image tokens>\n"  (plus, for k = 1, the chat
        preamble); the question segment is the question text plus the assistant header.
        """
        markers = [f"<<<VIEW{i}>>>" for i in range(len(feats))]
        body = "".join(f"Image from {lab}:{m}\n" for lab, m in zip(labels, markers)) + question
        text = self.chat_wrap(body)
        segs: list[Segment] = []
        rest = text
        for i, (m, feat) in enumerate(zip(markers, feats)):
            pre, rest = rest.split(m, 1)
            # closing text of this view goes with the view segment, up to (not incl.) the next label
            nxt = rest.find("Image from ") if i + 1 < len(feats) else -1
            post, rest = (rest[:nxt], rest[nxt:]) if nxt >= 0 else ("\n", rest[1:]) if rest.startswith("\n") else ("", rest)
            ids_pre = self.tok(pre, add_special_tokens=False, return_tensors="pt").input_ids
            ids_img = self.tok(self.image_placeholder(feat), add_special_tokens=False, return_tensors="pt").input_ids
            ids_post = self.tok(post, add_special_tokens=False, return_tensors="pt").input_ids
            ids = torch.cat([ids_pre, ids_img, ids_post], dim=1).to(self.device)
            mask = ids == self.image_token_id
            assert int(mask.sum()) == feat.n_tokens, (int(mask.sum()), feat.n_tokens)
            segs.append(Segment(labels[i], ids, mask, [feat]))
        ids_q = self.tok(rest, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        segs.append(Segment("question", ids_q, torch.zeros_like(ids_q, dtype=torch.bool)))
        return segs

    # ---- answer / probe ----------------------------------------------------------------------
    def option_token_ids(self, options: list[str]) -> list[list[int]]:
        out = []
        for o in options:
            ids = set()
            for v in (o, " " + o):
                t = self.tok(v, add_special_tokens=False).input_ids
                if len(t) == 1:
                    ids.add(t[0])
            out.append(sorted(ids))
        return out

    def option_probs(self, last_hidden: torch.Tensor, options: list[str]) -> dict:
        logits = self.lm_head(last_hidden.to(self.lm_head.weight.dtype)).float()[0]
        full = torch.log_softmax(logits, -1)
        ids = self.option_token_ids(options)
        opt_logit = torch.tensor([logits[i].max().item() for i in ids])
        opt_logp_full = torch.tensor([torch.logsumexp(full[i], 0).item() for i in ids])
        restricted = torch.softmax(opt_logit, 0)
        return {
            "logits": {o: float(l) for o, l in zip(options, opt_logit)},
            "prob_full_vocab": {o: float(p.exp()) for o, p in zip(options, opt_logp_full)},
            "prob_restricted": {o: float(p) for o, p in zip(options, restricted)},
            "argmax": options[int(restricted.argmax())],
            "mass_on_options": float(opt_logp_full.exp().sum()),
        }

    @torch.no_grad()
    def decode(self, state, last_hidden: torch.Tensor, max_new_tokens: int = 8) -> tuple[list[int], list[float]]:
        """Greedy decode from the current cache. Returns (token ids, per-token seconds)."""
        toks, times = [], []
        logits = self.lm_head(last_hidden.to(self.lm_head.weight.dtype))
        nxt = int(logits[0].argmax())
        for _ in range(max_new_tokens):
            toks.append(nxt)
            if nxt in self.eos_ids:
                break
            t0 = now()
            h = self._step(state, nxt)
            logits = self.lm_head(h.to(self.lm_head.weight.dtype))
            nxt = int(logits[0].argmax())
            times.append(now() - t0)
        return toks, times


# --------------------------------------------------------------------------------------------
# Qwen3-VL
# --------------------------------------------------------------------------------------------
class MRopeCursor:
    """Incremental generator of Qwen3-VL interleaved-M-RoPE position ids.

    Mirrors ``Qwen3VLModel.get_rope_index`` but works chunk by chunk: a text run of length n gets
    positions cur..cur+n-1 in all three axes; an image with LLM grid (h, w) gets t=cur, y=cur+i,
    x=cur+j and advances cur by max(h, w). Because positions only depend on what came *before*, a
    view can be prefilled as soon as it arrives.
    """

    def __init__(self, merge: int):
        self.merge = merge
        self.cur = 0        # next M-RoPE position
        self.abs = 0        # next absolute (cache) position

    def positions(self, seg: Segment, device) -> torch.Tensor:
        L = seg.length
        mask = seg.image_mask[0]
        pos = torch.empty(3, L, dtype=torch.long)
        i = 0
        m = mask.tolist()
        feats = iter(seg.features)
        while i < L:
            if not m[i]:
                j = i
                while j < L and not m[j]:
                    j += 1
                pos[:, i:j] = torch.arange(self.cur, self.cur + (j - i)).view(1, -1)
                self.cur += j - i
                i = j
            else:
                t, h, w = (int(x) for x in next(feats).grid_thw)
                h //= self.merge
                w //= self.merge
                n = t * h * w
                assert all(m[i:i + n]) and (i + n == L or not m[i + n])
                tt, hh, ww = torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij")
                pos[0, i:i + n] = tt.reshape(-1) + self.cur
                pos[1, i:i + n] = hh.reshape(-1) + self.cur
                pos[2, i:i + n] = ww.reshape(-1) + self.cur
                self.cur += max(h, w)
                i += n
        absolute = torch.arange(self.abs, self.abs + L)
        self.abs += L
        return torch.cat([absolute.view(1, 1, -1), pos.view(3, 1, -1)], 0).to(device)  # (4, 1, L)

    def next_token(self, device) -> torch.Tensor:
        p = torch.tensor([[[self.abs]], [[self.cur]], [[self.cur]], [[self.cur]]], dtype=torch.long)
        self.abs += 1
        self.cur += 1
        return p.to(device)


class QwenState:
    def __init__(self, cache, cursor):
        self.cache, self.cursor = cache, cursor


class Qwen3VLEngine(BaseEngine):
    family = "qwen3vl"

    def _load(self):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        kw = dict(dtype=torch.bfloat16, device_map="cuda", attn_implementation=self.attn_impl)
        if self.quant == "nf4":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_use_double_quant=True,
                                                           llm_int8_skip_modules=["visual", "lm_head"])
        elif self.quant == "int8":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(self.path, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(self.path)
        self.tok = self.processor.tokenizer
        self.image_token_id = self.model.config.image_token_id
        self.lm_head = self.model.lm_head
        self.lm = self.model.model.language_model
        self.merge = self.model.config.vision_config.spatial_merge_size
        self.patch = self.model.config.vision_config.patch_size

    def image_placeholder(self, feat: ViewFeature) -> str:
        return "<|vision_start|>" + "<|image_pad|>" * feat.n_tokens + "<|vision_end|>"

    def tokens_for_res(self, res: int) -> int:
        return (res // (self.patch * self.merge)) ** 2

    def preprocess(self, img: Image.Image, res: int):
        img = resize_square(img, res)
        px = res * res
        out = self.processor.image_processor(images=[img], size={"shortest_edge": px, "longest_edge": px}, return_tensors="pt")
        thw = out["image_grid_thw"][0]
        assert int(thw[1]) * self.patch == res and int(thw[2]) * self.patch == res, thw
        return out["pixel_values"].to(self.device, torch.bfloat16), out["image_grid_thw"].to(self.device)

    @torch.no_grad()
    def encode_tensors(self, pixel_values, grid_thw) -> ViewFeature:
        with attn_ctx():
            vo = self.model.model.get_image_features(pixel_values, grid_thw, return_dict=True)
        emb = vo.pooler_output[0]
        extra = [f[0] for f in vo.deepstack_features]
        return ViewFeature(int(emb.shape[0]), emb, extra, grid_thw[0].cpu())

    def encode(self, img: Image.Image, res: int) -> ViewFeature:
        return self.encode_tensors(*self.preprocess(img, res))

    def new_cache(self):
        from transformers import DynamicCache
        return QwenState(DynamicCache(config=self.cfg_text), MRopeCursor(self.merge))

    @torch.no_grad()
    def prefill(self, state: QwenState, seg: Segment) -> torch.Tensor:
        emb = self.lm.embed_tokens(seg.input_ids)
        vis_mask = None
        deep = None
        if seg.features:
            emb = emb.masked_scatter(seg.image_mask.unsqueeze(-1), seg.embeds().to(emb.dtype))
            vis_mask = seg.image_mask
            deep = seg.extra()
        pos = state.cursor.positions(seg, self.device)
        with attn_ctx():
            out = self.lm(inputs_embeds=emb, position_ids=pos, past_key_values=state.cache, use_cache=True,
                          visual_pos_masks=vis_mask, deepstack_visual_embeds=deep)
        return out.last_hidden_state[:, -1]

    @torch.no_grad()
    def _step(self, state: QwenState, token_id: int) -> torch.Tensor:
        ids = torch.tensor([[token_id]], device=self.device)
        emb = self.lm.embed_tokens(ids)
        pos = state.cursor.next_token(self.device)
        with attn_ctx():
            out = self.lm(inputs_embeds=emb, position_ids=pos, past_key_values=state.cache, use_cache=True)
        return out.last_hidden_state[:, -1]

    def reference_position_ids(self, segs: list[Segment]) -> torch.Tensor:
        """Library ground truth for the whole prompt (used by the smoke test to validate MRopeCursor)."""
        ids = torch.cat([s.input_ids for s in segs], 1)
        mm = (ids == self.image_token_id).int()
        thw = torch.stack([f.grid_thw for s in segs for f in s.features]).to(self.device)
        pos, _ = self.model.model.get_rope_index(ids, mm, image_grid_thw=thw)
        return pos  # (3, 1, L)


# --------------------------------------------------------------------------------------------
# InternVL3.5 (HF-native)
# --------------------------------------------------------------------------------------------
class InternState:
    def __init__(self, cache):
        self.cache = cache
        self.abs = 0


class InternVLEngine(BaseEngine):
    family = "internvl"

    def _load(self):
        from transformers import AutoProcessor, InternVLForConditionalGeneration
        kw = dict(dtype=torch.bfloat16, device_map="cuda", attn_implementation=self.attn_impl)
        self.model = InternVLForConditionalGeneration.from_pretrained(self.path, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(self.path)
        self.tok = self.processor.tokenizer
        self.image_token_id = self.model.config.image_token_id
        self.lm_head = self.model.lm_head
        self.lm = self.model.model.language_model
        self.tile = self.model.config.vision_config.image_size
        self.tile = self.tile[0] if isinstance(self.tile, (list, tuple)) else self.tile
        self.tokens_per_tile = self.processor.image_seq_length
        self.vision_feature_layer = self.model.config.vision_feature_layer
        self.vision_feature_select_strategy = self.model.config.vision_feature_select_strategy

    def image_placeholder(self, feat: ViewFeature) -> str:
        return self.processor.start_image_token + self.processor.image_token * feat.n_tokens + self.processor.end_image_token

    def tokens_for_res(self, res: int) -> int:
        n = (res // self.tile) ** 2
        return self.tokens_per_tile * (n + (1 if n > 1 else 0))  # + thumbnail tile when tiled

    def preprocess(self, img: Image.Image, res: int):
        img = resize_square(img, res)
        n = (res // self.tile) ** 2
        if n == 1:
            out = self.processor.image_processor(images=[img], crop_to_patches=False, return_tensors="pt")
        else:
            out = self.processor.image_processor(images=[img], crop_to_patches=True, min_patches=n, max_patches=n, return_tensors="pt")
        return out["pixel_values"].to(self.device, torch.bfloat16)

    @torch.no_grad()
    def encode_tensors(self, pixel_values) -> ViewFeature:
        with attn_ctx():
            vo = self.model.model.get_image_features(pixel_values, vision_feature_layer=self.vision_feature_layer,
                                                     vision_feature_select_strategy=self.vision_feature_select_strategy,
                                                     return_dict=True)
        emb = vo.pooler_output.reshape(-1, vo.pooler_output.shape[-1])
        return ViewFeature(int(emb.shape[0]), emb)

    def encode(self, img: Image.Image, res: int) -> ViewFeature:
        return self.encode_tensors(self.preprocess(img, res))

    def new_cache(self):
        from transformers import DynamicCache
        return InternState(DynamicCache(config=self.cfg_text))

    @torch.no_grad()
    def prefill(self, state: InternState, seg: Segment) -> torch.Tensor:
        emb = self.lm.embed_tokens(seg.input_ids)
        if seg.features:
            emb = emb.masked_scatter(seg.image_mask.unsqueeze(-1), seg.embeds().to(emb.dtype))
        pos = torch.arange(state.abs, state.abs + seg.length, device=self.device).view(1, -1)
        state.abs += seg.length
        with attn_ctx():
            out = self.lm(inputs_embeds=emb, position_ids=pos, past_key_values=state.cache, use_cache=True)
        return out.last_hidden_state[:, -1]

    @torch.no_grad()
    def _step(self, state: InternState, token_id: int) -> torch.Tensor:
        ids = torch.tensor([[token_id]], device=self.device)
        emb = self.lm.embed_tokens(ids)
        pos = torch.tensor([[state.abs]], device=self.device)
        state.abs += 1
        with attn_ctx():
            out = self.lm(inputs_embeds=emb, position_ids=pos, past_key_values=state.cache, use_cache=True)
        return out.last_hidden_state[:, -1]


def load_engine(key: str, attn_impl: str = "sdpa") -> BaseEngine:
    fam = MODEL_SPECS[key][1]
    if fam == "qwen3vl":
        return Qwen3VLEngine(key, attn_impl)
    if fam == "internvl":
        return InternVLEngine(key, attn_impl)
    raise ValueError(key)


def gpu_mem() -> dict:
    return {"allocated_MB": torch.cuda.memory_allocated() / 2**20, "reserved_MB": torch.cuda.memory_reserved() / 2**20,
            "max_allocated_MB": torch.cuda.max_memory_allocated() / 2**20}
