"""High-precision Qwen3.5-27B FP8 text encoder for this local INT4-ConvRot fork.

Why this module exists:
- Reuses the user's local Qwen/Qwen3.5-27B-FP8 checkpoint (models/magi2/text_encoder).
- Dequantizes each decoder layer's FP8 blocks (128x128 E4M3FN) into BF16 and runs
  pure PyTorch BF16 matmuls one layer at a time -> highest conditioning quality,
  no W4A8 re-quantization loss, and no dependency on HF `kernels` FP8 kernels.
- Streams 62 text layers (output of layer index 61 == hidden_states[-3]), matching
  the official MAGI-2 conditioning specification.
- Protects against reference-image OOM and driver stalls via:
  (1) configurable longest-edge cap on reference images (default 2048 px), and
  (2) chunked scaled_dot_product_attention over query rows (bounded VRAM even with
      tens of thousands of tokens).
"""
from __future__ import annotations

import gc
import json
import logging
import os
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .native.text_encoder import (
    AUDIO_PLACEHOLDER,
    QWEN_VIDEO_FPS,
    RULES,
    USER_PROMPT_LABEL,
    USER_PROMPT_MARKER,
    MAX_PROMPT_TOKENS,
    _find,
    _qwen_video_frames,
    ensure_processor_chat_template,
)
from .native.references import load_image

log = logging.getLogger(__name__)

FEATURE_LAYER = 61
FEATURE_WIDTH = 5120
DEFAULT_MAX_REF_EDGE = 2048


def _decode_fp8_block128(weight: torch.Tensor, scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if weight.ndim != 2 or weight.shape[0] % 128 or weight.shape[1] % 128:
        raise ValueError(f"FP8 tensor must be 2D and 128-aligned, got {tuple(weight.shape)}")
    rows, cols = weight.shape[0] // 128, weight.shape[1] // 128
    if tuple(scale.shape) != (rows, cols):
        raise ValueError(f"scale shape {tuple(scale.shape)} != {(rows, cols)}")
    out = weight.to(device=device).bfloat16()
    out.view(rows, 128, cols, 128).mul_(scale.to(device=device)[:, None, :, None])
    return out


@contextmanager
def _chunked_sdpa(chunk_rows: int = 4096):
    orig = torch.nn.functional.scaled_dot_product_attention

    def wrapped(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **extra):
        L = query.shape[-2]
        if L <= chunk_rows:
            return orig(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **extra,
            )
        K = key.shape[-2]
        outs = []
        kpos = torch.arange(K, device=query.device).view(1, K)
        for s in range(0, L, chunk_rows):
            e = min(L, s + chunk_rows)
            qs = query[..., s:e, :]
            if attn_mask is not None:
                if attn_mask.dim() >= 3 and attn_mask.shape[-2] == L:
                    am = attn_mask[..., s:e, :]
                else:
                    am = attn_mask
                ic = False
            elif is_causal:
                qpos = torch.arange(s, e, device=query.device).view(e - s, 1)
                am = kpos <= qpos
                ic = False
            else:
                am = None
                ic = False
            outs.append(
                orig(qs, key, value, attn_mask=am, dropout_p=dropout_p, is_causal=ic, scale=scale, enable_gqa=enable_gqa, **extra)
            )
        return torch.cat(outs, dim=-2)

    torch.nn.functional.scaled_dot_product_attention = wrapped
    try:
        yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = orig


def _build_inputs(processor, prompt: str, groups: list[dict], max_ref_edge: int) -> tuple[dict[str, Any], int]:
    from transformers.video_utils import VideoMetadata

    content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
    counts = {"image": 0, "video": 0, "audio": 0}
    metadata = []
    for ordinal, group in enumerate(groups, 1):
        kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
        counts[kind] += 1
        name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
        content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
        path = group[kind + "_path"]
        if kind == "image":
            im = load_image(path)
            if isinstance(im, torch.Tensor):
                im = im.detach().cpu()
                if im.ndim == 3 and im.shape[0] in (1, 3):
                    im = im.permute(1, 2, 0)
                im = Image.fromarray((im.float().clamp(0, 1).numpy() * 255).round().astype("uint8"), mode="RGB")
            elif not isinstance(im, Image.Image):
                im = Image.fromarray(im, mode="RGB")
            im = im.convert("RGB")
            if max_ref_edge > 0 and max(im.size) > max_ref_edge:
                scale = max_ref_edge / max(im.size)
                new_size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
                log.info("MAGI2-INT4-Local: resizing reference image %s -> %s for bounded text-encoder attention", im.size, new_size)
                im = im.resize(new_size, Image.Resampling.LANCZOS)
            content.append({"type": "image", "image": im})
        elif kind == "video":
            frames, fps = _qwen_video_frames(path, processor)
            content.append({"type": "video", "video": frames})
            w, h = frames[0].size
            metadata.append(
                VideoMetadata(
                    total_num_frames=len(frames),
                    fps=fps,
                    width=w,
                    height=h,
                    duration=len(frames) / fps,
                    frames_indices=list(range(len(frames))),
                )
            )
        else:
            content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
        content.append({"type": "text", "text": "\n"})
    content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})

    options: dict[str, Any] = {"cap_pixels_per_frame": False}
    if metadata:
        options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs=options,
    )

    tokenizer = processor.tokenizer
    ids = inputs["input_ids"][0].tolist()
    label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
    separator = _find(ids, label) + len(label)
    end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
    prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
    delimiter = tokenizer.encode("\n", add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
    tail = delimiter + prompt_ids
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in inputs:
            old = inputs[key][0].tolist()
            fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
            inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
    return inputs, separator + len(delimiter)


class _Fp8ShardReader:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        idx_file = self.model_dir / "model.safetensors.index.json"
        if idx_file.is_file():
            wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.model_dir / "model.safetensors"
            from safetensors import safe_open
            with safe_open(str(single), framework="pt", device="cpu") as f:
                wm = {k: single.name for k in f.keys()}
        self.weight_map = wm
        self._handles: dict[str, Any] = {}
        self._stack = ExitStack()

    def get(self, key: str) -> torch.Tensor:
        from safetensors import safe_open
        fname = self.weight_map[key]
        f = self._handles.get(fname)
        if f is None:
            f = self._stack.enter_context(safe_open(str(self.model_dir / fname), framework="pt", device="cpu"))
            self._handles[fname] = f
        return f.get_tensor(key)

    def close(self):
        self._stack.close()
        self._handles.clear()


def encode_fp8_text_bf16(
    text_encoder_path: str | Path,
    prompt: str,
    device: torch.device | str,
    reference_groups: list[dict] | None = None,
    interrupt=lambda: None,
    progress=None,
    max_ref_edge: int | None = None,
) -> torch.Tensor:
    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5Model
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    device = torch.device(device)
    if max_ref_edge is None:
        max_ref_edge = int(os.environ.get("MAGI2_FP8_MAX_REF_EDGE", str(DEFAULT_MAX_REF_EDGE)))

    model_dir = Path(text_encoder_path)
    cfg_path = model_dir / "config.json" if model_dir.is_dir() else model_dir.parent / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"FP8 text encoder config.json not found: {cfg_path}")
    vision_dir = model_dir if model_dir.is_dir() else model_dir.parent

    full_config = Qwen3_5Config.from_pretrained(str(vision_dir), local_files_only=True)
    text_config = full_config.text_config
    if text_config.num_hidden_layers != 64 or text_config.hidden_size != FEATURE_WIDTH:
        raise ValueError("MAGI-2 requires Qwen3.5-27B (64 decoder layers of width 5120)")

    reader = _Fp8ShardReader(vision_dir)
    wm = reader.weight_map
    groups = list(reference_groups or [])
    has_visual = any("image_path" in g or "video_path" in g for g in groups)
    has_video = any("video_path" in g for g in groups)
    if not has_video and groups:
        pass

    # Prefix discovery from real keys in the checkpoint
    emb_key = next(k for k in wm if k.endswith("embed_tokens.weight") and "visual" not in k)
    emb_prefix = emb_key[: -len("embed_tokens.weight")]  # e.g. "model.language_model."
    vis_prefix = "model.visual."
    if not any(k.startswith(vis_prefix) for k in wm):
        vis_prefix = "visual."

    processor = AutoProcessor.from_pretrained(str(vision_dir), local_files_only=True)
    ensure_processor_chat_template(processor, str(vision_dir))
    inputs, start = _build_inputs(processor, prompt, groups, max_ref_edge)
    del processor

    embeds = None
    positions = None
    mask = None
    model = None
    try:
        with torch.inference_mode():
            # 1) Token embeddings via sparse/bounded embedding lookup
            emb_full = reader.get(emb_key)
            ids_cpu = inputs["input_ids"][0]
            emb_w = emb_full.to(device=device, dtype=torch.bfloat16)
            embeds = F.embedding(ids_cpu.to(device=device), emb_w).unsqueeze(0)
            del emb_w, emb_full

            # 2) Vision tower for image/video references (0.86 GiB bf16), then released
            if "pixel_values" in inputs or "pixel_values_videos" in inputs:
                from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel, Qwen3_5VisionRotaryEmbedding
                full_config.vision_config._attn_implementation = "sdpa"
                with torch.device("meta"):
                    visual = Qwen3_5VisionModel(full_config.vision_config)
                visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(full_config.vision_config).to(device=device)
                vstate = {}
                for key in visual.state_dict().keys():
                    fk = vis_prefix + key
                    w = reader.get(fk)
                    if w.dtype == torch.float8_e4m3fn:
                        vstate[key] = _decode_fp8_block128(w, reader.get(fk + "_scale_inv"), device)
                    else:
                        vstate[key] = w.to(device=device, dtype=torch.bfloat16)
                visual.load_state_dict(vstate, strict=True, assign=True)
                del vstate
                visual.eval().requires_grad_(False)
                ids0 = inputs["input_ids"]
                try:
                    with _chunked_sdpa(4096):
                        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
                            if key not in inputs:
                                continue
                            grid_thw = inputs[f"{kind}_grid_thw"]
                            token_id = getattr(full_config, f"{kind}_token_id")
                            slots = (
                                (ids0[0] == token_id).nonzero().squeeze(1)
                                .split((grid_thw.prod(-1) // visual.spatial_merge_size**2).tolist())
                            )
                            for pixels, grid, at in zip(
                                inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots
                            ):
                                interrupt()
                                with torch.no_grad():
                                    vout = visual(pixels.to(device=device, dtype=torch.bfloat16), grid_thw=grid.to(device), return_dict=True)
                                embeds[0, at.to(device)] = vout.pooler_output.to(embeds.dtype)
                                del vout
                finally:
                    visual.to_empty(device="meta")
                    del visual
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                with torch.device("meta"):
                    meta_mm = Qwen3_5Model(full_config)
                positions = meta_mm.compute_3d_position_ids(
                    input_ids=ids0.to(device),
                    inputs_embeds=embeds,
                    image_grid_thw=inputs["image_grid_thw"].to(device) if "image_grid_thw" in inputs else None,
                    video_grid_thw=inputs["video_grid_thw"].to(device) if "video_grid_thw" in inputs else None,
                    attention_mask=inputs["attention_mask"].to(device),
                    mm_token_type_ids=inputs["mm_token_type_ids"].to(device) if "mm_token_type_ids" in inputs else None,
                )
                del meta_mm
                if positions is not None:
                    positions = positions.to(device=device)
            mask = inputs["attention_mask"].to(device)
            del inputs

            # 3) Stream 62 text decoder layers in BF16 (FP8 -> BF16 per layer on GPU)
            text_config._attn_implementation = "sdpa"
            with torch.device("meta"):
                model = Qwen3_5TextModel(text_config)
            model.layers = model.layers[: FEATURE_LAYER + 1]
            model.norm = nn.Identity()
            model.rotary_emb = Qwen3_5TextRotaryEmbedding(text_config).to(device=device)
            model.eval().requires_grad_(False)

            def _load_layer(i: int, layer: nn.Module, *args):
                interrupt()
                lp = f"{emb_prefix}layers.{i}."
                state = {}
                for key in layer.state_dict().keys():
                    name = lp + key
                    w = reader.get(name)
                    if w.dtype == torch.float8_e4m3fn:
                        scale = reader.get(name + "_scale_inv")
                        state[key] = _decode_fp8_block128(w, scale, device)
                    else:
                        state[key] = w.to(device=device, dtype=torch.bfloat16)
                layer.load_state_dict(state, strict=True, assign=True)
                del state
                if progress:
                    progress(i + 1, FEATURE_LAYER + 1)

            def _release_to_meta(mod, *hook_args):
                mod.to_empty(device="meta")
                return None

            for i, layer in enumerate(model.layers):
                layer.register_forward_pre_hook(partial(_load_layer, i))
                layer.register_forward_hook(_release_to_meta, always_call=True)

            hidden = model(
                inputs_embeds=embeds,
                attention_mask=mask,
                use_cache=False,
                return_dict=True,
                **({"position_ids": positions} if positions is not None else {}),
            ).last_hidden_state
            feature = hidden[0, start:].to(device="cpu", dtype=torch.bfloat16, copy=True)
    finally:
        if model is not None:
            try:
                model.to_empty(device="meta")
            except Exception:
                pass
        model = None
        embeds = None
        positions = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        reader.close()

    if not torch.isfinite(feature).all():
        raise ValueError("FP8 text encoder returned nonfinite features")
    log.info("MAGI2-INT4-Local: FP8->BF16 text features shape=%s (start=%d)", tuple(feature.shape), start)
    return feature
