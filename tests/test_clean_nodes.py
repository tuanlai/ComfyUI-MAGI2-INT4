"""Tests for the clean V2 MAGI-2 nodes and TARA-style embedded live monitor (zero torch on import)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_pkg():
    sys.path.insert(0, str(ROOT.parent))
    name = "magi2_w4a8_clean_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _visible_and_advanced(cls):
    it = cls.INPUT_TYPES()
    vis, adv = [], []
    for sec in ("required", "optional"):
        for name, cfg in (it.get(sec) or {}).items():
            opts = cfg[1] if len(cfg) > 1 and isinstance(cfg[1], dict) else {}
            if opts.get("advanced", False):
                adv.append(name)
            else:
                vis.append(name)
    return vis, adv


def test_lazy_import_and_clean_registry():
    had_torch = "torch" in sys.modules
    mod = _load_pkg()
    assert not ("torch" in sys.modules and not had_torch)
    assert mod.WEB_DIRECTORY == "./web"
    assert (ROOT / "web" / "magi2_monitor.js").is_file()
    assert "MAGI2TimeEstimate" not in mod.NODE_CLASS_MAPPINGS
    assert not (ROOT / "backend" / "estimate.py").exists()
    for n in ("MAGI2LoadModel", "MAGI2EmptyLatent", "MAGI2Sampler", "MAGI2Decode"):
        assert n in mod.NODE_CLASS_MAPPINGS
        assert n in mod.NODE_DISPLAY_NAME_MAPPINGS
        assert mod.NODE_CLASS_MAPPINGS[n].CATEGORY == "MAGI-2"


def test_clean_nodes_keep_advanced_collapsed():
    mod = _load_pkg()
    vis_m, adv_m = _visible_and_advanced(mod.NODE_CLASS_MAPPINGS["MAGI2LoadModel"])
    assert vis_m == ["model", "ram_gb"]
    assert "vram_preset" in adv_m and "model_path_override" in adv_m and "direct_io" in adv_m

    vis_l, adv_l = _visible_and_advanced(mod.NODE_CLASS_MAPPINGS["MAGI2EmptyLatent"])
    assert vis_l == ["width", "height", "seconds", "fps", "batch_size", "first_frame", "vae", "guide_audio"]
    assert "vae_name" in adv_l

    vis_s, adv_s = _visible_and_advanced(mod.NODE_CLASS_MAPPINGS["MAGI2Sampler"])
    assert vis_s == ["model", "positive", "latent_image", "seed", "steps", "sampler_name", "scheduler", "speed_mode", "live_metrics"]
    assert "video_shift" in adv_s and "attention_backend" in adv_s and "ref_latents" in adv_s
    assert mod.NODE_CLASS_MAPPINGS["MAGI2Sampler"].INPUT_TYPES()["hidden"] == {"unique_id": "UNIQUE_ID"}

    vis_d, adv_d = _visible_and_advanced(mod.NODE_CLASS_MAPPINGS["MAGI2Decode"])
    assert vis_d == ["samples", "vae"]
    assert "video_decoder" in adv_d and "audio_decoder" in adv_d and "tile_size" in adv_d


def test_monitor_notify_safe_without_server():
    _load_pkg()
    from backend.monitor import gpu_vram_gb, notify

    notify("123", phase="running", step=1, steps=6, layer=10)
    cur, peak = gpu_vram_gb()
    assert cur is None or isinstance(cur, float)
    assert peak is None or isinstance(peak, float)


def test_legacy_nodes_still_present():
    mod = _load_pkg()
    for legacy in ("MAGI2W4A8BlockSwap", "MAGI2W4A8ModelLoader", "MAGI2W4A8EncodeFrame", "MAGI2W4A8Sampler", "MAGI2W4A8Decode"):
        assert legacy in mod.NODE_CLASS_MAPPINGS
        assert mod.NODE_CLASS_MAPPINGS[legacy].CATEGORY == "MAGI-2/legacy"
