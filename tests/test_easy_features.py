"""skip_layers, the sound to follow, the moving preview, the time estimate and automatic RAM. Runs without a GPU."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import advisor, film, lora, pipeline, samplers, times  # noqa: E402


def test_reused_block_gives_the_same_result():
    from backend.w4a8_ops import chunked_hyper_post

    g = torch.Generator().manual_seed(0)
    state = torch.randn(1000, 4, 32, generator=g).to(torch.bfloat16)
    out, post, res = (torch.randn(*n, generator=g).to(torch.bfloat16) for n in ((1000, 32), (1000, 4), (1000, 4, 4)))
    with torch.no_grad():
        whole = chunked_hyper_post(state, out, post, res, chunk=4096)
        kept = chunked_hyper_post(state, out, post, res, chunk=64)
        reused = chunked_hyper_post(state, out, post, res, chunk=64, reuse=True)
    assert torch.equal(whole, kept) and torch.equal(whole, reused) and reused is state


def test_cache_leaves_room():
    from backend.pipeline import cache_that_fits as fit

    assert fit(21, 30.9, 15_400) == 21  # RTX 5090, 640x352, 5 s: as before
    assert 9 <= fit(21, 30.9, 61_600) <= 13  # 1280x720, 5 s
    assert fit(14, 23.3, 61_600) <= 6 and fit(14, 15.0, 61_600) == 0
    assert fit(21, 30.9, 61_600, clips=4) == 0
    longest = pipeline.longest_seconds
    assert 20 <= longest(30.9, 1280, 720, 12.5) <= 32 and longest(30.9, 640, 352, 12.5) > 30
    assert pipeline.memory_needed(61_600) < 30.9 < pipeline.memory_needed(227_000)


def test_skip_layers() -> None:
    assert lora.parse_layers("0,1, 38-39") == {0, 1, 38, 39}
    for wrong in ("a", "40", "5-2"):
        try:
            lora.parse_layers(wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong!r} was accepted")
    v3, v4 = ({"path": f"/x/magi2_dmd2_{v}.safetensors", "skip_layers": "auto"} for v in ("v3_g0042", "v4_g0040"))
    assert lora.layers_to_skip(v3, 1280, 720) == {0, 1, 38, 39}
    assert lora.layers_to_skip(v3, 640, 352) == lora.layers_to_skip(v4, 1280, 720) == {0, 1, 38, 39}
    assert lora.layers_to_skip({"path": "/x/my_style.safetensors", "skip_layers": "auto"}, 1280, 720) == set()
    assert lora.layers_to_skip({**v3, "skip_layers": "none"}, 1280, 720) == set()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dmd2_v3.safetensors"
        save_file({f"block.layers.{i}.mlp.down_proj.lora_{k}": torch.ones(2, 2) for i in (0, 1, 2, 38, 39) for k in "AB"}, str(path))
        spec = {"path": path, "strength": 1.0, "skip_layers": "auto"}
        assert len(lora.load_lora_entries(lora.for_size([{**spec, "skip_layers": "none"}], 640, 352))) == 5
        assert list(lora.load_lora_entries(lora.for_size([spec], 1280, 720))) == ["block.layers.2.mlp.down_proj"]
        assert lora.load_lora_entries(lora.for_size([{**spec, "skip_layers": "0-39"}], 640, 352)) == {}


def test_sound_stays() -> None:
    video, audio = torch.randn(4, 3, 2, 2), torch.randn(9, 64)
    guide = torch.randn(5, 64)
    seen, films = [], []

    def velocity(v, _sv, a, _sa):
        seen.append(torch.equal(a[0][:5], guide))
        return [torch.ones_like(v[0])], [torch.ones_like(a[0])]

    for name in ("euler", "dpmpp_2m"):
        _, out = samplers.run_comfy_sampler(
            velocity, [video], [audio], torch.tensor([1.0, 0.8, 0.4, 0.0]), 7.0, 3.0, None, name, None, 0, torch.device("cpu"),
            guide_audio=guide, film_cb=lambda step, x0: films.append((step, tuple(x0.shape))),
        )
        assert torch.equal(out[0][:5], guide) and not torch.equal(out[0][5:], audio[5:])
    assert all(seen) and films[0] == (1, (4, 3, 2, 2))

    made = torch.zeros(2, 8000)
    sound = {"waveform": torch.ones(2, 5000), "sample_rate": 44100}
    mixed = pipeline._with_guide_audio(made, sound, 44100)
    assert mixed.shape == made.shape and bool((mixed[:, :3900] == 1).all()) and bool((mixed[:, 5000:] == 0).all())
    assert pipeline._with_guide_audio(made, None, 44100) is made


def test_part_sizes() -> None:
    """A tight fit computes fewer experts at a time, also in the reader of the Ternary model."""
    import types

    from backend.w4a8_ops import StreamingMagi2Wrapper

    reader = types.SimpleNamespace(experts_per_batch=64, token_chunk=1024)
    wrapper = types.SimpleNamespace(experts_per_batch=64, token_chunk=1024, _prog_reader=reader)
    StreamingMagi2Wrapper.set_part_sizes(wrapper, 16, 512)
    assert {(w.experts_per_batch, w.token_chunk) for w in (wrapper, reader)} == {(16, 512)}


def test_lcm() -> None:
    """With a model that always knows the answer, LCM lands on it, and every step gets the right amount of noise."""
    import types

    want_v, want_a = torch.full((4, 3, 16, 16), 2.0), torch.full((400, 64), -3.0)
    first, guide = torch.full((4, 1, 16, 16), 5.0), torch.full((50, 64), 7.0)
    seen = []

    def velocity(v, sv, a, sa):
        seen.append((sv, float((v[0][:, 1:] - (1 - sv) * 2.0).std()), sa, float((a[0][50:] + (1 - sa) * 3.0).std())))
        assert torch.equal(v[0][:, :1], first) and torch.equal(a[0][:50], guide)
        return [(v[0] - want_v) / sv], [(a[0] - want_a) / sa]

    ksampler = types.SimpleNamespace(sampler_function=type("f", (), {"__name__": "sample_lcm"})())
    sigmas, runs = torch.tensor([1.0, 0.9, 0.6, 0.0]), []
    for name, override in (("lcm", None), ("euler", ksampler)):
        g = torch.Generator().manual_seed(1)
        start = [torch.randn(4, 3, 16, 16, generator=g)], [torch.randn(400, 64, generator=g)]
        v, a = samplers.run_comfy_sampler(
            velocity, *start, sigmas, 7.0, 3.0, first, name, override, 0, torch.device("cpu"), guide_audio=guide)
        assert torch.allclose(v[0][:, 1:], want_v[:, 1:], atol=1e-4) and torch.allclose(a[0][50:], want_a[50:], atol=1e-4)
        assert torch.equal(v[0][:, :1], first) and torch.equal(a[0][:50], guide)
        runs.append(list(seen))
        seen.clear()
    assert runs[0] == runs[1]
    for sv, noise_v, sa, noise_a in runs[0]:
        assert abs(noise_v - sv) < 0.05 and abs(noise_a - sa) < 0.05 and sa <= sv


def test_other_ssd() -> None:
    """--dir writes ComfyUI's own config once, and keeps what the person already has in it."""
    import tempfile

    import yaml

    import download_models as d

    with tempfile.TemporaryDirectory() as t:
        comfy, ssd = Path(t) / "ComfyUI", Path(t) / "my ssd"
        comfy.mkdir()
        assert not d._tell_comfyui(ssd, comfy)  # no ComfyUI there: only prints the lines
        (comfy / "main.py").touch()
        cfg = comfy / "extra_model_paths.yaml"
        cfg.write_text("mine:\n    base_path: /x\n    loras: l", encoding="utf-8")
        for folder in (ssd, ssd, ssd / "b"):
            assert d._tell_comfyui(folder, comfy, flat=folder != ssd)
        got = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        assert got["mine"] == {"base_path": "/x", "loras": "l"} and len(got) == 3
        assert got["magi2_models"] == {"base_path": ssd.as_posix(), **{f: f for f in d.FOLDERS}}
        assert got["magi2_models_2"] == {"base_path": (ssd / "b").as_posix(), "magi2": "."}
        ssd.mkdir()
        assert not d._is_flat(ssd)
        (ssd / "qtip_2bit_sharded").mkdir()  # an earlier download: stays as it is
        assert d._is_flat(ssd)
    assert d._name_in_list("qtip15", "sharded", "auto") == "qtip_15_mix_sharded"
    assert d._name_in_list("lf-ternary", "sharded", "auto") == "lf_progressive/magi2_lf_non_moe_w6a8.safetensors"


def test_film() -> None:
    import base64
    import io

    from PIL import Image

    def opened(url: str):
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))

    old = film.find_tiny_decoder, film._tiny_decoder
    try:
        film.find_tiny_decoder = lambda: None  # no file: rough colours
        url, sharp = film.film(torch.randn(48, 5, 22, 40), 12.5)
        assert not sharp and opened(url).n_frames == 5 and opened(url).size == (448, 246)
        assert opened(film.film(torch.randn(48, 1, 40, 22), 12.5)[0]).size == (246, 448)

        class Decoder(torch.nn.Module):  # frame t of the clip has the value t / 100
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

            def decode(self, x):
                first = int(round(x[0, 0, 0, 0, 0].item()))
                n = 1 + 4 * (x.shape[2] - 1)
                t = (torch.arange(n) + 4 * first).float() / 100
                return t.view(1, 1, n, 1, 1).expand(1, 3, n, 16, 16)

        film._tiny_decoder = lambda device: Decoder()
        x = torch.arange(17).float().view(1, 17, 1, 1).expand(48, 17, 4, 4)
        frames = film._sharp(x)
        assert torch.allclose(frames[:, 0, 0, 0], torch.arange(65) / 100)  # no frame missing or twice at the joins
        url, sharp = film.film(torch.zeros(48, 51, 4, 4), 25)
        assert sharp and opened(url).n_frames <= film._MAX_FRAMES
        film._tiny_decoder = lambda device: 1 / 0
        assert not film.film(x, 12.5)[1]  # a broken decoder does not stop the video
    finally:
        film.find_tiny_decoder, film._tiny_decoder = old


def test_times() -> None:
    with tempfile.TemporaryDirectory() as d:
        times._file = lambda: Path(d) / "sub" / "t.json"
        assert times.estimate("m", "Exact", 1000, 1, 6) is None
        times.record("m", "Exact", 1000, 1, 10, 100.0)
        assert times.estimate("m", "Exact", 1000, 1, 6) == 60 and times.estimate("m", "Exact", 2000, 1, 6) == 120
        assert times.estimate("other", "Exact", 1000, 1, 6) is None
        times._file().write_text("broken")
        assert times.estimate("m", "Exact", 1000, 1, 6) is None
    assert times.tokens(640, 352, 5, 12.5) == 17 * 40 * 22 and times.tokens(640, 352, 0, 12.5) == 880


def test_automatic_ram() -> None:
    old = advisor._detect_ram
    try:
        for total, free, want in ((128, 120, 91), (64, 58, 38), (32, 25, 5), (16, 12, 0), (80, 25, 5)):
            advisor._detect_ram = lambda t=total, f=free: (t, f)
            assert advisor.automatic_ram_gb() == want, (total, free, advisor.automatic_ram_gb())
    finally:
        advisor._detect_ram = old


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
