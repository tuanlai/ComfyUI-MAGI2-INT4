# Benchmarks

[Back to the README](../README.md)

## Memory presets

| GPU VRAM | `vram_cache_gb` | `experts_per_batch` | `token_chunk` | `tile_size` | `ram_cache_gb` | Recommended |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **8–12 GB** | `0` | `16` | `512` | `256` | `RAM - 16` | `640×352` |
| **16 GB** | `0` | `64` | `512` | `512` | `RAM - 16` | `640×352` / `896×512` |
| **24 GB** | `14` | `64` | `1024` | `512` | `RAM - 16` | `640×352` / `896×512` (`2` MoE layers in VRAM, peak `21.50 GiB`) |
| **32 GB** | `21` | `128` | `1024` | `0` | `RAM - 16` | `640×352` / `896×512` / `1280×720` (`3` MoE layers in VRAM, peak `28.33 GiB`) |

These presets were measured with W4A8 at `640×352`. Leave a few GiB of VRAM free: a full card can spill into system RAM and slow down a lot. For longer, larger or 25 fps videos, lower `vram_cache_gb`.

**Measured with QTIP 2-bit on an RTX 5090 (32 GB) with 80 GB RAM available, 16 steps, `Off (Exact)`, `Default` attention:**

| Video | `vram_cache_gb` / `ram_cache_gb` | Warm step | Denoising |
| --- | ---: | ---: | ---: |
| `640×352`, 12.5 fps, 5 s | `20` / `46` | `~27 s` | `9.1 min` (three slow steps included) |
| `640×352`, 25 fps, 5 s | `15` / `46` | `~36 s` | `10.0 min` |
| `640×352`, 25 fps, 8 s | `15` / `52` | `~48 s` | `14.0 min` |
| `896×512`, 25 fps, 5 s | `7` / `52` | `~63 s` | `17.4 min` |

### Single Images and Clips up to 30 s

- **Single image:** set `seconds` to `0` in `MAGI-2 · Sampler`, then connect the decoded images to `Save Image`. Sizes up to `2048×2048` look good. At 4K the scene repeats side by side.
- **Long clips:** `seconds` goes up to `30`. Write the prompt as timed shots, for example `Shot 1, 0 to 4 seconds: ...`. Clips above 15 s were tested less.

Measured with QTIP 2-bit on an RTX 5090 (32 GB) with 80 GB RAM, 16 steps, `Off (Exact)`, `SageAttention`, `ram_cache_gb=44`:

| Output | `vram_cache_gb` | Step | Total time |
| --- | ---: | ---: | ---: |
| 4 images, `1280×720` | `8` | `~34 s` | `10.0 min` (`2.5` each) |
| 4 images, `1920×1088` | `6` | `~46 s` | `13.2 min` (`3.3` each) |
| 2 images, `2048×2048` | `4` | `~45 s` | `12.7 min` (`6.4` each) |
| `640×352`, 12.5 fps, 15 s | `8` | `~41 s` | `11.7 min` |
| `640×352`, 25 fps, 15 s | `3` | `~70 s` | `19.2 min` |
| `896×512`, 12.5 fps, 15 s | `3` | `~72 s` | `19.6 min` |
| `448×256`, 12.5 fps, 30 s | `8` | `~42 s` | `11.8 min` |
| `640×352`, 12.5 fps, 30 s | `3` | `~70 s` | `19.5 min` |

## Verified Benchmarks (`640×352 @ 12.5 fps`, `5.0s` → `65 frames / 5.20s`, `top_k=8`)

| Profile / Run | Time | Peak VRAM | Host RAM (RSS / Peak) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`Qwen3.5-27B` W4A8 Text Encoder** | `5.0–14.0s` | **`0.90 GiB`** | `14.65 / 14.69 GiB` | Down from `49.30 GiB` BF16 (**54.7× less**), `cos = 0.9717` |
| **16 GB Zero-Cache (`vram=0G, ram=0G`)** | **`87.8s`/step** | **`7.86 GiB`** | **`5.61 / 14.69 GiB`** | Down from `200.8s` `mmap` (**`2.29×` faster**); tiled decode `1.44 GiB` |
| **16 GB Zero-Cache (`batch=4`, layer-shared)** | **`92.1s` total (`23.0s`/clip)** | **`7.86 GiB`** | `11.68 / 14.89 GiB` | **`3.83×`/clip** vs `batch=1` (`88.2s`), **`0.00 GiB` extra VRAM**, `v_cos=0.999590`, `a_cos=0.999123` |
| **24 GB Balanced (`vram=14G, ram=0G`)** | **`88.3s`/step** | **`21.50 GiB`** | `5.83 / 14.69 GiB` | `2` MoE layers resident in VRAM; decode `2.83 GiB` |
| **32 GB + 64 GB RAM (`vram=21G, ram=48G`)** | `87.8s` Step 1 · **`68.7s`/step** warm | **`28.33 GiB`** | `50.38 / 50.46 GiB` | `3` MoE layers in VRAM + `6` in RAM |
| **32 GB Fast (`vram=21G, ram=95G`, Exact)** | `87.8s` Step 1 · **`55.1–56.3s`/step** warm | **`28.33 GiB`** | `101.64 / 102.22 GiB` | `3` MoE layers in VRAM + `13` in RAM; decode `3.48 GiB` |
| **32 GB Fast — Full 16-Step (`cache_mode="Fast (1.5x)"`)** | **`11.5 min` (`688.7s`)** | **`28.33 GiB`** | `100.43 / 105.96 GiB` | **Denoising `11.1 min`** (`2.5×` faster vs `29.0 min` `mmap`); 5 skipped steps at `2.4–2.5s`, `audio_env_corr=0.9961`, visually sharp |
| **32 GB Fast — 10-Video Batch (`batch=10`, `Turbo (1.9x)`)** | **`48.5 min` (`4.8 min`/video)** | **`27.65 GiB`** | `88.77 / 106.93 GiB` | `vram=21G, ram=70G`; 5 skipped steps at `19.4–20.2s` (`1.9–2.0s`/clip); spoken English voice + SFX on all 10 clips ([samples](../SAMPLES.md)) |
| **96 GB Cached (`vram=78G, ram=90G`, `Turbo (1.9x)`)** | **`8.1 min`** denoise (`499.6s` total) | `82.89 GiB` | — | **`28.20 dB PSNR`, `0.8729 SSIM`, `0.9838` audio corr** (beats `Euler-10` `25.57 dB` / `0.8192 SSIM` for the same 10 SSD reads!) |
| **96 GB Cached (`vram=78G, ram=90G`, `Euler-10`)** | **`7.6 min`** denoise (`466.2s` total) | `82.89 GiB` | — | `25.57 dB PSNR`, `0.8192 SSIM`, `0.9907` audio corr |
| **96 GB Cached (`vram=78G, ram=90G`, Exact 16-Step)** | **`13.1 min`** denoise | `82.89 GiB` | `100.21 / 110.75 GiB` | `11` VRAM / `12` RAM; `92.1s` Step 1 · `44.3–46.2s`/step Steps 2–16 |
| **Tiled Decode (`tile_size=256`) + Stereo Audio** | `~10s` | **`1.44 GiB`** | `6.40 GiB` | Full-frame decode: `3.48–3.96 GiB`; frame-synced `44.1 kHz` stereo |

> **Batch `O_DIRECT` v2 + cross-layer head-0 prefetch:** 12 threads with 1 unified barrier per MoE head and CUDA Event ping-pong sync lifts measured streaming throughput from **`4.04 GiB/s` (`1,689 ms/layer`) → `5.10 GiB/s` (`1,337 ms` per 6.82 GiB MoE layer)**, bit-exact (`torch.equal=True`).
>
> **GPU Triton grouped MoE compute:** **`133.0 ms/layer`** (`8.31 ms/head`) on the full `17,079`-token sequence (**`18.72×`** faster than per-expert calls; bit-exact unpack `max_diff = 0.000000`).
