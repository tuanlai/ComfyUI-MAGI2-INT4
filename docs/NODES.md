# Nodes

[Back to the README](../README.md)

New workflows use *Load Model*, *Text Encode*, *Empty Latent*, *Sampler* and *Decode*. The nodes under `MAGI-2/legacy` keep old workflows working.

| Node | Category | Purpose |
| --- | --- | --- |
| **`MAGI-2 · Memory & Swap`** | `MAGI-2/loading` | GPU preset (`Auto (Detect GPU)`, `8-12 GB`, `16 GB`, `24 GB`, `32 GB`, `Manual`), expert batching, token chunk, prefetch, `O_DIRECT` toggle, RAM/VRAM cache |
| **`MAGI-2 · Load Model`** | `MAGI-2/loading` | Auto-discovers single `.safetensors` files, `qtip_2bit_sharded/` or `w4a8_sharded/` under `models/diffusion_models` (or legacy `models/magi2`, plus optional external NVMe override) |
| **`MAGI-2 · Load LoRA`** | `MAGI-2/loading` | Optional LoRA from `models/loras`, connected between `Load Model` and `Sampler`; chain several to combine them |
| **`MAGI-2 · Text Encode`** | `MAGI-2` | Prompt encoding via built-in W4A8 `Qwen3.5-27B` (`0.90 GiB` VRAM, also supports R2V `references`) OR optional native ComfyUI **`Load CLIP`** wire (`clip`); auto-converts `@ImageN/@VideoN/@AudioN` tags (when `references` is connected) and official Enhancer JSON → Markdown |
| **`MAGI-2 · Prompt Formatter`** | `MAGI-2` | Optional helper node (pure Python, zero VRAM): converts Prompt Guide `@tags` to MAGI-2 slot labels, renders official Enhancer JSON captions to exact MAGI-2 Markdown, or combines 3-part prose blocks into a `STRING` |
| **`MAGI-2 · Prompt Batch`** | `MAGI-2` | Stack **1..16 distinct prompts** (split by `---`, blank line, or newline) into one `MAGI2_COND` (supports chaining via `cond_append` and optional native `CLIP`) — generates all prompts in **1 SSD pass!** |
| **`MAGI-2 · Reference Media (R2V)`** | `MAGI-2` | Add reference image, video (optionally with its own audio track), or standalone audio in chain order (`ref_1`, `ref_2`, ... / `figure_1`, `video_1`, `audio_1`) |
| **`MAGI-2 · Encode References (R2V)`** | `MAGI-2` | Encode chained R2V references via `Wan2.2_VAE.pth` (images/videos) and `EAR_VAE` (audio, 44.1 kHz) for `Sampler` |
| **`MAGI-2 · Encode First Frame`** | `MAGI-2` | Image-to-Video opening frame encoder using `Wan2.2_VAE.pth` |
| **`MAGI-2 · Sampler`** | `MAGI-2` | Joint video + stereo audio sampling with Triton grouped MoE, multi-prompt & `batch_size` (1..16 total clips), `cache_mode` (`Off` / `Fast` / `Turbo`), `attention_backend` (`Default` / `Flash H8` / `SageAttention` / `Sol Sparse` / `Spark`), 17 samplers / 9 schedulers + optional native **`SAMPLER`** & **`SIGMAS`** wires |
| **`MAGI-2 · Decode Video & Audio`** | `MAGI-2` | Tiled OOM-safe `TurboVAED` + `EAR_VAE` (`clip_index` for batches) outputting `(IMAGE, AUDIO, FLOAT fps)` straight into `CreateVideo` → `SaveVideo` |
| **`MAGI-2 · Decode Batch (All Clips)`** | `MAGI-2` | Decodes **every clip** from a multi-prompt or `batch_size > 1` run (loads `TurboVAED` & `EAR_VAE` once) and outputs ComfyUI lists straight into ONE `CreateVideo` → `SaveVideo` |

## Helpers in the new workflows

| Where | What it does |
| --- | --- |
| *Hardware Advisor* | Reads your card, RAM and models. **Apply to MAGI-2 Nodes** fills in the settings |
| *Sampler*, `lcm` | Jumps to the finished video at every step and adds new noise. Made for fast LoRAs with few steps. It keeps sound and video on their own schedules, also when you connect ComfyUI's *KSamplerSelect*. `euler` stays the recommended choice for the DMD2 LoRA |
| *Load Model*, *Load LoRA*: paths | `model_path_override` and `lora_path_override` take the full path of a file outside the ComfyUI folders. They are advanced inputs: show them from the node |
| *Sampler* panel | A moving preview after every step, and the expected time once you have made a first video. The preview uses the small decoder [lighttaew2_2](https://huggingface.co/lightx2v/Autoencoders) by LightX2V |
| *Load Saved Clip* | Opens a video that was saved in `output/magi2_saved` because decoding failed. Connect it to *Decode* |
| *Load Model*, `ram_gb` | 0 is automatic: it uses most of the RAM that is free |
| *Load LoRA*, `skip_layers` | `auto` leaves out layers 0, 1, 38 and 39 of the fast LoRAs, which cause coloured stains and dark pictures. `none` uses all layers |
| *Empty Latent*, `guide_audio` | Connect *Load Audio*: the video follows your sound. In our test, three drum hits landed within one frame of the sound |

`skip_layers`, the guide sound, the moving preview and the time estimate were inspired by [ComfyUI-MAGI2-Mamad](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad). The code here is our own.
