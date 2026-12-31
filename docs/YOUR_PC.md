# Your PC

Find your card, then your RAM. The nodes read both by themselves, so in most cases you change nothing.

## Which version?

| Card | 32 GB of RAM | 64 GB | 128 GB | 256 GB |
| --- | --- | --- | --- | --- |
| **12 to 16 GB** (RTX 4070, 4080, 5080) | QTIP-1.5-Mix or Ternary | QTIP-1.5-Mix | QTIP 2-bit | QTIP 2-bit |
| **24 GB** (RTX 3090, 4090) | QTIP-1.5-Mix or Ternary | QTIP 2-bit | QTIP 2-bit | QTIP 2-bit |
| **32 GB** (RTX 5090) | QTIP-1.5-Mix | QTIP 2-bit | QTIP 2-bit | QTIP 2-bit or W4A8 |

These are starting points; we tested the RTX 5090 most.

Commands, in the folder `ComfyUI/custom_nodes/MAGI-2-ComfyUI`:

| Version | Command |
| --- | --- |
| QTIP 2-bit, 128 GiB | `python download_models.py` |
| QTIP-1.5-Mix, 105 GiB | `python download_models.py --quant qtip15` |
| W4A8, 256 GiB | `python download_models.py --quant w4a8` |
| Ternary, 115 GiB | `python download_models.py --quant lf-ternary` |

Ternary is another choice for low-end PCs, with less fine detail. QTIP-1.5-Mix is the smaller download of the two.

## Why RAM matters

The model is larger than the memory of any home card. In every step, the part that does not fit in card memory and RAM comes from the SSD.

| Your RAM | What happens |
| --- | --- |
| 32 GB | Almost everything comes from the SSD. Its speed sets the pace |
| 64 GB | About a third of QTIP 2-bit stays in RAM |
| 128 GB | With a 24 to 32 GB card, almost all of QTIP 2-bit stays in memory. The SSD is hardly used after the first step |
| 256 GB | QTIP 2-bit fits completely. W4A8 fits for the most part |

Set `ram_gb` in *MAGI-2 · Load Model* as in the [setup guide](../SETUP_GUIDE.md#memory). Too much makes the PC slow.

## Times we measured

RTX 5090, 5 seconds at 12.5 frames per second, with sound. Reading a new prompt adds up to 20 seconds to some of these.

| Size | Steps | Version | RAM of the PC | Time |
| --- | ---: | --- | ---: | ---: |
| 640×352 | 6, with the LoRA | QTIP 2-bit | 188 GB | 3 min 13 s |
| 640×352 | 8, with the LoRA | QTIP-1.5-Mix | 106 GB | 2 min 57 s |
| 640×352 | 16 | QTIP 2-bit | 80 GB | 9 min |
| 1280×720 | 6, with the LoRA | QTIP 2-bit | 188 GB | 8 min 36 s |
| 1280×720 | 8, with the LoRA | QTIP-1.5-Mix | 106 GB | 9 min 28 s |

## Long videos at 1280×720

A video that does not fit on the card keeps a part of its working memory in RAM. *Auto* does this by itself; the video stays the same, but every step takes longer.

20 seconds at 1280×720 on an RTX 5090 with 80 GB of RAM took **34 min 39 s**:

| Setting | Value |
| --- | --- |
| Model | QTIP 2-bit |
| LoRA | DMD2 v3, strength 1.0 |
| Steps | 6, `euler`, `magi2_shifted` |
| Shift | video 7, audio 3 |
| `attention_backend` | `SageAttention`. With `Default`, a step takes almost twice as long |
| `vram_preset`, `ram_gb` | *Auto*, `0` |
| Size | 1280×720, 20 s, 12.5 fps |

This needs about 20 GB of free card memory and 11 GB of free RAM on top of the model. We have not tried it on a 24 GB card yet. Write the prompt as timed shots.

We have not timed other home cards yet. Do you have one? [Tell us your card, RAM, SSD and time](https://github.com/alisson-anjos/MAGI-2-ComfyUI/issues).

## A slow SSD

- Put the model on your fastest NVMe SSD: `python download_models.py --dir D:/magi2`
- Use the [6-step LoRA](../DISTILL_LORAS.md): fewer steps, less to read
- Make several videos in one run with [`t2v_multi_prompt_batch.json`](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/examples/t2v_multi_prompt_batch.json). They share what is read

A hard disk or a network drive is too slow.

## Windows

PyTorch for Windows usually comes without FlashAttention. The nodes notice this and use another attention: the same result, with little memory, but slower. Nothing to set.

Without Triton every step takes longer too. The console tells you if it is missing. Install it in the Python of your ComfyUI: `pip install triton-windows`. Read [its page](https://pypi.org/project/triton-windows/) first, because the version has to match your PyTorch.

## Out of memory

If the card fills up during a step, the nodes repeat only that step with less memory. If decoding fails, the finished video is saved in `output/magi2_saved`: open it with *MAGI-2 · Load Saved Clip* and connect it to *MAGI-2 · Decode*.

- **Card:** update the nodes and leave `vram_preset` at *Auto (Detect GPU)*. It chooses how much of the model stays on the card and how many experts are computed at a time, and the sampler panel shows both. `vram_cache_gb`, `experts_per_batch` and `token_chunk` count only with *Manual*. Still too much? Choose a smaller size or a shorter video
- **RAM:** close the browser and other large programs, or lower `ram_gb`
