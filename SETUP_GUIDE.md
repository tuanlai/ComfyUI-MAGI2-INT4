# Setup guide

You only need this page if the [3 steps](https://github.com/alisson-anjos/MAGI-2-ComfyUI#start-in-3-steps) are not enough.

## Which version of the model?

**Take QTIP 2-bit.** Change only for one of these reasons:

| Reason | Version | Size | Download |
| --- | --- | ---: | --- |
| None: the recommended one | **QTIP 2-bit** | 128 GiB | `python download_models.py` |
| Low-end PC, little disk space or RAM | QTIP-1.5-Mix | 105 GiB | `python download_models.py --quant qtip15` |
| Low-end PC, slow SSD | Ternary | 115 GiB | `python download_models.py --quant lf-ternary` |
| Closest to the original, fast SSD | W4A8 | 256 GiB | `python download_models.py --quant w4a8` |

Every version also needs about 20 GB for the text encoder and the decoders.

- **QTIP-1.5-Mix** is a little softer. With the LoRA, use 8 steps.
- **Ternary** is called `lf_progressive/magi2_lf_non_moe_w6a8.safetensors` in the list of *Load Model*. It is made for low-end PCs: fine detail such as fur and fabric is softer and can show a woven pattern, and the LoRA can leave coloured bands. Use 16 steps without the LoRA.

## One file or a folder?

The commands above download a **folder** with many parts. Rather have **one single file**, with no folders or parts to deal with? Add `--format single`:

```bash
python download_models.py --format single                   # QTIP 2-bit, one file
python download_models.py --quant qtip15 --format single    # QTIP-1.5-Mix, one file
python download_models.py --quant w4a8 --format single      # W4A8, one file
```

The model is exactly the same. You need the folder **or** the file, not both. Ternary only comes as folders.

## Memory

Leave `ram_gb` in *MAGI-2 · Load Model* at 0: it then uses most of the RAM that is free. To set it yourself:

| Your RAM | `ram_gb` |
| --- | ---: |
| 32 GB | 8 |
| 64 GB | 40 |
| 128 GB | 100 |
| 256 GB | 160 |

With 256 GB of RAM, QTIP 2-bit fits completely, and nothing is read from the SSD after the first step.

Leave `vram_preset` at *Auto (Detect GPU)*. It keeps more room free for larger or longer videos, such as 1280×720.

## Folders

`download_models.py` puts everything here:

```text
ComfyUI/models/
├── diffusion_models/
│   ├── qtip_2bit_sharded/                     the model, the whole folder
│   └── audio_latent_stats.safetensors
├── text_encoders/
│   ├── qwen3.5_27b_w4a8_int.safetensors       reads the prompt
│   └── Qwen3.5-27B/                           its tokenizer and config files
├── vae/
│   ├── turbo_vae/                             makes the picture
│   ├── ear_vae/                               makes the sound
│   └── Wan2.2_VAE.pth                         only for pictures and references
└── loras/
    └── magi2_dmd2_v3_4-6step_WIP_g0042.safetensors   optional, for 6 to 8 steps
```

## The model on another SSD

```bash
python download_models.py --dir D:/magi2
```

This makes the same folders as above in `D:/magi2`, downloads the files into them and adds them to ComfyUI's `extra_model_paths.yaml`. After a restart, the model is in the list of *MAGI-2 · Load Model*. You never have to type a path in a node.

ComfyUI Desktop, or files that you moved by hand? Put these lines in `extra_model_paths.yaml` yourself:

```yaml
magi2_models:
    base_path: "D:/magi2"
    diffusion_models: diffusion_models
    text_encoders: text_encoders
    vae: vae
    vae_approx: vae_approx
    loras: loras
```

Restart ComfyUI afterwards.

Are all your files together in one folder, from an earlier download? That works too, no need to move them: write `magi2: .` in place of the five folder lines.

## Download by hand

Run these in the `ComfyUI` folder.

```bash
# The model
hf download Alissonerdx/MAGI-2-ComfyUI --include "qtip_2bit_sharded/*" "audio_latent_stats.safetensors" --local-dir models/diffusion_models

# The text encoder and its tokenizer
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors --local-dir models/text_encoders
hf download Qwen/Qwen3.5-27B --include "*.jinja" "*.json" "*.txt" --exclude "*.safetensors.index.json" --local-dir models/text_encoders/Qwen3.5-27B

# The decoders
hf download sand-ai/MAGI-2-TurboVAED --local-dir models/vae/turbo_vae
hf download earlab/EAR_VAE --include "pretrained_weight/ear_vae_44k.pyt" "*.json" "config/*" --local-dir models/vae/ear_vae
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir models/vae
```

For another version, replace `qtip_2bit_sharded` in the first command, for example with `qtip_15_mix_sharded` or `w4a8_sharded`.
