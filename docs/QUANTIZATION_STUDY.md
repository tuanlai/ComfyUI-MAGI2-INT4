# MAGI-2 Quantization & Compression Study (2026)

> Empirical measurements on **`sand-ai/MAGI-2`** (`482B` total; `463.9B` routed MoE across `36` layers × `16` heads × `256` experts) combined with a 2025–2026 literature survey for consumer RTX GPUs (`3090 / 4090 / 5090`).

## 1. Key Architectural Facts
- **40 layers total:** 4 dense multimodal layers (`0, 1, 38, 39`) + **36 MoE layers** (`2..37`).
- **Non-MoE parameters:** `~18.1B` (`~9.1 GB` at W4, `~13.6 GB` at W6A8).
- **Routed MoE experts:** `36 × 16 × 256 = 147,456` experts (`96.2%` of the model = `927.7 GB` BF16).
  - Per head: `256` experts sharing `d_head = 512`, `d_expert = 2048`.
  - Per expert: `W_gate_up [4096, 512]` + `W_down [512, 2048]` = `3.15M` params (`6.29 MB` BF16).
- **Official Quality Bar:** `TARGET_W4A8_gs64` (`4.25 bpw`, `~255.5 GB` total).

## 2. Discovery #1 — MAGI-2 Experts Are ~99.8% Orthogonal & Full-Rank
Measured across 12 MoE heads spanning Layers `2` (early), `10` (middle), and `37` (late):

| Layer | Mean Pairwise Cos | `k-means K=8` Energy | Cross-Expert SVD `top_128` | Single Expert `W_gate_up` SVD `r=128` |
|---|---:|---:|---:|---:|
| **L2** (`H00–H15`) | `0.0006–0.0007` | `~3.2%` | `52.2–52.8%` | `43.6–45.8%` |
| **L10** (`H00, H05`) | `0.0016–0.0017` | `~3.5%` | `~53.5%` | `45.4–46.7%` |
| **L37** (`H00–H15`) | `0.0012–0.0014` | `~3.3–3.4%` | `54.2–54.8%` | `44.6–47.1%` |

**Implication:** In raw weight space, **expert clustering (`Centroid-Delta`), shared-basis SVD (`BitsMoE`), and low-rank residual tricks fail badly**:
- `BitsMoE_Shared2048_1024_C_INT4` (`2.33 bpw`, `~144.4 GB`): `cos = 0.718–0.848`
- `Baseline_Ternary_gs64` (`1.85 bpw`, `~116.4 GB`): `cos = 0.828–0.881`
- `Baseline_RTN_Lloyd2bit_gs64` (`2.25 bpw`, `~139.6 GB`): `cos = 0.892–0.924`

## 3. Discovery #2 — `Had256 + E8 Lattice + LDLQ` Matches/Beats `W4A8` at `-50 to -60 GB`
Using exact zero-bias E8 shell entropy (`N_E8(||v||²=2k) = 240·σ₃(k)`) and exact Cholesky `GPTQ/LDLQ` in the Hadamard-256 rotated basis with **per-row scales (`0.023 bpw`)** (saving `~13 GB` vs `gs=64` with `<0.0006` cosine loss):

| Method | Exact Bits | Est. Total GB | `L2 ht_l2 / cos` | `L10 ht_l2 / cos` | `L37 ht_l2 / cos` | Routing `top-8` Overlap (`L10`) |
|---|---:|---:|---:|---:|---:|---:|
| **`TARGET_W4A8_gs64`** *(bar)* | `4.250 b` | `255.5 GB` | `0.1168 / 0.9933` | `0.1143 / 0.9936` | `0.1322 / 0.9914` | **`90.03%`** |
| `Had256_MXFP4_E2M1_gs32` | `4.250 b` | `255.5 GB` | `0.1028 / 0.9947` | `0.1039 / 0.9946` | `0.1223 / 0.9925` | — |
| **`Had256_E8+LDLQ_s0.35`** | `3.596 b` | **`217.6 GB`** | **`0.0898 / 0.9960`** | **`0.0930 / 0.9957`** | **`0.1027 / 0.9948`** | — |
| **`Had256_E8+LDLQ_s0.40`** | **`3.407 b`** | **`206.7 GB`** | **`0.1027 / 0.9948`** | **`0.1063 / 0.9944`** | **`0.1177 / 0.9932`** | — |
| **`Had256_E8+LDLQ_s0.46`** | **`3.210 b`** | **`195.2 GB`** | `0.1181 / 0.9931` | `0.1222 / 0.9926` | `0.1354 / 0.9910` | **`89.48%`** |
| `Had256_E8+LDLQ_s0.72` | `2.593 b` | `159.4 GB` | `0.1866 / 0.9831` | `0.1932 / 0.9819` | `0.2142 / 0.9779` | `83.90%` |
| **`Had256_E8+LDLQ_s0.90`** | `2.297 b` | **`142.3 GB`** | **`0.2338 / 0.9739`** | **`0.2428 / 0.9718`** | **`0.2697 / 0.9657`** | **`80.40%`** |
| **`Had256_E8+LDLQ_s1.15`** | `1.987 b` | **`124.3 GB`** | **`0.3008 / 0.9579`** | **`0.3140 / 0.9543`** | **`0.3506 / 0.9440`** | **`75.58%`** |
| `Had256_E8_EXACT_s1.40` | `1.679 b` | `106.5 GB` | `0.3937 / 0.9316` | `0.3991 / 0.9300` | `0.4737 / 0.9052` | — |
| *(Ref)* `RTN_Lloyd2bit_gs64` | `2.250 b` | `139.6 GB` | `0.464 / 0.9097` | `0.415 / 0.9240` | `0.462 / 0.8924` | `66.00%` |
| *(Ref)* `Ternary_gs64` | `1.850 b` | `116.4 GB` | `0.587 / 0.8548` | `0.537 / 0.8732` | `0.577 / 0.8276` | `59.62%` |

### Practical Engineering Findings
- **Simple `2-tier` prefix coding** (no sequential rANS!) adds only **`+0.065–0.092 bpw` (`+3.7 to +5.7 GB`)** over ideal rANS (`s=0.46` → `200.4 GB`, `s=0.40` → `210.0 GB`, `s=0.90` → `145.7 GB`).
- **Naive fixed-ball `E8P` (`2.0–2.77 bpw`)** suffered severe Gaussian tail clipping (`ht_l2 = 0.45–0.80`) compared to shell-variable `E8 + 2-tier / tile-rANS`.
- **Asymmetric allocation helps:** giving `W_down` slightly higher precision (`s_dn ≈ 0.72–0.80 × s_gu`) lowers output error at the same total GB.
- **PCIe / RAM read volume per expert (`3.15M` params):** `BF16 = 6.29 MB`, `W4A8 = 1.67 MB (1.0×)`, `E8@3.21b = 1.26 MB (1.32×)`, `E8@2.30b = 0.90 MB (1.85×)`, `E8@1.99b = 0.78 MB (2.14×)`.
- **Fused Triton `FWHT-256` cost (measured on RTX A6000, BF16):** **`0.0155 ms`** (`4096×512`, **22.3×** faster than PyTorch) and **`0.0569 ms`** (`4096×2048`, **29.1×** faster than PyTorch), `max_err = 0.00775` — rotation overhead is essentially **zero** at inference time.

## 4. Real GPU Codec Validation — `EntroPack` (`Apache-2.0`, `E8 + tile-rANS`)
Measured directly on real `sand-ai/MAGI-2` BF16 experts (`E=64` per layer) using [`modelscope/entropack`](https://github.com/modelscope/entropack) `0.1.10` CUDA kernels (verified true serialized `state_dict` bytes, `actual_bpp`):

| Config | True Disk Bits | Est. Total GB | `L10 ht_l2 / cos` | `L2 ht_l2 / cos` | `L37 ht_l2 / cos` | Est. 464B Encode | GPU Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`TARGET_W4A8_gs64`** *(bar)* | `4.250 b` | `255.5 GB` | `0.1134 / 0.99364` | `0.1177 / 0.99316` | `0.1327 / 0.99131` | — | — |
| **`EntroPack 3.6b`** | `3.619 b` | **`218.9 GB`** | **`0.1003 / 0.99504`** | — | — | **`1.6 min`** | `319 GB/s` |
| **`EntroPack 3.4b`** | `3.418 b` | **`207.3 GB`** | **`0.1154 / 0.99346`** | **`0.1160 / 0.99343`** | **`0.1362 / 0.99075`** | **`1.6 min`** | `318 GB/s` |
| `EntroPack 3.2b (rdo2)` | `3.219 b` | `195.7 GB` | `0.1289 / 0.99187` | — | — | `23.5 min` | `306 GB/s` |
| **`EntroPack 3.0b`** | `3.018 b` | **`184.1 GB`** | `0.1538 / 0.98849` | — | — | **`1.5 min`** | `327 GB/s` |
| **`EntroPack 2.6b`** | `2.619 b` | **`160.9 GB`** | `0.2065 / 0.97968` | — | — | **`1.7 min`** | `333 GB/s` |
| **`EntroPack 2.3b`** | `2.317 b` | **`143.5 GB`** | **`0.2593 / 0.96860`** | **`0.2616 / 0.96858`** | **`0.2970 / 0.95626`** | **`1.5 min`** | **`337 GB/s`** |
| **`EntroPack 2.0b`** | `2.009 b` | **`125.6 GB`** | **`0.3242 / 0.95204`** | — | — | **`2.4 min`** | `303 GB/s` |

- **No extra Hadamard step needed:** `EP_raw` matches `EP_Had` (`0.1154` vs `0.1158`).
- **Real GPU decode speed:** `303–337 GB/s` (`~1.2 ms` for 64 experts = **`0.019 ms/expert`** on RTX A6000).
- **Full-model encode time:** **`~1.6 min` GPU compute** for all 463.9B routed experts (I/O-bound in practice).
- **`EntroPack 2.0b` (`125.6 GB`) beats `RTN 2-bit` (`139.6 GB`)** while being **14 GB smaller** and cutting error by **22%** (`ht_l2: 0.415 → 0.324`).
- **Single-slab PCIe H2D + GPU decode (`64` real experts, `W_gate_up`, RTX A6000):**
  - Serializes to **one single `uint8` tensor** (`entropack_quant_state`, `38.86 MB` per 64 experts; per-expert overhead is only `+0.0028 bpp`).
  - `BF16` H2D: **`35.12 ms`** · `W4A8` H2D only: **`8.18 ms`** · **`EntroPack 2.3b` H2D + decode: `5.07 ms`** (**`6.93×` faster than BF16**, **`1.61×` faster than W4A8 H2D alone**).

### `EntroPack + Block-LDLQ` & Full End-to-End Speed (`H2D + Decompress + BF16 GEMM`, `64E × 64 tok/E`)

| Config | True Disk Bits | Total GB | `no_ldlq l2 / cos` | **`+LDLQ l2 / cos`** | E2E Latency | vs BF16 / W4A8-lb |
|---|---:|---:|---:|---:|---:|---:|
| `BF16` | `16.000 b` | `936.8 GB` | `0 / 1.0000` | — | `33.65 ms` | `1.00× / —` |
| `TARGET_W4A8_gs64` | `4.250 b` | `255.5 GB` | `0.1134 / 0.99364` | — | `8.84 ms` *(no dq!)* | `3.81× / 1.00×` |
| **`EntroPack 3.6b`** | `3.619 b` | **`218.9 GB`** | `0.1003 / 0.99504` | — | **`8.82 ms`** | `3.82× / 1.00×` |
| **`EntroPack 3.4b`** | **`3.417 b`** | **`207.2 GB`** | `0.1154 / 0.99346` | **`0.1062 / 0.99447`** (`-8.0%`) | **`8.39 ms`** | **`4.01× / 1.05×`** |
| **`EntroPack 3.2b`** | `3.217 b` | **`195.6 GB`** | `0.1332 / 0.99134` | **`0.1232 / 0.99258`** (`-7.5%`) | — | — |
| **`EntroPack 3.0b`** | `3.017 b` | **`184.1 GB`** | `0.1538 / 0.98849` | **`0.1427 / 0.99010`** (`-7.2%`) | **`7.53 ms`** | **`4.47× / 1.17×`** |
| **`EntroPack 2.6b`** | `2.618 b` | **`160.9 GB`** | `0.2065 / 0.97968` | **`0.1941 / 0.98195`** (`-6.0%`) | — | — |
| **`EntroPack 2.3b`** | **`2.317 b`** | **`143.5 GB`** | `0.2593 / 0.96860` | **`0.2475 / 0.97102`** (`-4.6%`) | **`6.07 ms`** | **`5.55× / 1.46×`** |
| **`EntroPack 2.0b`** | **`2.009 b`** | **`125.6 GB`** | `0.3242 / 0.95204` | **`0.3155 / 0.95342`** (`-2.7%`) | **`5.34 ms`** | **`6.30× / 1.65×`** |

> `EntroPack 3.4b + LDLQ` (`207.2 GB`) strictly beats `W4A8` (`255.5 GB`) on **quality, size (`-48.3 GB`), AND real end-to-end streaming latency** (even against a W4A8 lower bound that excludes dequantization!).

## 5. 2025–2026 Literature Shortlist (Ranked for MAGI-2-ComfyUI)

1. **`REAP` Expert Pruning (ICLR 2026, [arXiv:2510.13999](https://arxiv.org/abs/2510.13999), [CerebrasResearch/reap](https://github.com/CerebrasResearch/reap)) + `Had256_E8+LDLQ`**
   - Breaks past the weight-space Shannon limit via router-weighted activation pruning (`router_logit × ||expert_out||₂`).
   - **Critical MAGI-2 rule:** calibrate saliency **separately for video, audio, and text modalities** across diffusion timesteps (`S²Q-VDiT`, [arXiv:2508.04016](https://arxiv.org/abs/2508.04016)) so audio/text VIP experts are never dropped!
   - Potential: `s=0.46` (W4A8 quality) drops from **`195 GB → ~117–137 GB`** (at 30–40% pruning) or `s=0.90` from **`142 GB → ~85–100 GB`**.
2. **`MC-MoE` Mixed-Bit Allocation ([arXiv:2410.06270](https://arxiv.org/abs/2410.06270), [Aaronhuang-778/MC-MoE](https://github.com/Aaronhuang-778/MC-MoE))**
   - Uses `Had256_E8+LDLQ`'s continuous scale `s ∈ [0.40, 1.15]`: assigns `3.2–3.4 bpw` to high-router-mass experts and `~2.0 bpw` to tail experts.
3. **`EntroPack` Tile-rANS GPU `E8` Decoder (ModelScope 2026, [arXiv:2609.34185](https://arxiv.org/abs/2609.34185), [modelscope/entropack](https://github.com/modelscope/entropack))**
   - Literally **row-normalized `E8` + fused GPU tile-rANS** for diffusion transformers (**only `+7.7%` latency vs BF16**!). Direct drop-in kernel architecture for MAGI-2's `Had256_E8`.
   - Related kernel patterns: `DFloat11` ([arXiv:2504.11651](https://arxiv.org/abs/2504.11651), 2-phase SRAM LUT) and `ZipServ` ([arXiv:2603.17435](https://arxiv.org/abs/2603.17435), fused register decode-GEMM).
4. **24D Leech Lattice `LLVQ / Tetra` (Qualcomm AI 2026, [arXiv:2603.11021](https://arxiv.org/abs/2603.11021), [pjmalandrino/llvq-tetra](https://github.com/pjmalandrino/llvq-tetra)) & `QTIP` ([arXiv:2406.11235](https://arxiv.org/abs/2406.11235))**
   - Best pure-VQ upgrades over 8D `E8` specifically in the `2.0–2.5 bpw` regime (`Tetra`: 64-state Golay trellis + 16 KiB shared table).
5. **Block-Rotated `MXFP4` / `NVFP4` (`MR-GPTQ`, [arXiv:2509.23202](https://arxiv.org/abs/2509.23202), [IST-DASLab/qutlass](https://github.com/IST-DASLab/qutlass))**
   - RTX 5090 (`sm_120`) only for native FP4 Tensor Core throughput (~4× end-to-end). On RTX 3090/4090, `Had256_E8+LDLQ` wins on both size and quality.

## 6. Methods Explicitly Ruled Out for MAGI-2 MoE Weights
- **Expert clustering / `Centroid-Delta`:** experts are `99.8%` orthogonal (`cos = 0.0006–0.0017`).
- **`BitsMoE` / `D²-MoE` / `SVD-LLM` on routed experts:** full-rank (`r=128` captures only `~45%` energy).
- **Ternary (`1.60 bpw`):** high error (`ht_l2 = 0.537–0.587`), poor routing stability (`59.6%`).
- **Fixed-ball `E8P` (`2.0–2.77 bpw`):** severe Gaussian tail clipping without shell/variable-rate coding.
- **1D scalar `PolarQuant/HLWQ/FP3`:** lack 8D/24D sphere-packing gain.
