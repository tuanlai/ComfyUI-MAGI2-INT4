# ComfyUI-MAGI2-INT4-Local

这是 [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) 的一个 **Fork**，在上游 `36e40a2`（2026-12-31）基础上为 **RTX PRO 6000 Blackwell 96 GB + 192 GB 内存** 的机器深度优化，主力权重是 **`MAGI-2-INT4-ConvRot`**（`convrot_w4a4`，228 GiB）。节点名与上游完全一致（共 22 个节点），现有 alisson 工作流 JSON 可直接使用。

> 详细的逐项改动记录、环境变量与踩坑说明见 [LOCAL_FORK_NOTES.md](LOCAL_FORK_NOTES.md)。模型权重不随仓库分发，使用须遵守 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)；本仓库只是代码 Fork，改的是节点代码。

## 相对 alisson 上游做了哪些改动

### 1. 原生 INT4-ConvRot 支持（`backend/pread_safetensors.py`）
- 在读取层把 `convrot_w4a4`（INT4 打包 + `weight_scale`）无损桥接成上游的 `asym_w4a8_int8` 契约：原始 `weight` 字节不变、`weight_s_channel = weight_scale`、共享全 1 `weight_s_rel`、codebook `[-8..7]`。
- 对拍验证反量化结果与原生 `convrot_w4a4` **bit-exact（max diff = 0.0）**；`fp8_convrot.py` 直接读取原始 INT4 字节与 `weight_scale`，不重读权重。

### 2. 跨任务全量驻留权重的 `_RESIDENT` 缓存（`backend/w4a8_ops.py`、`backend/pipeline.py`）
- 短片（≤ 7 万 tokens）默认预算：**VRAM 74 GiB + RAM 156 GiB**；长片（> 7 万 tokens）自动切到 **VRAM 55 GiB + RAM 138 GiB**，把显存留给激活与注意力。可用 `MAGI2_RESIDENT_VRAM_GB` / `MAGI2_RESIDENT_RAM_GB` 调整，或 `MAGI2_DISABLE_RESIDENT_DEFAULTS=1` 恢复上游预算逻辑。
- 权重缓存在模块级全局池里，不挂在 ComfyUI 节点输出上：改 seed、改提示词、中断重跑都不会丢缓存；`close()` 时只关线程和文件句柄，对 `mmap` 采用 `keep_mmap` 生命周期保护避免跨任务访问冲突。实测第二条任务起 **0 次读盘**。
- 40 层中 MoE 专家 9 层常驻显存 + 21 层常驻内存（长片档），非 MoE 权重全部常驻内存。
- **修复**: 从短片切到长片、`set_vram_cache_gb` 收紧预算时会主动淘汰多余的显存常驻层并 `empty_cache()`，彻底解决“先跑短片把显存灌到 74 GiB，再跑 20fps 15s 长片注意力预热 OOM”的问题（修复后长片峰值约 75–80 GiB）。

### 3. `FP8 Fast` 张量核计算档（新增，可选；内核改编自 [Work-Fisher/WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2)）
- Sampler 的 `speed_mode` 新增 **`FP8 Fast`**（默认仍是 `Exact`，原路径不动）：
  - **MoE 专家**：gate/up → SwiGLU → H256 旋转 + FP8 量化 → down → 路由加权原子累加，融合在 Triton 内核 `backend/fp8_convrot.py` 里（Triton 内核本体改编自 [WF-MAGI2 的 `backend/ada_fp8.py` / `grouped.py`](https://github.com/Work-Fisher/WF-MAGI2/tree/main/backend)，调度改写为适配本 Fork 常驻缓存的接口）；
  - **稠密线性**：INT4 码在加载时展开为 FP8，激活逐行量化后跑 `torch._scaled_mm`（cuBLASLt FP8 GEMM）。
  - 与常驻缓存、**DMD2 LoRA**、Grow、`cuDNN Fast` / `Spark` / `Sol Sparse` / `Similar` 全部兼容，不会像 WF-MAGI2 那样挂 LoRA 或开缓存就关注意力加速；遇到可恢复的算子异常自动回退原精确路径。
  - RAM 常驻层用双缓冲 pinned 暂存 + CUDA Event 异步 H2D 与计算重叠。
  - **音频/文本模态保护（修 bug）**：FP8 仅用于视频 token。`num_modality > 1` 的层只对 modality 0（video）走 FP8，modality > 0（AUDIO/TEXT，alisson 注释约 35× 激活离群值）保持精确 BF16 `_w4a16_linear`；`num_modality == 1` 的共享层按 `_cur_v_len` 拆分，`:v_len` 视频行走 FP8、音频/文本/参考尾部走精确 BF16。修复早期实现把所有模态统一 FP8 量化导致音频量化噪声变大、听感电子音变重/变粗糙的问题。
- **精度/确定性**：有损（激活 FP8 舍入 + TF32 旋转），同 seed 与 `Exact` 的 latent 余弦约 0.97–0.998；因 MoE down 使用 `atomic_add`，`FP8 Fast` 两次运行之间也会有约 0.976 的余弦抖动，`Exact` 则逐位可复现。要严格复现/挂 LoRA 建议留在 `Exact`。
- 环境变量：`MAGI2_FP8_EPB`（默认 64）、`MAGI2_FP8_LIMIT`（默认 32768）。

### 4. 采样器与 `20.0 fps`
- **吸收上游 UniPC2 BH2**（`backend/unipc_rf.py`）：`unipc2_bh2_shifted`（使用与 `euler` 完全一致的模型原生 shift 网格，二阶预测-校正）与 `unipc2_bh2_logsnr`（**低步数/挂 LoRA 易出重影，已弃用**）。不挂 LoRA 时用 `unipc2_bh2_shifted + 8 步` 可替代旧 16 步 Euler；支持断点续采保存/恢复 solver 状态、与 Grow/FP8 Fast 组合，并**修复了 Grow 放大步误重置音频求解器历史的问题**（只重置视频 solver）。
- **`fps` 下拉新增 `20.0`**：`[12.5, 20.0, 25.0]`，同时放开 `VALIDATE_INPUTS` 白名单。20fps 15s → 76 个视频 latent（301 帧）；20fps 5s → 26 个 latent（101 帧 ≈ 5.05s）。

### 5. `Sol Sparse` 重写为 [WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) 同款稀疏实现（长片提速）
- 旧版 `Sol Sparse` 默认 `tau=-4.0`（几乎全稠密）、无空间排序、无精确 sink 区，长片反而比 Spark 还慢。
- 新实现（`backend/attention.py` + `pipeline.py`）：
  - `tau=0.8`（可用 `MAGI2_SOL_TAU` 覆盖）；
  - 视频 token 按 latent `(T,H,W)` 做 **Morton 空间交织排序**；
  - 追加 **64 行零 K/V 虚拟 sink**（sink logit 均摊为 `bias - log(64)`）；
  - `sink_blocks` 与 `sink_q` 均覆盖 `[video_rows//64, ceil(total/64))`，首帧、音频、文本、参考图全部走精确计算；
  - pipeline 通过 `grid_shape` / `has_first_frame` ContextVar 每步（含 Grow 变尺寸）传布局。
- 性能数据统一见第 9 节与下文「实测结果」。

### 6. 注意力安全修复与其他后端（`backend/attention.py`）
- 新增精确 `cuDNN Fast`（cuDNN SDPA + LSE + softmax sink 修正），Windows 官方 PyTorch 无 FlashAttention 时避免慢速回退。
- **防崩修复**：本机 Windows Blackwell 上 `SageAttention` / `Kitchen Attention` 在 GQA（Hq=8/Hkv=1）会越界写坏显存，后续在 `t.to(dev)` 抛 `access violation 0xC0000005`；现全部安全重定向到精确 `cuDNN Fast`，`Spark` 最后一层和 `Similar` 前半段/最后一层也走 `cuDNN Fast`，`Flash H8` 同样重定向。
- **长序列（>65,536 rows）q/k_norm 模态权重修复**（`backend/native/transformer.py`）：长片分支里原先把按模态排序的 `wq_rows`/`wk_rows` 用序列下标 `a:b` 切片，但 q/k 已按 `src = inv_p[a:b]` 重排回序列顺序；视频 row 在两种顺序中恰好对齐，所以 5s 短片（<65k tokens，走短序列分支）和视频都正常；15s 20fps 长片（130k tokens）时 AUDIO/TEXT/REFERENCE row 会套错模态的 q_norm/k_norm 权重（4 个 `mm_layers` 的权重按模态不同，实测相差 8%–27%），造成音频电子音/粗糙。已改为 `wq_rows.index_select(0, src)` / `wk_rows.index_select(0, src)`，并与短序列标准公式逐元素验证一致（66,000 行测试中 video/audio/text/reference 四段 q/k/v 相对误差均为 0.0）。

### 7. 文本编码器与音频路径
- **FP8→BF16 高精度流式文本编码器**（`backend/text_fp8_bf16.py`）：逐层反量化 FP8 权重到 BF16，纯 PyTorch 计算，不依赖 HF kernels；参考图自动限制长边 ≤2048（`MAGI2_FP8_MAX_REF_EDGE`），显存峰值约 3 GiB，双参考文本编码约 22–27 s。
- **音频解码修复**：`ear_vae.pyt` 直接文件 / 扁平目录路径支持；`find_audio_stats` 支持子目录 `*/audio_latent_stats.safetensors`；`pipeline.py` 中音频解码路径改传 `audio_dir = audio_decoder_path`。

### 8. 上游新功能吸收（与工作流兼容，不移动已有 widget 位置）
1. **Grow / Small Start**：Sampler 的 `grow` 下拉（`Off` / `2 sizes` / `3 sizes`，默认 `Off`）与 `MAGI2SmallStart` 节点；`Wan2.2_VAE.pth` 像素路径放大，8 步 `3 sizes` = 1 步 50% → 5 步 75% → 2 步全尺寸。
2. **`MAGI2LongVideo`** 局部窗口注意力（精确 `cuDNN Fast` 执行，`speed_mode=Exact`）。
3. **`Similar` 注意力**：前半段步数与最后一层精确，后半段按 token 相似度稀疏。
4. **`MAGI2Refiner`**：一步放大 2 倍尺寸 + 25 fps，`text` 默认 `Same as the Sampler`（复用本地文本编码）；现已支持**单文件 INT8 ConvRot（6.53 GiB）/ BF16（12.56 GiB）+ 一步 LoRA 单文件（1.1 GiB）**，继续兼容原 `adapters.pt` 与分片目录；`_is_lora_name` 排除含 `refiner` 的文件避免误选到底模 LoRA 下拉。
5. **LoRA 首末步**：`first_step` / `last_step` 与前置短步长 16 步调度。
6. **完整解码器选项**：`Decode` 的 `video_decoder` 新增 `Wan2.2_VAE.pth`。

### 9. 性能优化：默认启用 WF 融合 mHC kernel + 去掉无谓显存清理（已明显快于 WF）
- **默认开启 `stream_kernels`**（WF 同源的 Triton 融合 mHC `pre` / `post` 内核；`MAGI2_STREAM_KERNELS` 默认值由 `0` 改为 `1`，设 `0` 可禁用）。旧的 PyTorch 分块 mHC 路径在 13 万 tokens 要花约 25–30s/步；融合内核逐项对拍相对误差约 **1.1e-4**、余弦 **1.0**（BF16 舍入级），attention/MLP 实际吃到的 branch input 相对误差 0.0。
- **修复显存清理开销**：原来每 4 层一次 `torch.cuda.empty_cache()` 加上 `tidy()` 以 `wanted_gb≈25.9GB` 请求“余量”，在 96GB 卡上每层都触发 `cudaFree`（单步 514 次、CPU 9.9s）。现在删除周期性 `empty_cache()`，`tidy()` 改为 `min(6.0, max(2.0, 0.05*rows/1000))`，只在空闲显存 <2–6GB 时清理；OOM rescue 路径保留。此改动只影响显存分配时机，不改变任何计算与数值。
- **实测（480×848、20fps 15s、FP8 Fast + Sol Sparse + UniPC2、Grow 3 sizes、约 129.7k tokens）**：
  - 全尺寸单步：优化前 **99.6–101.4s** → 优化后 **77.3–82.9s**（约省 20%）；峰值显存仍 **79.0–79.1 GiB**。
  - 完整 8 步（独立基准，冷启动）：`sampler.sample` 墙钟 **509.3s（8分29秒）**，其中 Step 1（冷加载）79.3s，Step 2–6 约 50–53s，VAE 放大 14.9s，Step 7/8 全尺寸 79.4/77.9s；峰值显存 79.10 GiB，输出 finite，shape `[48, 76, 53, 30]`。
  - 同配置 ComfyUI 整单实测（双参考）：**561s（9分21秒）**，优化前 **640s（10分40秒）**，整单节省 79s（约 12%）；对比 WF-MAGI2 同规格（热）10:20 快约 59s，比 WF 冷启动 11:43 快约 2分22秒。
- **对画质与高动态的影响**：
  - 融合 mHC 只把 logits 投影从 FP32 GEMM 换成“FP32 权重拆 high + low 两份 BF16 在 tensor core 累加”（约 16 bit 精度）：对拍 `h_post` rel 1.10e-4 / `h_res` 1.05e-4 / `post` 1.21e-4、cos 均为 1.0，误差比 BF16 自身舍入（eps≈7.8e-3）还小约 30 倍，branch input 逐元素一致；Sinkhorn 20 轮、eps、gate 公式均与原来一致。
  - 注意力（Sol Sparse 的 tau/sink/排序）、FP8 Fast 量化范围、UniPC2、seed、shift、Grow 尺寸调度、VAE 本次均未改动；没有降帧率、时间平滑或额外的时间维近似，不会系统性损伤高动态，也不会造成运动模糊或拖影。
  - 需如实说明：扩散采样对扰动敏感，同 seed 下优化前后的成片**不再逐像素一致**（1e-4 级扰动沿 8 步去噪轨迹略有展开，帧间细节/纹理会有些许不同），这是同一画质水平下的另一条采样轨迹，不是画质下降。若要严格对照旧路径，设 `MAGI2_STREAM_KERNELS=0`。

**刻意未吸收的上游内容**：EntroPack 相关（`mHC Cache`、slab 读取优化）、`keep_in_ram`（与全局常驻池冲突）、ROCm/AMD 适配、`advisor.py` 与前端监控 JS 修改。`stream_kernels`（融合 mHC pre/post）**默认已开启**（见第 9 节，设 `MAGI2_STREAM_KERNELS=0` 可关闭）；BF16 专家路径的 `executor_kernels.gate_up` 开关 `MAGI2_FUSED_GATEUP` 仍默认关闭。

---

## 实测结果

测试环境：**RTX PRO 6000 Blackwell 96 GB（SM120）、192 GB 内存、Windows**，ComfyUI 0.50、Python 3.13、PyTorch 2.11.0+cu130、triton-windows 3.6.0.post26、comfy-kitchen 0.2.45；模型 `MAGI-2-INT4-ConvRot`，文本编码 `text_encoder`（FP8→BF16 流式）。

### 1. 单算子真权重对拍

| 项目 | 余弦相似度 | 相对 L2 | 速度 |
|---|---:|---:|---|
| Dense FP8（`linear_qkv` 8192×6144→10240，与旋转基 BF16 参考） | **0.999645** | 0.0267 | FP8 1.79 ms vs BF16 GEMM 2.80 ms |
| MoE FP8 单头（S=16000, E=256, top-8） | **0.999519** | 0.0310 | 2.8 ms vs 预先解压好的 BF16 36.8 ms（**约 13×**） |

### 2. 当前主力配置端到端实测（480×848、20fps 15s、双参考、无 LoRA）

配置：`FP8 Fast` + `Sol Sparse` + `unipc2_bh2_shifted` 8 步 + `Grow 3 sizes` + `stream_kernels`（默认开），约 13 万 tokens。

| 项目 | 优化前（旧默认） | 当前默认 |
|---|---:|---:|
| 全尺寸单步（约 129.7k tokens） | 99.6–101.4 s | **77.3–82.9 s** |
| 75% 尺寸步（Grow 3 sizes） | 58.1–63.7 s | **49.8–52.6 s** |
| 完整 8 步采样 `sampler.sample`（独立基准，冷启动） | 573.5 s（步合计） | **509.3 s（8分29秒）** |
| ComfyUI 整单 `Prompt executed`（双参考） | 640 s（10:40） | **561 s（9:21）** |
| 峰值显存 | 78.6–79.1 GiB | **79.1 GiB** |

- 独立基准逐步墙钟：Step1 79.3s（冷加载）→ Step2 52.6 → Step3 49.8 → Step4 50.6 → Step5/6 约 50.1 → VAE 放大 14.9 → Step7 79.4 → Step8 77.9；层和 `[32.94, 49.25, 46.96, 48.0, 50.65, 47.58, 76.64, 74.92]s`，setup 30.0s；输出 finite，shape `[48, 76, 53, 30]`（301 帧 20fps）。
- 同机对照 `WF-MAGI2` 同规格（20fps 15s、8 步、无 LoRA、双参考、SAGE+SOL+FP8 全开）：热 **10:20** / 冷 **11:43**；本 Fork 整单 9:21 已快于 WF 热约 59 秒、冷约 2 分 22 秒。
- 测试提示词比用户实际提示词少约 1.4k tokens，影响约 1s 量级。

### 3. 精度、确定性与音频保护

- **`FP8 Fast` 有损**：同 seed 与 `Exact` 的 latent 余弦约 0.97–0.998；因 MoE down 使用 `atomic_add` 累加，`FP8 Fast` 两次运行之间也会有约 0.976 的余弦抖动（音频约 0.996），不是逐位确定。严格复现请用 `Exact`（逐位可复现）。
- **融合 mHC（`stream_kernels`）**：`h_post`/`h_res`/`post` 相对误差约 1.1e-4、余弦 1.0（BF16 舍入级），branch input 逐元素一致；默认开启后同 seed 与旧 mHC 路径不再逐像素一致，但无系统性画质或高动态损失（详见第 9 节）。
- **音频/文本模态保护**（修复 FP8 音频粗糙）：FP8 仅用于视频 token；`num_modality > 1` 层对 AUDIO/TEXT 走精确 BF16，`num_modality == 1` 层按 `_cur_v_len` 拆分。短篇对照（480×848、12.5fps、5s、8 步 UniPC2、Grow 3 sizes、seed 42）：`FP8 Fast+Sol` / `Exact+Sol` / WF 参考 的高频帧占比 0.0241 / 0.0237 / 0.0255，谱平坦度 0.1985 / 0.2055 / 0.2076，过零率 0.0555 / 0.0561 / 0.0685，立体声相关 0.9910 / 0.9866 / 0.9919；对照 WAV 在 `output/benchmarks/audio_U_*.wav`。
- **长序列（>65,536 rows）q/k_norm 模态权重修复**（15s 长片电子音根因）：66,000 行合成输入对拍短序列标准公式，video/audio/text/reference 四段 q/k/v 相对误差全部 0.0（详见第 6 节）。

### 4. 其他验证
- **官方 `execution.validate_prompt`**：全部现有工作流原样 `valid=True`；改为 `speed_mode="FP8 Fast"`、`fps=20.0`、`sampler_name="unipc2_bh2_shifted"` 组合后同样全部 `valid=True`。
- **20.0 fps 冒烟**：5s → 26 个视频 latent，解码 101 帧（5.05s），`FP8 Fast` 无回退；15s → 76 个视频 latent，解码 301 帧。
- **多任务 OOM 回归**：先跑短片灌满 74 GiB 显存常驻（12 层），再切 20fps 15s 长片，自动淘汰 3 层到 9 层（55 GiB 档），完整跑完不 OOM，峰值 75–80 GiB。

---

## 推荐配置速查

| 目标 | 配置 |
|---|---|
| 6 步 DMD2 LoRA 主力（短/中片） | `speed_mode=Exact`，`sampler_name=euler`，`scheduler=magi2_shifted`，`attention_backend=cuDNN Fast`（长片/长序列可换 **`Sol Sparse`** 或 `Spark`） |
| 无 LoRA 省时（短/中片） | **`sampler_name=unipc2_bh2_shifted` + `steps=8` + `speed_mode=Exact`**，`Grow=Off`，注意力 `cuDNN Fast` |
| 20fps 15s 长片（本机推荐组合） | `speed_mode=FP8 Fast`（或 `Exact`），`sampler_name=unipc2_bh2_shifted`，`steps=8`，**`grow=3 sizes`**，**`attention_backend=Sol Sparse`**，`spark_keep_percent=30`，`spark_warmup=Flash H8` |
| 高保真精修 | `speed_mode=Exact`，`attention_backend=cuDNN Fast`（`Sol Sparse`/`Spark` 为折中加速） |
| Refiner 一步放大 2× 到 25fps | 底片必须 **12.5 fps**；安装单文件 INT8 ConvRot 权重（6.53 GiB，推荐）或 BF16，以及一步 LoRA（1.1 GiB，`models/loras/`） |

**环境变量**：`MAGI2_RESIDENT_VRAM_GB`（默认 74）、`MAGI2_RESIDENT_RAM_GB`（默认 156；长片自动 55/138）、`MAGI2_FP8_EPB`（64）、`MAGI2_FP8_LIMIT`（32768）、`MAGI2_SOL_TAU`（0.8）、`MAGI2_STREAM_KERNELS`（默认 1；设 0 走旧 PyTorch mHC 路径）。

## 安装与工作流
- 将本目录放到 `ComfyUI/custom_nodes/ComfyUI-MAGI2-INT4-Local`（**不要用 alisson 原版覆盖**）。
- 模型权重、文本编码器、`Wan2.2_VAE.pth`、`ear_vae.pyt` 等按 [SETUP_GUIDE.md](SETUP_GUIDE.md) 和上游说明放置；本仓库不含权重。
- 自带示例：[r2v_int4_convrot_fp8_local.json](examples/r2v_int4_convrot_fp8_local.json)（R2V + DMD2 LoRA 6 步）、[t2v_int4_convrot_fp8_local.json](examples/t2v_int4_convrot_fp8_local.json)（文生视频 · 480×848 竖屏 · 20fps 15s · UniPC2 8 步 · FP8 Fast + Sol Sparse · Grow 3 sizes，本机推荐配置）；其余上游示例（`t2v_*`、`i2v_*`、`r2v_*`、`*_api.json`）保持兼容。
- 完整节点列表与提示词规范见上游文档：[docs/NODES.md](docs/NODES.md)、[docs/PROMPTS.md](docs/PROMPTS.md)、[ATTENTION.md](ATTENTION.md)。

## Credits / 致谢

本 Fork 只是站在这些项目肩上的代码修改版，特别感谢：

- **[Work-Fisher/WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2)** — 本 Fork 的 `FP8 Fast` 计算内核（[`backend/ada_fp8.py`](https://github.com/Work-Fisher/WF-MAGI2/blob/main/backend/ada_fp8.py) / `grouped.py` 中的 ConvRot FP8 稠密与 MoE 融合内核，已改编进 `backend/fp8_convrot.py`）以及新版 `Sol Sparse` 的稀疏调度设计（[`backend/clip_attention.py`](https://github.com/Work-Fisher/WF-MAGI2/blob/main/backend/clip_attention.py) 的 `sol_group` / `video_order`：`tau=0.8`、Morton 空间排序、64 行 sink、精确 sink blocks）均来自 WF-MAGI2，特此署名致谢。WF-MAGI2 自身是基于 MAGI-2 与 mesmerlord/ComfyUI-MAGI2Wrapper 的非官方修改版，遵循 MAGI Model Community License。
- **[alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI)** — 本 Fork 的直接上游与基线（节点、管线、INT4/QTIP 量化支持及 UniPC2、Grow、Refiner 等功能的来源）。
- **[SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)** — 原始 MAGI-2 模型与推理代码（`backend/native/` 的来源，MAGI Model Community License）。
- **[mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper)** — 上游 ComfyUI wrapper 的基础实现。
- **[Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)** — `sol_attn` / Spark 稀疏注意力与 W4A8 量化内核（`comfy_kitchen`）。
- **[woct0rdho/SageAttention](https://github.com/woct0rdho/SageAttention)** — 可选的 SageAttention Windows 构建（本 Fork 为防止 GQA 越界崩溃已重定向到精确 `cuDNN Fast`）。
- **[alisson-anjos/LatentFlow](https://github.com/alisson-anjos/LatentFlow)** — MAGI-2 权重量化工具。

## License
Non-commercial use only, under the MAGI Model Community License: [LICENSE](LICENSE), [NOTICE](NOTICE). 模型量化与上游代码来自 [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) 与 [LatentFlow](https://github.com/alisson-anjos/LatentFlow)。
