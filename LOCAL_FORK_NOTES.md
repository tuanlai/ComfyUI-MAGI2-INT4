# ComfyUI-MAGI2-INT4-Local（本机专用 Fork 说明）

## 第二轮吸收（`b607833` → `36e40a2`，共 37 个上游新提交中的精选）

1. **UniPC2 BH2 二阶采样器**（新文件 `backend/unipc_rf.py`，已加入 `sampler_name` 下拉）：
   - **`unipc2_bh2_shifted`（推荐）**：使用与 `euler` 完全相同的 `magi2_shifted` shift 时间网格（含 `first_step` 延迟 LoRA 的短步长预热时间网格，已验证与普通 Euler 逐位一致），但更新公式从 Euler 一阶改为二阶 UniPC BH2 预测-校正。
   - **适用场景**：**不挂 LoRA 时可用 8 步 UniPC2 替代原来的 16 步 Euler**（上游已将其设为无 LoRA 工作流默认，模型前向次数直接减半）；挂 DMD2 LoRA 时官方建议用 `euler` 或 `unipc2_bh2_shifted`（保持 `scheduler = magi2_shifted`）。
   - **`unipc2_bh2_logsnr`（谨慎使用）**：LogSNR 独立时间网格（从纯噪声 sigma=1 到 0），作者实测在低步数（尤其 4 步）或挂 DMD2 LoRA 时会出现肢体/躯干重影（ghosting），上游已在示例工作流中弃用它，只保留在列表里供对比。
   - **组合兼容**：与 `grow`（Grow 放大步仅重置视频求解器历史、保留连续的音频求解器历史——修正了上游把音频求解器也一并重置的小瑕疵）、断点续采（保存/恢复 `solver.state`）、多 clip 批次、`FP8 Fast`、`cuDNN Fast`/`Spark` 注意力均可组合。`sampler_name` 默认值保持 `euler` 不变，不打乱旧工作流。
2. **Refiner 单文件 INT8/BF16 与一步 LoRA 单文件支持**（`backend/refiner.py`、`backend/refiner_quant.py`、`build_refiner.py`）：
   - 支持单文件 `magi2_refiner_int8_convrot.safetensors`（约 6.53 GiB，作者 17 帧对比与 BF16 PSNR 52 dB 几乎无损，内存占用减半）或 `magi2_refiner_bf16.safetensors`（约 12.56 GiB），也继续支持原 `refiner/` 分片目录（同目录单文件与分片并存时优先只读 `index.json` 指定的分片并防止混读报错）。
   - 一步 LoRA 支持单文件 `magi2_refiner_distill_1step_lora.safetensors`（约 1.1 GiB，放 `models/loras/`）或原 `adapters.pt`；`Load LoRA` 下拉的 `_is_lora_name` 已排除含 `refiner` 的文件，防止 Refiner LoRA 被误选到底模上。
   - 镜像下载（已实测 HTTP 200 可直下，`Alissonerdx/MAGI-2-ComfyUI` HF 仓库）：
     - 权重（二选一）放 `models/diffusion_models/magi2_refiner/`：
       - `https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/magi2_refiner/magi2_refiner_int8_convrot.safetensors`（推荐 INT8，省内存）
       - `https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/magi2_refiner/magi2_refiner_bf16.safetensors`
     - 一步 LoRA 放 `models/loras/`：
       - `https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_refiner_distill_1step_lora.safetensors`
   - 注意：Refiner 输入必须是 **12.5 fps** 采样的成片（节点会把帧率翻倍到 25fps），若你的底片用了 `20.0 fps` 采样，需要重采样回 12.5fps 才能直接进 Refiner（或先用 `20.0 fps` 直出）。

**本轮未吸收**：EntroPack `mHC Cache`（`mhc_cache.py`，仅限 EntroPack 格式权重，8 步实测只快约 9.7%–12.6%，且作者观察到前景雪花减少、毛发/运动细节变软，还不能挂 LoRA/Grow）、EntroPack 0.2.10 读盘 slab 优化（仅限 EntroPack）、Grow 的 Latent Upscaler（上游 0.2.7 加入后自己在 0.2.8 又删掉了，确认 `Wan2.2_VAE.pth` 像素路径才是正解）、ROCm/AMD 支持文件与 Advisor 改动。

## 本地新增：FP8 Fast 张量核引擎与 20.0 fps（在常驻缓存 / LoRA / Grow 之上自由组合）

- **`speed_mode` 新增 `FP8 Fast` 档**（默认仍是 `Exact`，原无损路径一字未改）：
  - 选用 `FP8 Fast` 时，MoE 专家（gate/up → SwiGLU → H256 旋转 + FP8 量化 → down → 路由加权 FP32 原子累加）走 Triton 融合 FP8 张量核内核；稠密线性投影（`convrot_w4a4` 原始 INT4 原位展开为 FP8 码 + 激活逐行 FP8 量化 + cuBLASLt `_scaled_mm`）走 FP8 GEMM。
  - 内核实现位于自包含模块 `backend/fp8_convrot.py`（改编自 [Work-Fisher/WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) 的 ConvRot FP8 内核 `backend/ada_fp8.py`/`grouped.py`，并针对本 Fork 缓存结构重写调度；致谢见 README）。
  - **跨步块缓存保持关闭**（内部 `cache_mode = "Off (Exact)"`），因此可与 **跨任务权重常驻缓存（VRAM 常驻切片零拷贝直算；RAM 常驻权重双缓冲异步入显存与计算重叠）、DMD2 LoRA（挂在线性层外层自动叠加 LoRA 增量）、Grow（先小后大）、`cuDNN Fast` / `Spark` / `Similar` 注意力** 任意叠加——不像 WF-MAGI2 那样挂 LoRA 或开常驻缓存就关闭注意力加速。
  - **有损近似说明**：激活转 FP8（e4m3）与旋转 TF32 计算有约 1–3% 逐层舍入（真权重单算子余弦 `cos≈0.9995–0.9996`），同 seed 下成片细节/声音可能与 `Exact` 不完全一致；追求严格无损请用 `Exact`。长序列下若遇到可恢复的算子异常会自动关闭对应分支（`self._fp8_moe_disabled` / `self._fp8_dense_disabled`）并无缝回退到精确路径；显存不足（OOM）仍按正常 OOM 处理。
  - **已修复音频瑕疵 bug**：早期 `FP8 Fast` 的 `_make_w4a8_linear` 对 `num_modality > 1` 的所有模态（含 AUDIO/TEXT）都启用了 `DenseFP8`，且 `num_modality == 1` 整段输入直接 FP8，绕过了 alisson 原版对音频/文本模态（约 35× 激活离群值）强制走 `_w4a16_linear` 精确 BF16 的保护。现改为：仅视频 token 走 FP8；`num_modality > 1` 时 modality > 0 一律 `_w4a16_linear`；`num_modality == 1` 时按 `_cur_v_len` 拆分，视频行走 FP8、尾部音频/文本/参考走 `_w4a16_linear`；无法判定模态拆分时整段回退原安全路径。
  - 音频验证（用户原提示词/参考图，480×848、12.5fps、5s、8 步 UniPC2、Grow 3 sizes、seed 42）：修复后 `FP8 Fast+Sol` 音频指标（hf_frame 0.0241、flatness 0.1985、zcr 0.0555、stereo corr 0.9910）与 `Exact+Sol`（0.0237 / 0.2055 / 0.0561 / 0.9866）一致并优于 WF 参考（0.0255 / 0.2076 / 0.0685 / 0.9919）；`UniPC2` 本身比 `Euler` 更干净（hf_frame 0.0275 vs 0.0349）。对照 WAV：`output/benchmarks/audio_U_{A_Euler_Exact_cudnn,B_UniPC2_Exact_cudnn,C_FP8_UniPC2_Sol,D_Exact_UniPC2_Sol,E_BEFORE_FP8_UniPC2_Sol}.wav`。
  - 可调环境变量：`MAGI2_FP8_EPB`（每批外层专家数，默认 64）、`MAGI2_FP8_LIMIT`（单批最大行数，默认 32768）。RAM 常驻层通过常驻页锁定（pinned）双缓冲暂存槽 + CUDA Event 异步 DMA 与当前流计算重叠。
  - **重要：同 seed 非逐位可复现**：MoE down 投影采用 `tl.atomic_add` FP32 原子加散射累加，浮点求和顺序每次运行略有不同，经扩散多层迭代放大后，**同 seed 两次 `FP8 Fast` 的视频 latent 余弦约 0.976（音频约 0.996）**。`Exact` 路径则是完全确定（bit-exact 复现）。介意精确复现或后期局部重绘对齐请用 `Exact`。
- **`fps` 下拉新增 `20.0`**：`[12.5, 20.0, 25.0]`，默认仍为 `12.5`（不打乱旧工作流），同时放开了 `MAGI2EmptyLatent` 与 legacy Sampler 的 `VALIDATE_INPUTS` 白名单。20 fps 下 5 秒对应 26 个视频 latent 帧（解码 101 帧 ≈ 5.05s），15 秒对应 76 个视频 latent 帧（与 WF-MAGI2 原生 20fps 完全一致）。
- 已通过 ComfyUI 官方 `execution.validate_prompt` 验证：3 份现有工作流 JSON 原样 `valid=True`，改为 `speed_mode="FP8 Fast"` + `fps=20.0`（以及叠加 `sampler_name="unipc2_bh2_shifted"`）后同样全部 `valid=True`。

#### `Sol Sparse` 重写为 WF-MAGI2 同款稀疏调度（长片新提速点）
- 旧版 `Sol Sparse` 调用 `ck.sol_attn` 时默认 `tau=-4.0`（几乎把所有 key 块都送进精确计算）且没有 token 空间排序和精确 sink 区，导致 20fps 15s 长片比 Spark 还慢（实测 12:07 vs 10:45）。
- 现已按 [Work-Fisher/WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) 的 `ClipAttention.sol_group` / `video_order` 重写（`backend/attention.py` + `pipeline.py`）：
  - 默认 `tau=0.8`（可用环境变量 `MAGI2_SOL_TAU` 覆盖）；
  - 视频 token 按 latent 网格做 **Morton 空间交织排序**（`_sol_order` 缓存），首帧（I2V）、音频、文本、参考图 token 排在后面；
  - 在末尾追加 **64 行零 K/V 虚拟 sink**，把 sink logit 分摊到 64 行（`bias - log(64)`）；
  - `sink_blocks` 与 `sink_q` 均设为 `[video_rows//64, ceil(total/64))`，首帧/音频/文本/参考及 sink 区全部走精确计算；
  - pipeline 通过新增的 `grid_shape` / `has_first_frame` ContextVar 每步（含 Grow 各尺寸）传递当前 latent 网格与首帧标志；无布局信息时回退全精确，保证单元测试与小调用正确。
- 本机实测（480×848 20fps 15s、8 步 UniPC2、FP8 Fast、Grow 3 sizes，seed 42）：新版 Sol Sparse 采样 585.5s（冷启动；含 Step 1 约 40s 读盘），热启动预计约 9 分 05 秒采样；全尺寸步 **94.1s**（旧 Sol 132–135s，Spark 106–109s），75% 尺寸步 60s（Spark 57s），Step 2 精确预热 60s（Spark 76.5s）。13 万 tokens 注意力算子级：新 Sol 0.48s/layer vs Spark 0.52–0.54s/layer。图像/音频输出正常、无回退。
- 建议：**长片 20fps 15s 优先用 `attention_backend = "Sol Sparse"`**（新版已与 WF 的 SOL 同源），会更稳地快过 Spark；短文 / 要求首尾严格时仍可选 `cuDNN Fast` 或 `Spark`。

#### 长序列（>65,536 rows）q/k_norm 模态权重错位修复（15 秒长片电子音根因）
- 现象：5 秒短片音频正常，15 秒 20fps（约 13 万 tokens）音频出现明显电子音/粗糙；与 FP8/UniPC2/Sol 后端无关（Exact+Euler 也会出现），短于 65,536 rows 时不复现。
- 根因：`backend/native/transformer.py` 的 `Attention.forward` 长序列分支（`long_seq = rows > 65536`）把 q/k 按 `src = inv_p[a:b]` 重排为序列顺序后做 RMSNorm，但权重切片用了**模态排序顺序**的 `wq_rows[a:b]` / `wk_rows[a:b]`（正确应为 `wq_rows.index_select(0, src)` / `wk_rows.index_select(0, src)`）。由于 `VIDEO=0` 模态排在最前，视频 row 的两种顺序恰好对齐；AUDIO/TEXT/REFERENCE row 则错拿到 VIDEO 模态的 q_norm/k_norm 权重（实测 `mm_layers` [0,1,38,39] 的权重模态间相差 8%–27%），只在长片触发。
- 修复：已改为按 `src` 索引对应模态权重；用 66,000 行合成测试对拍短序列标准公式，修复后 video/audio/text/reference 四段 q/k/v 相对误差全部为 0.0（修复前 audio/text/reference 三段错位）。

#### 性能优化（默认启用 WF 融合 mHC kernel + 清理策略）
- 根因剖析（13 万 tokens 全尺寸单步）：旧版 `sol_attn` ~19.6s、`_grouped_fp8_kernel` ~8.2s；`chunked_hyper_pre/post` 的 PyTorch 逐元素/bmm/einsum 约 25–30s；每 4 层 `torch.cuda.empty_cache()` + `tidy(wanted_gb≈25.9GB)` 触发每层 cudaFree（单步 514 次，CPU ~9.9s）；MoE RAM→pinned CPU 拷贝 ~8s（内存带宽限制 19GB/s，多线程无益）。
- 已做：`w4a8_ops.py` 中 `_USE_STREAM_KERNELS` 默认 `os.environ.get("MAGI2_STREAM_KERNELS","1")=="1"`（Triton 融合 `stream_kernels.pre/post`）；删除 `_wrapped` finally 里每 4 层的 `torch.cuda.empty_cache()`；`tidy(self.device, wanted_gb=min(6.0, max(2.0, 0.05*rows/1000)))` 只在真正缺显存时清理。
- 精度：`stream_kernels.pre/post` 对拍 PyTorch 原公式 rel≈1.1e-4、cos=1.0（BF16 舍入级）。
- 实测（480×848 20fps 15s 129.7k tokens，FP8 Fast+Sol Sparse+UniPC2）：全尺寸单步 101.4→77.3–82.9s；完整 8 步 `sample` 509.3s（8m29s，冷启动 Step1 79.3s，逐步层和 `[32.94,49.25,46.96,48.0,50.65,47.58,76.64,74.92]`，放大 14.9s）；峰值显存 79.1 GiB，输出 finite。整单估算冷 ~9:14 / 热 ~8:30，优于 WF 10:20。

#### 本机真机实测结论（RTX PRO 6000 Blackwell，848×480 双参考，常驻预算短片 74/156 GiB、长片 55/138 GiB）

**公平同进程热态对比（Triton 磁盘编译缓存已热、常驻层已灌满 12 VRAM + 24 RAM）**：
- 无 LoRA 4 步（`cuDNN Fast` 无损注意力，35,441 tokens）：`Exact` **132.09s**（末步纯层计算 29.71s） vs `FP8 Fast` **132.08s**（29.94s）——**完全打平（1.00x）**。原因是 Fork 原有的 BF16 Triton 分组 MoE 本身已高度优化，FP8 专家省下的 GEMM 时间被独立的激活旋转/量化/缩放核与 LoRA 外的非专家开销抵消。
- DMD2 LoRA 6 步（`cuDNN Fast`，`EPB=64`）：`Exact` **215.74s** vs `FP8 Fast` **216.76s**（0.995x，墙钟打平；末步纯计算 FP8 略快 31.07 vs 32.39s）。但 LoRA 下 FP8 扰动使轨迹偏移更明显（视频余弦约 0.85–0.91），**挂 LoRA 日常使用推荐继续用 `Exact`**。
- 长序列 20fps 15s（129,676 tokens，`Spark` keep 30%，Flash H8 预热）：第 2 步（纯 Spark 步）纯层前向计算 `Exact` **93.26s** vs `FP8 Fast` **84.61s**（**1.102x**，约省 9.3%），2 步后视频 latent 余弦 **`0.9978`**。未缓存的少数层自动交回原流式读取器，常驻层走 FP8。
- **组合能力 100% 验证通过**：`FP8 Fast` 可与常驻缓存、DMD2 LoRA、`cuDNN Fast` / `Spark`、Grow 任意组合且全程零异常回退（`_fp8_moe_disabled` / `_fp8_dense_disabled` 始终 False）。
- **推荐使用姿势总结**：
  - **无 LoRA 求大幅提速（最推荐）**：用 **`sampler_name = "unipc2_bh2_shifted"` + `steps = 8` + `speed_mode = "Exact"`**——`Exact` 保持 bit-exact 确定性，同时步数砍半！实测 UniPC2 8 步在 `Exact` 下仅 **296.7s**（FP8 计算下 **283.9s** vs Euler 16 步 FP8 **568.8s**，严格 2.00x），解码画质无重影且服装比 Euler 16 更贴参考图。
  - `FP8 Fast` 适合不挂 LoRA、不在意同 seed 微变、想再快约 10% 的长序列场景；追求严格可复现、挂 LoRA、低步数短序列精修都用 `Exact`。
- **`20.0 fps` 与长短片切换显存保护修复**：20fps 5s → 26 latent（101 帧解码），15s → 76 latent。修复了 `set_vram_cache_gb` 只改预算数字不淘汰旧显存常驻层的问题：先跑短片灌满 74 GiB（12 层）再切长片时，会自动从后往前淘汰超额层到 55 GiB 预算（9 层）并 `empty_cache()`，实测消除了长片预热注意力的 OOM（修复后 20fps 15s 峰值显存仅 75.3 GiB）。



## 从上游 `alisson-anjos/MAGI-2-ComfyUI` 选择性吸收的功能（分叉基准 `72c5d99` → 上游 `b607833`，共 47 个新提交）

在保留本 Fork 的 INT4-ConvRot 支持、跨任务常驻权重缓存、FP8 文本编码器、`cuDNN Fast` 精确注意力与防崩重定向、音频解码路径修复的前提下，吸收了以下新功能（所有新参数均放在 `optional` 末尾或新增节点，不打乱现有工作流 widget 位置；已通过官方 `execution.validate_prompt` 对现有工作流验证 `valid=True`）：

1. **Grow / Small Start（先小后大采样）**：新增 Sampler 的 `grow` 下拉（`Off` / `2 sizes` / `3 sizes`，默认 `Off`）和 `MAGI-2 · Grow: Own Sizes (Experimental)`（`MAGI2SmallStart`）节点。前几步在低分辨率快速定构图，通过 `Wan2.2_VAE.pth` 解码放大后加噪继续采样（需 `euler` + `magi2_shifted`、batch_size=1）。长片提速明显（半尺寸 token 数约为 1/4）。
2. **Long Video 局部窗口注意力**：新增 `MAGI-2 · Long Video (Experimental)`（`MAGI2LongVideo`）节点（放在 `Empty Latent` 与 `Sampler` 之间），每段只关注附近窗口秒数 + 开头秒数 + 文本参考，前几步保持全局注意力。本 Fork 窗口注意力用精确 `cuDNN Fast` 执行（支持 `rows` 与原地写出）。需 `speed_mode = Exact`。
3. **Similar 相似度注意力**：`attention_backend` 下拉新增 `Similar`（放在末尾）。前半段步数与最后一层用精确 `cuDNN Fast`，后半段按 token 相似度排序 + 门控头预算做稀疏加速。
4. **LoRA 首末步控制与前置短步长调度**：`MAGI-2 · Load LoRA` 新增 `first_step`（默认 1）与 `last_step`（默认 0=到最后）。`first_step > 1` 时前置步自动采用 16 步短步长先定构图（例如 8 步 DMD2 设 `first_step=5`）。
5. **Refiner 节点**（`MAGI-2 · Refiner`）：把 12.5fps 成片一步重绘放大到约 2 倍尺寸和 25fps（需自行下载 `sand-ai/MAGI-2-preview` 的 `refiner/` 到 `models/diffusion_models/magi2_refiner` 及一步 LoRA `refiner_w1t7_1step_r128/adapters.pt` 到 `models/loras`）。默认 `text = Same as the Sampler` 直接复用本地 FP8 文本编码结果。
6. **完整 Wan2.2 VAE 解码选项**：`Decode` 的 `video_decoder` 下拉新增 `Wan2.2_VAE.pth`（作者指出 TurboVAED 有小脸重影时可用完整 VAE，稍慢但面部更干净）。

**未吸收的上游内容**：EntroPack 相关代码、`keep_in_ram` 开关（本 Fork 已默认跨任务常驻权重，上游该开关关闭时会清缓存，与常驻设计冲突）、`advisor.py` / 前端监控 JS（本地有改动）、`clips.py` joined 批处理路径。

**关于上游 `stream_kernels` / `expert_kernels.gate_up` 融合内核**：文件已保留在 `backend/`，开关 `MAGI2_STREAM_KERNELS` / `MAGI2_FUSED_GATEUP` **默认关闭**（开启改为 `1`）。实测在本机真权重 4 层对照中单独接入这两个内核（不改任务批次结构）提速在 ±3% 波动内，且 `gate_up` 有 ~0.17% BF16 舍入差异，故默认保持原精确路径。

本目录是 `alisson-anjos/MAGI-2-ComfyUI`（基线提交 `7f62f3b`）的**本机专用 Fork**，专为以下机器适配：
- GPU：NVIDIA RTX PRO 6000 Blackwell Workstation Edition（96 GB / 95.57 GiB）
- 内存：192 GB（可见 189.5 GiB）
- 权重：`MAGI-2-INT4-ConvRot`（`convrot_w4a4` 格式，228.04 GiB）
- 文本编码器：复用本地 `models/magi2/text_encoder`（Qwen3.5-27B-FP8，高精度 FP8→BF16 逐层流式）

## 防更新覆盖措施
- 文件夹已重命名为 `ComfyUI-MAGI2-INT4-Local`。
- 已删除 `.git` 目录，`pyproject.toml` 已改名为 `pyproject.toml.disabled` —— ComfyUI-Manager 不会对它执行 git pull 或 registry 更新。
- 节点 `type` 名（如 `MAGI2LoadModel`、`MAGI2Sampler`、`MAGI2W4A8TextEncode`）保持与 alisson 一致，现有 alisson 工作流 JSON 可直接拖入使用。若需更新上游功能，需手动拉取上游代码后重新比对合并，**不要**用原版覆盖本目录。

## 核心改造点

### 1. 原生支持 INT4-ConvRot（`backend/pread_safetensors.py`）
在磁盘读取层把 `convrot_w4a4` 无损映射为 `asym_w4a8_int8` 契约：
- `weight` 原样读取（4-bit nibble 排列完全一致）
- `weight_s_channel` = 原 `weight_scale`
- `weight_s_rel` = 共享的全 1 张量（`group_size=512`，全模型共享一份内存，不逐层重复占内存）
- `weight_codebook` = `[-8..7]`
权重数值经实测与原 `convrot_w4a4` 反量化 **bit-exact（maxdiff = 0.0）**，下游全部走 alisson 原生 Triton / comfy_kitchen 加速内核。

### 2. 全量驻留 + 跨任务保留（`backend/w4a8_ops.py`、`backend/pipeline.py`）
解决 wrapper 在 480p 10s 下缓存溢出、换页变慢、重复驻留导致崩溃的问题：
- **双档预算固定**：短片（≤7 万 tokens）VRAM MoE 专家缓存 `74 GiB` + RAM 预算 `156 GiB`（全量驻留、留 ~13 GiB 物理内存）；长片（>7 万 tokens）自动切到 VRAM `55 GiB` + RAM `138 GiB`（VRAM 留 30+ GiB 给注意力与激活，防止 `cudaMallocAsync` 页映射抖动）。另外对超过 65,536 tokens 的序列启用了精确逐行分块的 RoPE / RMSNorm / Router / Attention 门控计算（>15 万 tokens 再叠加 MoE 外层分块），数学上与原 FP32 公式等价，把 173k tokens 的峰值显存从 OOM 压到 80.5 GiB。
- **全局单例驻留池 `_RESIDENT`**：缓存不挂在 ComfyUI 节点输出上，无论改 seed、改提示词、中断重跑还是 ComfyUI 缓存淘汰，`close()` 都只关线程池和文件句柄，**绝不释放已驻留权重**。实测第 2 轮采样磁盘读取 **0.000 GB**。
- **消除重复缓存溢出**：缓存池 key 只由模型绝对路径决定；不会因“剩余空闲内存变少”而反复收缩/清空重建；非 MoE 权重（仅 ~9.5 GiB）取消 160 GiB 门槛强制常驻 RAM，杜绝每步重读非专家权重。
- **不受节点滑块/Hardware Advisor 覆盖**：默认强制使用上述预算（避免旧工作流 JSON 里保存的小预算导致部分模型回退到 SSD）。
  - 如需临时调整预算（环境变量）：`MAGI2_RESIDENT_VRAM_GB`、`MAGI2_RESIDENT_RAM_GB`；或设 `MAGI2_DISABLE_RESIDENT_DEFAULTS=1` 恢复上游预算逻辑。
  - **首次冷启动**：第 1 条片子第 1 步需把 228 GiB 读入显存+内存（实测约 78 秒完成填充）；之后驻留期间不再读盘。退出 ComfyUI 或切换模型路径会自动释放并重建（释放旧缓存后才分配新缓存，不会双重占用）。

### 3. 高精度 FP8→BF16 流式文本编码器（`backend/text_fp8_bf16.py`）
- 不依赖 HF `kernels` FP8 内核，逐层将 128×128 FP8 块反量化为 BF16 后做纯 PyTorch BF16 计算，精度高于 W4A8 文本编码器，无 FP8 kernel 偶发 nonfinite 问题。
- 输出第 61 层（`hidden_states[-3]`）特征，不带 final norm，与官方 MAGI-2 文本条件一致。
- 默认对超过 `2048` 像素最长边的参考图自动等比缩到 `2048`（避免 6000×2402 角色设定图产生 2.8 万视觉 token 导致注意力 OOM；可用环境变量 `MAGI2_FP8_MAX_REF_EDGE` 调整，`0` 表示不限边长），外加查询分块 `scaled_dot_product_attention`（每块 4096 token），显存峰值仅 ~2.4 GiB。
- 实测：纯文本编码 ~22s，两张超大参考图 R2V ~14s（ComfyUI 对相同提示词/素材也会自动缓存节点结果）。

### 4. 默认 `cuDNN Fast` 精确 sink 注意力（`backend/attention.py`）
本机 PyTorch Windows 官方包未编译内置 FlashAttention（`Flash H8` 会静默回退到慢速 mem-efficient attention）。本 Fork 新增 `cuDNN Fast`（默认）：
- 调用编译版 cuDNN SDPA（head_dim=256）拿 LSE，用 `sigmoid(lse - sink)` 精确修正 softmax sink（与精确公式余弦相似度 0.999997）；
- 逐 KV 组零拷贝展开 K/V，峰值显存不增加；遇到不支持形状自动回退 `Default`；
- `Flash H8` 在本机也自动路由到 `cuDNN Fast`。

**本机 848×480、10 秒（51,431 tokens）真机实测结果**：
- VRAM 专家缓存 74 GiB（12 层）+ RAM 缓存（24 层专家 145.7 GiB + 40 层非 MoE）100% 全量驻留；
- 峰值显存 **82.97 GiB**（总 95.57 GiB，剩余 ~12 GiB）；运行全程物理内存最低空余 **13.17 GiB**（无页面文件换页）；
- 第 2 轮任务磁盘读取 **0.000 GB**（完全零读盘）；热缓存单步 **`Default` 98.9s → `cuDNN Fast` 57.1s**（提速 42%）。

### 5. 加速 LoRA 与速度特性
- 已支持 `MAGI-2 · Load LoRA`，兼容你已放在 `models/magi2/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors` 的 DMD2 v4 LoRA。
- LoRA 设置：`strength = 1.0`，`skip_layers = auto`（自动跳过 0、1、38、39 层防色斑），采样器 `euler` / `magi2_shifted`（shift 7 / 3），步数推荐 **6 步或 8 步**（不要用 4 步）。首次测试 LoRA 适配 INT4 主干时建议先对比不加 LoRA 的 16 步画质。
- 附带新节点：`MAGI-2 · Clear Resident Cache (释放常驻缓存)` —— 需要临时腾出全部显存/内存时直接运行一次即可释放全局驻留池。

## 多任务崩溃（access violation / 0xC0000005）修复

**症状**：第一个任务跑完后权重驻留未卸载，第二个任务进入采样 Step 1 中途触发 `Windows fatal exception: access violation`（退出码 `3221225477` / `0xC0000005`），堆栈显示在 `_load_layer` 的 `t.to(dev)` 拷贝处崩溃。

**根因**：崩溃点只是受害者，真正写坏 GPU 显存的是前面的注意力 kernel：
1. 原版 `grouped()` 中 `SageAttention`（`sageattn(..., return_lse=True)`）和 `Kitchen Attention`（`ck.int8_attention`）是仅有的两个**不展开 KV 头（以 `Hq=8, Hkv=1` 直接送入内核）**的分支（`attention.py`），在本机 Blackwell SM120 上越界写入显存。
2. `Spark` 模式下，只要检测到安装了 `sageattention` 包，**最后一层（第 40 层）会自动切换为 `SageAttention`**（即使预热选 `Flash H8`），污染 CUDA 上下文与显存，导致后续层或下一个任务在 `cudaMemcpyAsync` 处爆发段错误。
3. 另有一处跨任务隐患：`close()` 在保留 `_RESIDENT` 常驻权重缓存的同时调用 `mmap.close()` 解除文件映射，若缓存中持有该 `mmap` 的零拷贝视图会指向未映射内存。

**修复**：
- `backend/attention.py`：`SageAttention`、`Kitchen Attention` 统一重定向到本机已验证精确且稳定的 `cuDNN Fast`（与作者精确公式余弦 `0.999998`）；`Spark` 最后一层改为精确 `cuDNN Fast`（不跑 SageAttention）。下拉选项保持不变，兼容所有旧工作流，选任何预热值都安全。
- `backend/pread_safetensors.py` + `backend/w4a8_ops.py`：`close(keep_mmap=True)` 关闭全部文件句柄但保留 OS 文件映射常驻（不占额外物理内存），防止 `_RESIDENT` 缓存视图悬空。

**稳定性验证**：连续模拟 3 个任务共享热缓存 `close()` 再复用，预热分别使用 SageAttention / Kitchen Attention / cuDNN Fast + Spark 最后一层，全部 `finite=True` 正常完成、`exit=0` 干净退出。

## 音频 VAE 路径兼容修复（ear_vae.pyt 单文件）

原版 `AudioVAE` 只认官方目录 `pretrained_weight/ear_vae_44k.pyt`，且 `pipeline.py` 在传入 `.pyt` 文件时会取 `.parent.parent`，导致放在 `models/magi2/ear_vae.pyt` 的扁平单文件被拼成不存在的 `models/pretrained_weight/ear_vae_44k.pyt`。
本 Fork 已修复：
- `backend/native/ear_vae.py`：支持直接传 `.pyt` 文件路径，也兼容目录下 `ear_vae.pyt` / `ear_vae_44k.pyt` / 官方 `pretrained_weight/` 子目录。
- `backend/pipeline.py`：4 处音频 VAE 调用统一传入 `audio_decoder_path` 原路径。
- `backend/paths.py`：`find_audio_stats` 额外搜索 `models/magi2/*/audio_latent_stats.safetensors`，确保位于 `MAGI-2-INT4-ConvRot` 子目录内的统计文件总能被找到。

## 本机极限与双档自动预算（实测校准）

Fork 按序列 token 数自动选择安全配比（始终优先把权重留在 RAM+VRAM 中，长片留足显存/内存余量避免分配器与换页抖动）：
- **短片档（tokens ≤ 70,000）**：VRAM 专家缓存 74 GiB + RAM 预算 156 GiB → **100% 权重驻留、0 磁盘权重读取**。
- **长片档（tokens > 70,000）**：VRAM 专家缓存 55 GiB + RAM 预算 138 GiB（默认 `MAGI2_LONG_VRAM_GB` / `MAGI2_LONG_RAM_GB` 可调）→ 大部分专家常驻，少量专家由 NVMe 双缓冲预取边算边读，给显存留 30+ GiB、内存留 ~28 GiB 空余。

真机实测锚点（12.5 fps）：
- **848×480 × 10s**（51,431 tokens）：热步 **56.0 秒**，峰值 VRAM 82.4 GiB，物理内存最低空余 13.5 GiB（全驻留）。
- **1280×720 × 15s**（173,572 tokens）：热步 **413.9 秒（约 6.9 分钟）**，峰值 VRAM **80.5 GiB**，物理内存最低空余 **28.7 GiB**，输出全部有限、稳定不崩。配 6 步 DMD2 LoRA 单条约 41 分钟，16 步约 110 分钟。

## 使用建议
- `Load Model` 选择 `MAGI-2-INT4-ConvRot`，`Text Encode` 的 `text_encoder` 默认已设为 `text_encoder`（本地 FP8 文件夹），`video_decoder` 选 `turbo_vae`，`audio_decoder` 选 `ear_vae.pyt`。
- 如果遇到显存极限紧张导致 OOM，可将环境变量 `MAGI2_RESIDENT_VRAM_GB` 降到 `68`，同时 `MAGI2_RESIDENT_RAM_GB` 保持 `156`（RAM 会自动多承担一层专家，仍保持 100% 驻留）。
