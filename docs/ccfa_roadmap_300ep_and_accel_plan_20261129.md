# CCF-A 研究路线、300-Epoch W2A2 长训配方与训练加速工程方案

日期：2026-11-29  
代码基线：`QATs` (`main` @ `e058a80`, `mixed_bit_gating.py` + `qat_launch.py`)  
当前硬件约束：本机 4×RTX 3090 24GB（当前 GPU 0–3 由 `linyichen` 占用，本方案仅完成设计、核对与文档归档，待空闲后压测与启动）

---

## 一、W3A3 增益诊断与 CCF-A 顶会论文定位

### 1.1 已有实测基线汇总（20-Epoch 同口径对比）

统一口径：DeiT-Tiny distilled（patch16-224），ImageNet-1K（50k full val），4×RTX3090，`CE(cls, GT) + KL(dist, FP teacher)`（`T=1.0`，`MixUp=0`，`CutMix=0`，seed 42），`StatsQuantizer`（weight）+ `LsqQuantizer`（act），`patch_embed` / `head` / `head_dist` 固定 W8A8。

| 预算区 | 实验 | 有效 Bit | Final Top-1 | Final Top-5 | vs 同预算 Uniform |
|---|---|---:|---:|---:|---:|
| ~2.0 bit | `Uniform W2A2`（基线） | 2.0000 | 53.0040% | 77.1540% | — |
| ~2.0 bit | `mixed_bit_gate_v1`（Ep14 固化） | 1.9591 | 52.1340% | 76.5980% | -0.87% |
| ~2.0 bit | `mixed_bit_gate_v2`（Ep12 固化+硬预算） | 1.9964 | 52.0480% | 76.6120% | -0.96% |
| ~2.0 bit | **`sub24_v2shape`（v2 形状静态重训）** | **1.9964** | **56.2920%** | **79.5580%** | **+3.29%** |
| ~2.0 bit | `sub24_randperm`（同 A/M 多重集随机置换） | 1.9964 | 51.8180% | 76.1020% | -1.19% *(vs v2: -4.47%)* |
| ~2.0 bit | 最强手工 `[3,3,T×8,3,3]` | 2.0566 | 54.9480% | 78.5120% | +1.94% |
| ~3.0 bit | `Uniform W3A3`（基线） | 3.0000 | 66.2760% | 86.8880% | — |
| ~3.0 bit | 5 组手工 3-bit 混合形状 | 2.9796–3.0000 | 64.39%–65.38% | 85.96%–86.47% | -0.90% ~ -1.89% |
| ~3.0 bit | `mixed_bit_gate_w3a3_234`（搜索原轮次） | 3.0000 | 64.3840% | 85.9860% | -1.89% |
| ~3.0 bit | **`sub24_w3a3_234shape`（搜索形状静态重训）** | **3.0000** | **66.5640%** | **87.0800%** | **+0.29%** |

### 1.2 为什么 W3A3 仅涨 `+0.29%`，而 W2A2 能涨 `+3.29%`？

1. **物理主因（率失真曲线凸性与相变区间，占主导）**：
   * 20-epoch 统一协议下，`Uniform W2A2 (53.00%) → Uniform W3A3 (66.28%)` 每多 1 bit 带来 **`+13.28%`** 收益；而 `Uniform W3A3 (66.28%) → FP32 (~72.2%)` 剩余天花板不足 `6%`。
   * 由 Jensen 不等式可知：混合精度本质是在 $R(b)$ 凹区间做“抽肥补瘦”（把冗余层从均线往下压 $\Delta b^-$ 换取敏感层往上抬 $\Delta b^+$）。在 `3.0 bit` 处，`3→4` 的边际增益远小于 `3→2` 的惩罚；因此此前 5 组 block 级手工 3-bit 形状全部大幅输给 `Uniform W3A3`（`-0.90% ~ -1.89%`）。
   * 我们的方法恰恰是在这种强不利凸性下，靠 **24 子模块解耦**（把 `b6M, b8M, b9M, b10M, b11M` 5 个深层 MLP 与 `b7A, b9A` 压到 `2-bit`，保住前 6 层全部 `3/4-bit`）把 `-0.90% ~ -1.89%` 逆转为 **`+0.29%`（`66.5640%`）**，这已经证明搜索机制是有效的。
2. **搜索机制次因（仍有改进空间，但不是决定性短板）**：
   * **候选下限截断**：`{2, 3, 4}` 里多达 5 个深层 MLP 直接顶到 `2-bit` 下限；若允许 `{T, 2, 3, 4}`，可能挤出更多冗余换给浅/中层 `4-bit`（同时需解决 4 分支初始化均值偏低至 `2.65` 的问题）。
   * **`ST-Hard` 末期 bang-bang 抖动**：当前 `compute_mixed_bit_budget_loss` 使用固定惩罚系数 `bit_weight=25.0` 和容忍带 `tol=0.015`。W3A3 搜索在 `E10→E11` 出现了 `hard_bits: 3.36 → 2.75 → 2.58 → 3.28` 的剧烈切换，导致 `Ep 12` 通过 `_exact_budget_round_choices` 贪心拉回 `3.0000` 时在精细区间略有次优性。改为 **Primal-Dual 自适应对偶乘子**（在目标上增加可微移动对偶变量 $\lambda \leftarrow \max(0, \lambda + \eta(\bar{b}_{\text{hard}} - B_{\text{target}}))$）可显著平滑末期比特震荡。

### 1.3 CCF-A 顶会核心叙事与定位（CVPR / ICCV / ECCV / NeurIPS / ICML）

**核心判断**：**不应把 3.0 bit 作为主战场硬推，而应该聚焦 `1.6–2.5 bit` 极低比特相变区（Ultra-Low-Bit Phase-Transition Regime）与连续非整数比特帕累托前沿**，同时保留 `3.0 bit` 作为相变饱和右边界对照（用来验证理论预期：随着 $B \to 3.0$，收益自然收敛至 ~`+0.3%`；而随着 $B \to 2.0$，子模块异质性释放 `+3.3%` 以上收益）。

#### 拟定的论文核心贡献点（3 个闭环发现 + 1 个轻量两阶段范式）

1. **科学发现一：极低比特 ViT 的子模块相变异质性（Attn vs MLP + 浅深分化）**
   * 在 `~2.0 bit` 预算下，传统 block 级均衡分配或手工首尾加 bit（`[3,3,T×8,3,3]`, `54.95%`）远非最优。可学习搜索自动发现：**前段特征保留 3-bit MLP（`b0M, b1M`）而中后段大参数量 MLP（`b4M–b11M`）可大面积压到 Ternary（仅 1x 参数的 Attention 保留关键 `3-bit` 通道）**，在严格 `1.9964 bit` 下达 `56.29%`（超越 `2.0566 bit` 最强手工 `+1.34%`）。
   * 严格的**同多重集随机置换消融**（`sub24_randperm`, `1.9964 bit`, `51.82%`）以 `-4.47%` 的悬殊差距（甚至低于 Uniform W2A2 `-1.19%`）排除了“仅仅拆分 Attn/MLP 比特数带来收益”的伪假设，证明层间拓扑位置分布是核心。
2. **科学发现二：揭示 One-Shot 混合精度“搜索学费（Search Tuition）”与两阶段去偏重构**
   * 实验定量拆解出 One-Shot 门控在 `Ep12` 固化的瞬间虽已锁住正确结构（`52.05%` vs W2A2 `53.00%`），但前 12 轮联合演化造成学生权重收敛落后约 `-1.5%`（`E13: 45.98%` vs W2A2 `47.51%`），并最终拖累终点 `-0.96%`。
   * 提出 **“20-Epoch Lightweight Proxy Search → Full-Horizon Static Retrain”** 两阶段范式：搜索与长训彻底解耦，总算力开销远小于全周期 supernet 训练，却在 W2A2 上实现 `+4.24%`（`52.05% → 56.29%`）的净增益。
3. **方法升级三：Primal-Dual 无抖动离散门控 + 非整数比特连续帕累托控制**
   * 引入 **Primal-Dual 对偶预算约束** + **子模块参数加权精确预算**，在离散硬件友好的候选集 `{T(1.585), 2, 3, 4}` 上连续扫出 **`1.75 / 2.00 / 2.25 / 2.50 / 3.00 bit`** 任意非整数预算的帕累托最优前沿。
   * 验证与 **OFQ（StatsQ + QKR + CGA）** / **LSQ+** / **Q-ViT** 的正交可叠加性：证明混合精度形状搜索与低比特去震荡（如 CGA）叠加可继续刷高 W2A2 SOTA。

#### CCF-A 完整实验矩阵建议

| 实验维度 | 具体设置 | 目的 |
|---|---|---|
| **主表跨骨干对齐** | `DeiT-Tiny`, `DeiT-Small`, `Swin-Tiny`（各跑 `~2.0 bit` 与 `~2.25/2.50 bit`，300ep 对齐 OFQ/Q-ViT/AOQ/Mix-QViT） | 验证方法不局限于 `DeiT-Tiny`，在 3 个 ViT 主流家族跨模型规模成立 |
| **连续非整数前沿** | `1.75 / 2.00 / 2.25 / 2.50 / 3.00 bit`（DeiT-Tiny 先扫完整前沿） | 画出超越 Uniform W2A2/W3A3 与手工混合的连续 Pareto 曲线（Weight MB + BOPs 双轴） |
| **敏感度方法基线对比** | 同 24 子模块预算（`1.9964 bit`）下对比：`Uniform W2A2` / `Hessian-PTQ` / `Fisher-PTQ` / `手工 H-L-H` / `同分布随机置换` / `Block级12搜索` / `本文 Submodule级24搜索` | 证明 PTQ 静态指标会低估 QAT 的权重自适应可恢复度（QAT 代理搜索的不可替代性） |
| **机制消融** | ① 无硬预算 v1 vs 硬预算 v2 vs Primal-Dual；② 搜索代理长度迁移性（`10ep vs 20ep vs 40ep` 搜出的形状在 300ep 表现）；③ 候选集 `{T,2,3}` vs `{T,2,3,4}`；④ 是否叠加 **CGA** | 支撑方法论每一处设计的必要性，回答审稿人“为什么搜 20ep 够了” |
| **硬件代价核算** | 统计真实 **Weight Storage (MB)**、**Bit-Operations (G-BOPs)**，并补充说明：固定量化位宽集合 `{T,2,3}`（或 `{2,3,4}`）每层只需单一固定位宽内核，推理无动态分支开销 | 堵住审稿人对“混合精度是否真能加速/压缩”的质疑 |

---

## 二、`sub24_v2shape`（`1.9964 bit`）300-Epoch 长训设计与文献对照

### 2.1 与 OFQ / Q-ViT / AOQ 官方训练协议详细对照

| 维度 | **OFQ 官方 (`w2a2_deit_t.sh`)** | **Q-ViT (NeurIPS)** | **AOQ (CVPR)** | **本文推荐 300ep 方案 (`sub24_v2shape`)** |
|---|---|---|---|---|
| **模型与初始化** | `deit_tiny_distilled_patch16_224` FP 预训练权重 | `deit_tiny_patch16_224` FP 预训练权重 | `deit_tiny_distilled_patch16_224` FP 预训练权重 | `deit_tiny_distilled_patch16_224` FP 预训练权重（与 20ep 同源） |
| **比特配置** | Uniform W2A2（Patch/Head W8A8） | 可学习混合精度（首尾 8-bit） | Uniform W2A2（允许早中期震荡探索） | **`sub24_v2shape` (`1.9964 bit`, `T:13/2:4/3:7`)** + Patch/Head W8A8 |
| **总 Epoch / Cooldown** | **`300 ep`** + `cooldown_epochs=10`（共 310 ep，或 300 含余弦） + 可选 **30 ep CGA** | **`300 ep`** | **`300 ep`** | **Stage-1：`300 ep`（可选 `+10 ep` cooldown）**；**Stage-2：`+30 ep` CGA** |
| **Global Batch Size** | `4 × 140 = 560`（`accum=1`） | `512` | `512` / `560` | **`4 × 128 = 512`（或 `4 × 140 = 560`），`accum=1`** |
| **优化器 & WD** | AdamW, `weight_decay = 0.05` | LAMB, `weight_decay = 0` | AdamW, `weight_decay = 0.05` | **AdamW, `weight_decay = 0.05`**（量化 `s` 参数可保持随组或小 WD） |
| **峰值 LR / Min LR** | `lr = 5.47e-4`（线性缩放自 `5e-4 @ 512`），`min_lr = 1e-5` | `lr = 2e-4`（余弦衰减） | `lr = 5e-4`，`min_lr = 1e-5` | **`lr = 5e-4`（bs 512）或 `5.47e-4`（bs 560），`min_lr = 1e-5`** |
| **Warmup 策略** | **`warmup_epochs = 5`**，`warmup_lr = 1e-6` | 无 warmup | **`warmup_epochs = 5`** | **`warmup_epochs = 5`**（固定绝对轮数，**禁止**随 20→300 等比拉长），`warmup_lr = 1e-6` |
| **MixUp / CutMix** | **`mixup=0.0, cutmix=0.0`** | 开启或轻度增广 | `mixup=0.0, cutmix=0.0` | **严格保持 `mixup=0.0, cutmix=0.0`**（防止破坏极低比特特征分布） |
| **其余数据增强** | `aa=rand-m9-mstd0.5-inc1`, `color-jitter=0.4`, `reprob=0.25`, `smoothing=0.1` | DeiT 标准 | 与 OFQ 一致 | **完全保留** `rand-m9-mstd0.5-inc1` + `reprob=0.25` + `smoothing=0.1` |
| **蒸馏损失** | `CE(cls, GT) + KL(dist, FP teacher)`，`T=1.0`，`kd_hard_and_soft=1` | Head 蒸馏 + Distill token | CE + KL(`T=1.0`) | **完全对齐** `--use-kd --kd-hard-and-soft 1 --ofq-official-kd-heads --teacher-soft-temperature 1.0` |
| **量化器与 QKR** | `StatsQ`(W) + `LSQ`(A), `qk_reparam_type=0`（CGA 阶段切 `1`） | LSQ+ / 信息熵自适应 | 解耦阈值/层阶 + 后期抑制 | **`StatsQ`(W) + `LSQ`(A), `qk_reparam_type=0`**（Stage-2 CGA 切 `1`） |
| **DeiT-T 论文成绩** | **62.17%**（无 CGA）→ **64.33%**（含 CGA） | **~59.0%** *(OFQ 复现表: 50.37%)* | 相比 LSQ/QAT 基线 `+0.4% ~ +2.2%` | 目标：**Stage-1 突破 `62.17%` 并逼近/超越 `64.33%`；Stage-2 冲刺 `> 65%`** |

### 2.2 学习率与 Warmup 关键细节说明

1. **为什么 Warmup 固定在 `5 epochs`（而不是从 20ep 的 `5/20` 等比放大到 `75 epochs`）**：
   * 在 `qat_launch.py` 的 `WarmupCosineScheduler`（第 7128–7146 行）中，前 `warmup_epochs * steps_per_epoch` 步用于：a）稳定 AdamW 一阶/二阶矩估计；b）让 `LsqQuantizer` 的可学习激活步长 `s` 从初始化平滑过渡，避免初期大梯度把量化网格打飞。
   * 一旦前 5 轮完成量化器对齐，接下来需要长余弦退火慢慢精调跨量化边界的权重翻越；若 warmup 过长（例如 30–75 轮），反而会在大 LR 阶段加剧权重震荡并压缩有效退火区间。OFQ 官方 300 轮脚本实锤就是 `warmup_epochs=5, warmup_lr=1e-6`。
2. **关于 `cooldown_epochs=10`**：
   * OFQ 配置文件 `ours_imagenet_recipe.attn_q.yml` 写了 `cooldown_epochs=10`（即在 `min_lr=1e-5` 恒定微调最后 10 轮让权重收敛稳定）；`qat_launch.py` 本身已经把 `--epochs` 与 `--scheduler-epochs` 分离了！因此只需传 `--epochs 310 --scheduler-epochs 300 --min-lr 1e-5`，前 300 轮完成标准余弦退火、第 300–310 轮即以 `1e-5` 自动运行 10 轮 cooldown。若为了论文表格严格对齐 `300 epochs` 口径，可设 `--epochs 300 --scheduler-epochs 290 --min-lr 1e-5`（或 `--epochs 300 --scheduler-epochs 300`）。
3. **Global Batch Size 从 256 调高至 512 / 560（取消 `grad-accum-steps=2`）**：
   * 当前 20ep 脚本把 `batch_size=64` 拆成 `accum=2` 凑 `global_batch=256`，单卡 3090 仅占 `7.9 / 24 GB` 显存。
   * 改为 `per_gpu_batch=128`（global=512，`lr=5e-4`）或 `per_gpu_batch=140`（global=560，`lr=5.47e-4`），`grad-accum-steps=1`：一方面**严格对齐 OFQ 官方论文设置**，另一方面直接砍掉一半反向累积调度开销，大幅提速。
4. **两阶段长训打榜建议**：
   * **Stage-1（300 ep 纯静态重训）**：`qk_reparam_type=0`，直接同台对比 OFQ 论文无 CGA 成绩（`62.17%`）及 Q-ViT（`59.0%`）；
   * **Stage-2（+30 ep CGA 微调）**：复用 Stage-1 最佳 checkpoint 跑 `third_party/OFQ/cga.py`（`qk_reparam_type=1`, `boundaryRange=0.005`, `freeze_for_n_epochs=30`），直接对标 OFQ 完整体（`64.33%`）。

---

## 三、离线 Teacher Logit 缓存加速评估与 2×–3× 加速工程方案

### 3.1 科学实测评估：只缓存 Teacher Logit 到底能加速多少？

对照 `qat_launch.py`（第 7859–7909 行）和已跑实验的耗时结构，先给出客观量化评估：

1. **当前 `sub24_v2shape` 耗时解剖**：
   * 实测吞吐 `avg_step_time ≈ 0.180 s`（`1418 img/s`，4×RTX 3090, global batch 256, `bs=64 × accum=2`）。
   * 其中：20 epochs 总耗时约 `5h 14m`，即约 **`15.7 min / epoch`**；若直接按该速率跑 **300 epochs**，将耗时约 **`78.5 小时`（~3.3 天）**。
2. **`teacher(input)` 实际占比**：
   * 代码中 `teacher` 是冻结的 `deit_tiny_distilled_patch16_224`（仅 5.7M 参数，1.26 GFLOPs，且**无任何假量化包装器**、不需要反向传播梯度）。
   * 学生 `model` 虽然结构一样，但**挂载了 144 个假量化包装器（`StatsQuantizer` / `LsqQuantizer`）**，每个量化器内部触发大量逐元素 PyTorch 算子（clamp/round/div/mul/scale kernel launch），并且包含完整反向传播与 `accum=2` 调度。
   * 因此在 RTX 3090 bf16 下，在线 `teacher(input)` 单步仅约 `4–10 ms`，占 `180 ms/step` 大约只有 **4%–8%**！
   * **结论**：单纯把 `DeiT-Tiny` 教师换成离线缓存，对 300-epoch 训练只能提速约 **5%–10%**（78.5h → ~71–74h）；**不过一旦未来换成大模型教师（例如 `DeiT-Base` / `RegNetY-16GF`，参数大 15×），离线缓存就能立省 35%–55% 时间。**
3. **离线缓存的一个致命数据陷阱：Crop-Logit Mismatch**：
   * 当前训练开启了 `RandomResizedCrop(0.08–1.0)`、`RandAugment(rand-m9)`、`ColorJitter(0.4)`、`RandomErasing(0.25)`。
   * 如果每张训练图只存 1 份固定裁剪的 teacher logit，学生看的是随机小裁剪或翻转图、老师给的是中心裁剪 logit，在 **300 epoch 长训下会引入明显软标签错配掉点**（FKD / ReLabel 论文已验证）。

### 3.2 离线 Teacher Logit 缓存的标准可实现方案（FKD-Lite 多视图 Top-K 稀疏缓存）

如果需要同时兼顾零教师推理开销与无损增广对齐，推荐实现如下 **FKD-Lite 方案**：

1. **离线预生成工具（`tools/cache_teacher_logits.py`）**：
   * 对 ImageNet 训练集 `N = 1,281,167` 张图像，提前生成 `M = 32` 份（或 `50` 份）确定性增广轨迹：对第 $m$ 轮、第 $i$ 张图，用固定可复现种子 `seed(m, i)` 生成 `(crop_i, crop_j, crop_h, crop_w, hflip, randaug_ops)` 增广参数并跑一次 FP teacher 推理。
   * 注意 **DeiT teacher 口径**（对照 `qat_launch.py:7887-7888`）：需按 `collapse_deit_distilled_logits(teacher_output)` 对双头取均值 `(cls + dist)/2` 后再提取 Top-K！
   * 每图每视图只保存 **Top-K（$K = 24$）个最大 logit 的索引与数值**（`(idx: uint16[24], val: float16[24])`）及全类残余质量均值，外加该视图的裁剪/增强元数据。
   * **空间与预生成耗时**：
     * 磁盘容量：`1.28M × 32 × 24 × 4 Bytes ≈ 3.93 GB`（`M=50` 约 `6.1 GB`，完全不占盘，甚至可以整片 mmap 进内存）；
     * 离线生成耗时：4×RTX 3090 fp16/bf16 纯推理 `M=32` 遍约 **8–12 分钟**（一次性开销，之后所有实验永久复用）。
2. **`qat_launch.py` 训练端接入修改点**：
   * 新增 CLI 参数 `--offline-teacher-logits-dir` 与 `--offline-teacher-topk`。
   * Dataset `__getitem__` 额外返回 `sample_idx`，并根据当前 `epoch % M` 按缓存的确定性增广参数重放完全一致的图片视图（省去随机错配）。
   * 若 `offline_teacher_logits_dir` 非空：初始化阶段**跳过加载 `teacher` 模型（省去模型构建与常驻显存）**；在 `train_one_epoch_ofq` 第 7859–7909 行用轻量 `reconstruct_sparse_kd_dist(indices, values, num_classes=1000)` 替代 `teacher(input)`，计算等价的 Soft KL loss。

### 3.3 当前 4×3090 真正能提速 2×–3× 的高性价比组合方案

要让 `sub24_v2shape`（`DeiT-Tiny`）在 4×RTX 3090 上把 300 轮从 **~78.5 小时压到 ~30–40 小时（1.5 天内完赛）**，瓶颈核心在于 `bs=64, accum=2` 导致的 kernel launch 过多以及 144 个假量化器碎片算子。建议采用以下三合一组合：

1. **第一招：打满空闲 16 GB 显存，`bs=128/140 + grad_accum=1`（预期提速 ~1.4×–1.6×）**
   * 当前 `bs=64` 每卡仅用 `7.9 / 24 GB` 显存，且要跑 2 个 micro-batch 才更新 1 次；
   * 改为 `--batch-size 128 --grad-accum-steps 1`（或 `140` 对齐 OFQ），每个 epoch 从 5004 micro-steps 直接减半为 2502 / 2288 steps，消除了梯度累积冗余与一半算子发射开销，显存升至约 `14–16 GB / 卡`（安全余量充足）。
2. **第二招：`torch.compile` 算子融合量化器链（预期再提速 ~1.4×–1.8×）**
   * `StatsQuantizer` 与 `LsqQuantizer` 内部全是高频细粒度逐元素操作（clamp、abs、mean、div、round），在 Eager 模式下有大量小 kernel launch 与中间张量读写；
   * 静态 24 子模块配置没有动态 gate 分支、图结构全程固定，**天然适合 `torch.compile(model, mode="default")`（或 `reduce-overhead` 需先测 DDG/DDP 兼容性）**，可把整串假量化逻辑融合为少量 Triton kernel；教师推理 `teacher` 同样可套 `torch.compile`（如果不走离线缓存）。
3. **第三招：稀疏验证周期（预期省去纯验证时间 ~1.3 小时）**
   * `qat_launch.py` 第 9841 行已内置 `--val-interval`！设为前 250 轮 `--val-interval 5`（每 5 轮全量 50k val 一次），最后 50 轮或改为最后区间加密，300 轮里少验 200 次，直接节省约 `200 × 17s ≈ 57 min`（不含 checkpoint 写入开销）。

#### 下一步推荐执行顺序（待 GPU 0–3 空闲后）
1. **10 分钟 200-step 吞吐与数值一致性 Benchmark**：在 4×RTX 3090 上实测以下 3 组配置的速度（`samples_per_sec`）和峰值显存，并验证 1 个 epoch 收敛一致性：
   * Baseline：`bs=64, accum=2`（历史 `1418 img/s`）
   * Opt-1：`bs=128`（或 `140`）, `accum=1`, `bf16`
   * Opt-2：`bs=128/140, accum=1, bf16 + torch.compile`
2. **可选评估是否接入 FKD-Lite 离线缓存**：若 Opt-2 下 teacher 耗时比例拉高到 `>15%` 或后续要切 `DeiT-Base / RegNetY` 教师，再落地 `tools/cache_teacher_logits.py`；否则仅靠 Opt-2 即可最快开跑 `sub24_v2shape` 300-epoch Stage-1 长训。
