# RIDE-VLA 下一步实验与论文收口执行方案（v3 门控推进）

2026-12-21 · 代码基线 `aefd @ b66c1ca4` · 数据缓存 `pairs_camera_v3_min10`（`train_manifest_sha256`: `fe5f6b6bf99d4d9697e029a9c5e2d6d6b1dd128ae044d7f204d857002f1148e3`）

**目标**：在不改变“同一物理状态的不同观测应映射到同一动作 / 示范引导双向互蒸馏”主线的前提下，遵循零重渲染、最少算力与明确门控原则，快速解决“主方法与消融在 LIBERO 与 LIBERO-Plus 全类别上拉不开差距”的问题，并在短期内完成可写入论文的主表与分析实验。

## 1. 已核实证据与实验组定义

### 1.1 A–E 对照组定义

| 代号 | 组名（v3） | 输入观测 | 损失函数 | 论文角色 | 当前状态 |
|---|---|---|---|---|---|
| A | `clean_fm`（v2） | 仅干净图 | 单路 FM | 历史下界 | v2 已完成，v3 不再跑 |
| B | `pert_fm`（v2） | 仅扰动图 | 单路 FM | 历史单路对照 | v2 已完成，v3 不再跑 |
| C | `paired_fm_v3` | 干净 + 扰动 | 两路各自拟合 GT 动作（FM），无一致性项 | **核心消融（纯 FM）** | 已完成（训练 `106543924`） |
| D | `paired_mse_v3` | 干净 + 扰动 | 两路 FM + 对称双向 MSE（`w = 0.5`，`λ = 0.10`） | **强消融（对称一致性）** | 已完成（训练 `106543930`） |
| E | `paired_msd_v3` | 干净 + 扰动 | 两路 FM + 示范引导双向互蒸馏（`w ∈ [0.25, 0.75]`，`λ = 0.10`） | **主方法（互蒸馏）** | **待启动（Phase 1）** |

### 1.2 历史诊断与当前卡点

1. **方向信号已成立（v2 `action_errors.csv` 交叉噪声检验）**：在 39 个任务 × 6 种相机变化的 234 个组合中，124 个两次均为标准视角更准、97 个两次均为扰动视角更准，仅 13 个反转；按更准侧引导相对固定选标准视角可将运动均方误差降低 10.1%（D）/ 6.9%（E）。这说明单向固定老师和对称五五开（D）均次优，E 的非对称方向分配具有明确实证依据。
2. **盲信模型作老师会掉分（`certified-sd`）**：4,619 条已认证样本上 `label` 87.34% vs `teacher` 84.56%（McNemar $p < 0.001$）。
3. **v3 已有 C / D 结果（30k EMA，LIBERO 2,000 + LIBERO-Plus 10,030）**：
   - Camera Viewpoints：`79.67%`（C）→ `81.36%`（D），**+1.69 pp**（95% CI `[-0.95, +4.39]`）
   - Sensor Noise：`75.58%` → `76.51%`，**+0.94 pp**（`[-1.04, +2.90]`）
   - 标准 LIBERO：`95.40%` → `96.00%`，**+0.60 pp**（`[-0.60, +1.80]`）
   - 掉分项：Language **−3.12 pp**（`[-6.16, -0.07]`）、Background **−2.23 pp**、Light **−1.49 pp**、Robot Init **−1.03 pp**；Plus 实例总分 **−0.68 pp**（`79.79%` vs `79.11%`）。
4. **核心卡点**：
   - 主方法 **E 尚未在 v3 上跑完**，目前只有对称五五开的 D；
   - v3 数据 `pairs_camera_v3_min10` 仅配对相机视角（外加独立 0.30 传感器退化），未覆盖其他 5 类扰动轴；
   - 在双路均拥有 100% GT 动作监督时（如 `ecsd` 的 FM-only 90.50% vs SD-on 90.46%），纯 FM 本身会通过共享真值隐式完成大部分对齐，压缩显式一致性项的边际收益。

## 2. Phase 1：立刻补齐 v3 的 E 臂（零改代码）

与已有 C（`106543924`）、D（`106543930`）保持 100% 同数据清单、同 30k 预算、同种子 42，直接提交 `paired_msd_v3`（598 项单测与 BF16 梯度核对已通过）：

```bash
# 1. Dry-run 核对 manifest SHA256（应为 fe5f6b6b...）与超参
bash scripts/cluster_train.sh paired_msd_v3 \
  --data "$DATA_ROOT/pairs_camera_v3_min10/train" --tag _s42 --dry-run

# 2. 正式提交（8 × A100，30k 步，batch=64，accum=3，K=2，sd_lambda=0.10）
bash scripts/cluster_train.sh paired_msd_v3 \
  --data "$DATA_ROOT/pairs_camera_v3_min10/train" --tag _s42
```

### 训练期轻量检查（不占 GPU）
- 在 E 运行至 2k–5k 步时，检查 `metrics.jsonl` 中的 `sd_weight`（均值、分位数）与 `direction_agree_rate`。
- 若 `sd_weight` 持续紧缩在 `[0.47, 0.53]` 区间，说明 `aefd/arms.py` 中 `consistency_shrink=0.5` 过于保守；进入 Phase 2 时将 `consistency_shrink` 调整为 `1.0`（放开权重至 `[0.0, 1.0]`）。

### Phase 1 门控判据（基于 30k `final_ema` 全量评测）
- **通过（进入 Phase 2A）**：LIBERO-Plus 总分 **E > D 且 E > C**，且 E 明显修复 D 在 Language / Background / Light / Robot Init 上的掉分，标准 LIBERO 不退化。
- **全监督触顶（切换 Phase 2B）**：Plus 总分 **E − C < +1.5 pp** 或 **E ≈ D ≈ C**。此时立刻停止在双路全 GT 设定下继续调参（不再调 `λ` / `lr` / `steps`），直接切换至 Phase 2B。

## 3. Phase 2：二选一收口方案（10k 完整调度，零重渲染）

两条分支均使用 **10,000 步完整 cosine 退火**（`--steps 10000`，`warmup=1000`，`lr=5e-5 → 5e-6`，对齐 Cross-View 论文收敛预算），3 组（C / D / E）总算力约等于原 1 组 30k。

### 分支 2A：单因子 4 轴混合池（Phase 1 通过时执行）

保留现有 `pairs_camera_v3_min10` 缓存，**一对只改变一个扰动因子**（避免 v2 五因素混叠，也解决 v3 只覆盖 Camera 导致其他轴掉分的问题）。仅需修改 `aefd/data/pairset.py` 与 `aefd/model.py`（约 60–80 行代码）：

| 配对轴（`pair_axis`） | 采样占比 | 视图 A | 视图 B | 指令 | 实现复用 |
|---|---|---|---|---|---|
| `camera` | 45% | `clean_img` | `pert_img`（缓存） | 同原文 | 现有缓存，此轴关闭 `sensor_v3` |
| `sensor` | 20% | `clean_img` | `sensor_v3(clean_img)` | 同原文 | 直接复用 `aefd/data/sensor_v3.py` |
| `photometric` | 15% | `clean_img` | 强 color/brightness 抖动 `clean_img` | 同原文 | 直接复用 `aefd/model.py` `color_jitter_images` |
| `language` | 20% | `clean_img` | `clean_img`（同图） | 原文 vs 核准改写 | `paired_camera_observation` 按 `pair_axis` 传双 prompt |

- **预期收益**：将 E 相对 C / D 的优势覆盖到 Camera、Sensor、Light/Background 及 Language 多个维度；同时可按 `pair_axis` 统计训练中 `w` 的分布（`sensor` 轴偏向干净侧、`camera` 轴呈双峰），作为论文核心机制证据图。

### 分支 2B：无标签 / 缺标签扰动观测（Phase 1 拉不开时执行，保底方案）

**主线动机与核心公式不变**，将训练设定调整为更贴合真实部署的半监督场景：**干净示范拥有真值动作标签 $u_t$，扰动观测无动作标签（仅提供成对状态观测）**。

**最小代码改动（< 30 行）**：
1. 在 `aefd/objective.py` 的 `paired_step_v3` 中增加开关（如 `perturbed_fm_weight = 0.0`），将 `fm_row = 0.5 * (clean_row + perturbed_row)` 改为 `fm_row = clean_row`（扰动路不计算 GT FM 损失）。
2. 结合 2A 的 4 轴单因子扰动观测作为无标签扰动流，统一跑 10k 的 C / D / E：
   - **C（FM-only 消融）**：无法利用无标签扰动观测，仅靠干净示范 FM 训练；
   - **D（对称 MSE）**：利用无标签扰动观测做对称拉近，但缺乏真值锚定时易被扰动路误差反向拉低干净性能；
   - **E（示范引导互蒸馏）**：由干净侧真值与方向权重锚定，把跨观测一致性稳定迁移至扰动观测，**在不伤 LIBERO 的前提下全面拉开与 C、D 的差距**。

## 4. 紧凑排期与论文并行推进（配合集群 2 任务上限）

| 阶段 | 集群任务（并发 ≤ 2） | 同步推进的论文与本地工作 |
|---|---|---|
| **Day 1** | 提交 Phase 1：`paired_msd_v3`（30k，seed 42） | 撰写 Introduction、Motivation、Method；整理已完成的 `action_errors.csv`（124 vs 97）与 `certified-sd`（87.34% vs 84.56%）作为实证动机 |
| **Day 2** | 评测 E（30k `final_ema`，Plus + LIBERO）；检查 `metrics.jsonl` 中 `sd_weight` 分布 | 按 Phase 1 门控拍板 **2A** 或 **2B**；半天内完成代码修改与 `pytest` 回归 |
| **Day 3–4** | 按 2 任务并发提交 Phase 2 的 10k **C / D / E**（2 组并行 + 第 3 组接续）并完成全量评测 | 产出主表、7 类分项雷达/柱状图，以及 E 权重分布机制分析图 |
| **Day 5+** | 若主表差距稳定，补 seed 43 / 44 做跨种子显著性复核 | 完成 Experiments、Ablation 与 Limitations 章节，进入通稿打磨 |
