# RIDE-VLA 下一步实验与论文收口执行方案（v3 门控推进）

2026-12-21 · 代码基线 `aefd @ b66c1ca4` · 数据缓存 `pairs_camera_v3_min10`（`train_manifest_sha256`: `fe5f6b6bf99d4d9697e029a9c5e2d6d6b1dd128ae044d7f204d857002f1148e3`）

**目标**：在不改变“同一物理状态的不同观测应映射到同一动作 / 示范引导双向互蒸馏”主线的前提下，遵循零重渲染、最少算力与明确门控原则，快速解决“主方法与消融在 LIBERO 与 LIBERO-Plus 全类别上拉不开差距”的问题，并在短期内完成可写入论文的主表与分析实验。

## 当前决策（2026-12-22，基于 aefd @ 081c8aa）

Phase 1 按原门控判定未通过。读完 30k 分项后，下一轮优先执行 [Phase 2A 双侧 FM 四轴 C / D / E](2026-12-22-phase2a-10k.md)，暂停自动切换 2B。三组在相同监督和完整 10k 调度下比较，保留 C 与 D 两项对照。详见新计划中的启动命令、计算口径与停止条件。

下文归档原决策和时间表，保留当时的门控与分支判断。Phase 1 已完成，无需重跑。后续执行以上面的修订计划为准。

## 1. 已核实证据与实验组定义

### 1.1 A–E 对照组定义

> 原门控记录（2026-12-22）。E 的 30k 训练与全量评测已完成，Phase 1 门控未通过（E−C Plus 按实例 +0.11 pp < +1.50 pp），按原规则触发 2B，修订后的执行顺序见文首。详见 [results.md](2026-12-20-paired-v3/results.md)。

| 代号 | 组名（v3） | 输入观测 | 损失函数 | 论文角色 | 当前状态 |
|---|---|---|---|---|---|
| A | `clean_fm`（v2） | 仅干净图 | 单路 FM | 历史下界 | v2 已完成，v3 不再跑 |
| B | `pert_fm`（v2） | 仅扰动图 | 单路 FM | 历史单路对照 | v2 已完成，v3 不再跑 |
| C | `paired_fm_v3` | 干净 + 扰动 | 两路各自拟合 GT 动作（FM），无一致性项 | **核心消融（纯 FM）** | 已完成（训练 `106543924`） |
| D | `paired_mse_v3` | 干净 + 扰动 | 两路 FM + 对称双向 MSE（`w = 0.5`，`λ = 0.10`） | **强消融（对称一致性）** | 已完成（训练 `106543930`） |
| E | `paired_msd_v3` | 干净 + 扰动 | 两路 FM + 示范引导双向互蒸馏（`w ∈ [0.25, 0.75]`，`λ = 0.10`） | **主方法（互蒸馏）** | 已完成（训练 `106594776`；评测 `106600192` / `106621116`）；原门控未过，后续执行见文首 |

### 1.2 历史诊断与当前卡点

1. **方向信号已成立（v2 `action_errors.csv` 交叉噪声检验）**：在 39 个任务 × 6 种相机变化的 234 个组合中，124 个两次均为标准视角更准、97 个两次均为扰动视角更准，仅 13 个反转；按更准侧引导相对固定选标准视角可将运动均方误差降低 10.1%（D）/ 6.9%（E）。这说明单向固定老师和对称五五开（D）均次优，E 的非对称方向分配具有明确实证依据。
2. **盲信模型作老师会掉分（`certified-sd`）**：4,619 条已认证样本上 `label` 87.34% vs `teacher` 84.56%（McNemar $p < 0.001$）。
3. **v3 已有 C / D 结果（30k EMA，LIBERO 2,000 + LIBERO-Plus 10,030）**：
   - Camera Viewpoints：`79.67%`（C）→ `81.36%`（D），**+1.69 pp**（95% CI `[-0.95, +4.39]`）
   - Sensor Noise：`75.58%` → `76.51%`，**+0.94 pp**（`[-1.04, +2.90]`）
   - 标准 LIBERO：`95.40%` → `96.00%`，**+0.60 pp**（`[-0.60, +1.80]`）
   - 掉分项：Language **−3.12 pp**（`[-6.16, -0.07]`）、Background **−2.23 pp**、Light **−1.49 pp**、Robot Init **−1.03 pp**；Plus 实例总分 **−0.68 pp**（`79.79%` vs `79.11%`）。
4. **核心卡点**：
   - 本段记录写于 E 完成前。E 的最终结果见文首修订计划。
   - v3 数据 `pairs_camera_v3_min10` 仅配对相机视角（外加独立 0.30 传感器退化），未覆盖其他 5 类扰动轴；
   - 在双路均拥有 100% GT 动作监督时（如 `ecsd` 的 FM-only 90.50% vs SD-on 90.46%），纯 FM 本身会通过共享真值隐式完成大部分对齐，压缩显式一致性项的边际收益。

## 2. Phase 1 原计划（已完成）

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

- 在 E 运行至 2k–5k 步时读取 `metrics.jsonl`。注意 `sd_weight` 是全局 λ 调度值，不是每对互蒸馏权重：当前 `V3_DEFAULTS` 下预热结束后它是约 `0.10` 的标量。
- 每对互蒸馏权重看 `sd_weight_mean`、`sd_weight_std`。当前 `consistency_shrink=0.5` 时 `w ∈ [0.25, 0.75]`，所以 `sd_weight_zero_share`、`sd_weight_one_share` 恒为 0、`sd_weight_interior_share` 恒为 1，不能用这三个字段判断权重是否紧缩。
- 原始投影权重看 `sd_alpha_mean`、`sd_alpha_std`、`sd_alpha_zero_share`、`sd_alpha_one_share`；方向一致率的实际字段名是 `sd_direction_agree_rate`（不是 `direction_agree_rate`）。当前日志不记录分位数；如需分位数，须另加日志或统计，不在 Phase 1 修改。
- 若 `sd_weight_mean` 长期贴近 0.5 且连续至少 5 个记录窗口（每窗口 20 步）的 `sd_weight_std < 0.025`（对应原始 `sd_alpha_std < 0.05`），记录为权重收缩过窄；进入 Phase 2 时将 `consistency_shrink` 调整为 `1.0`，把权重放开到 `[0.0, 1.0]`。仅凭均值接近 0.5 或 zero/one share 为 0 不能作此判断。

### Phase 1 门控判据（基于 30k `final_ema` 全量评测）

主终点为 LIBERO-Plus 按实例总分（10,030 例）；同时报告七类等权、Camera/Sensor、各类别与标准 LIBERO（2,000 例）及配对单元区间。以下门控只用 30k 点估计；区间用于检查差异相对评测抽样噪声的大小，单种子结果不能当作跨训练种子的稳定收益。

- **通过（进入 Phase 2A）**：同时满足
  1. `E − C (Plus 按实例) ≥ +1.50 pp`
  2. `E > D (Plus 按实例)`
  3. `E − C (标准 LIBERO 按实例) ≥ −0.50 pp`（允许评测噪声内不退化）
  同时记录 E 在 Language / Background / Light / Robot Init 上是否相对 D 修复（例如其中至少两项 `E ≥ D`），作为机制证据，不把单类别 0.x pp 波动单独设为硬门槛：Phase 1 仍只使用相机轴数据，且单种子单元区间较宽。
- **否则（进入 Phase 2B）**：包括 `E − C < +1.50 pp`、`E ≤ D`、或标准 LIBERO 退化超过 0.5 pp。此时视为“全监督触顶/未达门控”，不再在双路全 GT 的 camera-only 设定下继续调 `λ / lr / steps`，直接切换 Phase 2B。

## 3. 原 Phase 2 备选方案（历史记录）

两条分支均使用 **10,000 步完整 cosine 退火**（`--steps 10000`，`warmup=1000`，`lr=5e-5 → 5e-6`，对齐 Cross-View 论文收敛预算），3 组（C / D / E）总算力约等于原 1 组 30k。

### 分支 2A：单因子 4 轴混合池（Phase 1 通过时执行）

保留现有 `pairs_camera_v3_min10` 缓存，**一对只改变一个扰动因子**（避免 v2 五因素混叠，也解决 v3 只覆盖 Camera 导致其他轴掉分的问题）。仅需修改 `aefd/data/pairset.py` 与 `aefd/model.py`（预计 120–200 行含测试，见下方实现范围）：

| 配对轴（`pair_axis`） | 采样占比 | 视图 A | 视图 B | 指令 | 实现复用 |
|---|---:|---|---|---|---|
| `camera` | 45% | `clean_img` | `pert_img`（缓存） | 同原文 | 现有缓存，此轴关闭 `sensor_v3` |
| `sensor` | 20% | `clean_img` | `sensor_v3(clean_img)` | 同原文 | 直接复用 `aefd/data/sensor_v3.py` |
| `photometric` | 15% | `clean_img` | 强 color/brightness 抖动 `clean_img` | 同原文 | 复用 `aefd/model.py` `color_jitter_images` |
| `language` | 20% | `clean_img` | `clean_img`（同图） | 原文 vs 核准改写 | `paired_camera_observation` 按 `pair_axis` 传双 prompt |

**单因子隔离约定**：4 轴统一关闭当前 v3 的两路独立颜色增强与“两路各 30% 独立传感器增强”，只由当前 `pair_axis` 产生差异。`language` 轴两路使用同一张 `clean_img`，一路原文、一路核准改写；`photometric` 轴只在扰动侧施加校准后的强 color/brightness；`camera` 轴只使用缓存里的相机扰动图；`sensor` 轴只在扰动侧施加一次 `sensor_v3` 操作。若以后要保留 v3 的独立颜色/传感器增强，必须单列为消融，不能混入本轮 4 轴主对比。

按上表，只有 `language` 轴（20% 样本）使用原文/改写各一路，其余 80% 两路均为原文；这与 v3 当前 50% 共享改写不同，是 Phase 2 预注册的新协议。

**覆盖边界**：4 轴直接覆盖 Camera、Sensor、Language，以及 Light/Background 的亮度/颜色维度；不包含 Background Textures 的纹理替换、Objects Layout 和 Robot Initial States。Phase 2A 不能声称修复这三类；若 Phase 1 在总分上通过但这三类仍低，需另立轴或数据组，不把它们作为 2A 的通过条件。

**实现范围与细节（预计 120–200 行含测试）**：除采样外，还需要同步更新配置/协议记录与单测，且不能改变已有 `paired_fm_v3` / `paired_mse_v3` / `paired_msd_v3` 的默认行为：

- `paired_camera_observation` 当前把 `batch["prompt"]` 重复给两路并忽略 `prompt_perturbed`，需按 `pair_axis` 路由双 prompt；
- 现有 `color_jitter_images` 对全部 `2B` 行统一施加颜色增强，需支持按轴关闭，以及只在 `photometric` 扰动侧施加校准后的强 jitter；
- 现有 `sensor_aug_prob=0.30` 在两路独立触发，需增加定向模式（仅扰动侧 `sensor_v3(clean)`），并保留旧 v3 的默认独立模式；
- `metrics.jsonl` / `training.json` 记录各 `pair_axis` 计数、各轴 E 权重分布（`sd_weight_mean/std`、`sd_alpha_*`），并补对应协议与单测。

强 color/brightness 的具体范围在实现 2A 时按 LIBERO-Plus Light 扰动的强度和分布校准并写入 `protocol.json`，不在 Phase 1 预调。

**预期收益**：将 E 相对 C / D 的优势覆盖到 Camera、Sensor、Language 和 Light/Background 的亮度/颜色维度；同时可按 `pair_axis` 统计训练中 `w` 的分布（例如 `sensor` 轴偏向干净侧、`camera` 轴呈双峰），作为论文核心机制证据图。

### 分支 2B：扰动路取消 GT FM 损失（单侧动作监督，Phase 1 未过门控时执行）

**依赖与范围**：2B 以 2A 的四轴单因子扰动采样为前提，因此需要一并完成 2A 的实现与测试；2B 相对 2A 额外改动少于 30 行，但不能把 2B 理解为只改 `objective.py` 就能运行。训练数据仍使用 `pairs_camera_v3_min10` 缓存。

**标签语义澄清**：本方案不是严格意义上的“无标签扰动观测”。扰动分支不计算 GT FM 损失，但同一条物理状态仍共享示范动作块 `u_t`；E 的 `αₖ = clip(〈u − c, p − c〉 / 〈p − c, p − c〉, 0, 1)` 仍使用该共享 `u_t` 计算方向权重。因此它是“单侧 GT FM 监督 + 共享示范动作的方向引导”。若需要严格无标签，必须重新设计 E 的权重估计（例如只用干净侧预测或模型置信度），不在本轮复用现有公式。

1. 在 `aefd/objective.py` 的 `paired_step_v3` 中增加开关（如 `perturbed_fm_weight = 0.0`，默认保持 1.0 兼容既有实验），将 `fm_row = 0.5 * (clean_row + perturbed_row)` 改为 `fm_row = clean_row`（扰动路不计算 GT FM 梯度）。
2. 结合 2A 的 4 轴单因子扰动观测作为扰动流，统一跑 10k 的 C / D / E：
   - **C（FM-only 消融）**：扰动路无 GT FM 损失且无辅助项，梯度等价于仅用干净示范 FM 训练；
   - **D（对称 MSE）**：扰动路无 GT FM 损失，使用对称拉近辅助项；缺少该路真值锚定时可能被扰动误差反向拉动干净性能；
   - **E（示范引导互蒸馏）**：扰动路无 GT FM 损失，但仍以共享示范动作 `u_t` 计算方向权重；由干净侧 GT FM 与方向权重共同锚定，把跨观测一致性迁移至扰动观测。其收益是否来自“无标签”能力，需与 D/C 的同条件 10k 结果对比后判断。

## 4. 原排期（历史记录）

| 阶段 | 集群任务（并发 ≤ 2） | 同步推进的论文与本地工作 |
|---|---|---|
| **Day 1** | 提交 Phase 1：`paired_msd_v3`（30k，seed 42） | 撰写 Introduction、Motivation、Method；整理已完成的 `action_errors.csv`（124 vs 97）与 `certified-sd`（87.34% vs 84.56%）作为实证动机 |
| **Day 2** | 评测 E（30k `final_ema`，Plus + LIBERO）；检查 `metrics.jsonl` 中 `sd_weight_mean/std`、`sd_alpha_*` 与 `sd_direction_agree_rate` | 按 Phase 1 门控拍板 **2A** 或 **2B**；若切 2B，同时完成 2A 四轴采样与 objective 开关，并跑 `pytest` 回归 |
| **Day 3–4** | 按 2 任务并发提交 Phase 2 的 10k **C / D / E**（2 组并行 + 第 3 组接续）并完成全量评测；如切 2B 把 2A+2B 代码改动计入本阶段 | 产出主表、7 类分项雷达/柱状图，以及 E 权重分布机制分析图（按 `pair_axis` 分组） |
| **Day 5+** | 若主表差距稳定，补 seed 43 / 44 做跨种子显著性复核 | 完成 Experiments、Ablation 与 Limitations 章节，进入通稿打磨 |
