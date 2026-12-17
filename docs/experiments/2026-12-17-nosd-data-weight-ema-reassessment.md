# NOSD / AEFD 负增益复盘：扰动数据、蒸馏强度与无 EMA 双分支

日期：2026-12-17。性质：研究诊断与候选实验决策，**不是新方法定稿或新实验结果**。证据截止：`4f1852e`。本文件不授权启动训练或变更正式方法。

## 0. 结论先行

1. 高标准 LIBERO 成功率不能证明扰动构造错误。必须检查真实缓存和最终模型输入：有无无效变体、实际扰动是否足够多样、腕部保留的信息是否使外部视角扰动失去挑战、训练与评测来源是否重叠。已确认一个统计漏洞，尚未确认实际数据损坏。
2. `lambda=0.07` 是从旧配方沿用的候选值，不是当前配方的最优值。FM 归约 32 维、SD 归约 7 维使其对实际动作的等效目标权重达 24.24%。不能凭 loss 数值判断其太低；需要测量真实参数梯度及其中的观测贡献。
3. **优先考虑共享当前参数的单向、stop-gradient 双分支（Online-SG）**。它去掉训练教师的时间滞后，保持标准观测指导扰动观测的研究动机；不是已证实有效的新方法。部署 EMA 在所有组保留。双向一致性和双分支 FM 是不同的实验，不能混在一起。
4. 先使用实际训练日志、缓存、冻结检查点做有判定标准的诊断；在数据合格后只运行必要的匹配短程对照，而不是先开大范围 30k 搜参。若证据不支持标准观测具有可迁移的额外知识，应接受该方法在当前条件下的局限。

## 1. 当前结果及可归因范围

[12-17 直接 Base 完整闭环报告](2026-12-17-direct-base-aefd-vs-augfm.md)：两组 30k、有效 batch 256、同 pairs_v2、seed 42、部署 final_ema。

| 方法 | LIBERO | LIBERO-Plus | Camera |
|---|---:|---:|---:|
| AugFM | 96.35% | 90.24% | 94.62% |
| AEFD | 96.85% | 89.23% | 94.06% |
| 差值 | +0.50 pp | -1.01 pp | -0.56 pp |

Plus 的 unit-paired 95% CI [-1.71,-0.30] pp，只反映本次评测单元差异，不含训练种子方差。AEFD 训练用 7de3829，AugFM 用 79c3b8d；后者有加载、EMA 等性能优化，不能完全排除实现差异。异步评测请求组成也可能影响动作随机流，后续需核对实例级随机噪声。旧 10k clean + 20k perturbed 的 AugFM/AEFD Plus 为 90.50/90.46%，两个负/零增益不是两个独立训练 seed 的复现。最新方法报告的最终 FM=0.003183、SD=0.005312、22h46m；AugFM 16h38m，成本差异不全归因于 SD。

## 2. 数据：区分工程正确性、覆盖度、任务难度

### 2.1 已从实际运行版本确认的实现

源码以 [7de3829](https://github.com/AdamWong03/RIDE-VLA/tree/7de38293642b3f9496906a544cc617455d6dd46f/ecsd) 为锚点：

- [data/pairset.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/data/pairset.py)：每次访问同 episode、同 frame 的随机离线变体，动作 chunk 同一份；Student 通过 objective.student_observation 读取 images_perturbed，未见主动混入 clean FM 的路径。不能因此证明运行时缓存正确。
- [data/render_cache.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/data/render_cache.py#L227-L382)：每个 episode 抽 K=4 个变体计划，覆盖该轨迹所有帧。重渲染使用同一 simulator state，恢复相机/材质等设置。HDF5 状态、动作与 LeRobot episode 按轨迹匹配；proprio 取 LeRobot 对应行。需复查实际匹配残差与时间对应关系，特别是无操作帧过滤、图像方向及终端 action padding。
- [data/pairs.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/data/pairs.py#L386-L419)：note_prepaired 无条件 effective +=1；生成器 changed_any 只需任意帧任意相机有像素差异，identity 也未因此从存储变体中删除。**effective_rate 不能被解释为逐帧有效率或任务相关扰动率**。这是已确认的度量缺陷，不是已确认的大量坏样本。
- [data/cameras.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/data/cameras.py)：相机 distance 1.05–1.50x、orbit 15–45°、rotation 各轴 2–6°；源码注明 benchmark 范围更广，不能将各轴和总角度直接比较。相机 refinement 用独立 family，不能将全局 70% mild/30% moderate 机械套到 camera 类。
- [data/render.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/data/render.py#L217-L232) 与 render_cache 的 image ops：几何相机、离线 sensor 只改 agentview；外观、背景、光照并非都只改外部相机。在线增强 [model.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/model.py#L248-L314) 以概率 0.6 改两路相机的光度，噪声只加 agentview。不能说 wrist 永远不变，也不能说所有样本两路都被有效改变。
- 默认类别权重 camera/lighting/background/sensor/appearance/combined=50/12/10/12/6/5，总和 95 后归一化；实际缓存分布需按帧数与真实采样权重统计，而不只统计 episode 数。236,713 原始帧、946,852 离线帧变体组合，30k×256=768 万次访问，均匀有放回近似为每组合 8.11 次；有限几何视角与重复访问不等于过拟合已经发生。
- 现有 pairs_v2 是视觉/外观扰动，不直接改变物理状态。物体布局、机器人初态改变的是实际任务状态和所需动作；不能为了增加扰动强度把原动作标签复制给不同物理状态。语言改写需保持语义一致，当前两分支复用 Student prompt，不直接蒸馏语言差异。

高标准成功率完全可能来自原任务知识、完整专家监督、增强泛化及共享 wrist。即使排除 clean 泄漏也可能成立。我们的 Camera 94.62% 已有较小提升空间，但仍有失败可改善；标准总分与 camera track 不是逐实例配对，不能把两者之差当作因果观测难度。

### 2.2 必做审计（不重建缓存、不修改模型）

A. **数据真实性**：记录实际 args.data、cache manifest/build commit、文件数/哈希、配对源 episode ID、norm digest、训练/评测来源。查找误用旧缓存、错误键、重复变体、identity、错误动作/状态对齐、评测轨迹泄漏。不要把同一任务 BDDL 当作泄漏；检查实际示范/测试初态来源及重合，按标准协议解释。对每个类别/强度/任务/相机抽样实际 decode+resize 后像素，先检查逐相机完全相等率与近 identity 分布；原始/处理后分别统计，保存可复查图组与源 ID。整条 episode 无效和局部帧无效分开计数；对合法只动外部相机的变体，wrist 相同是预期。检查实际 metadata 和物理相机外参、目标/夹爪可见性。全局 MAE/SSIM/可选 LPIPS 只作筛查，不能当作任务难度真值。

B. **视角信息是否被 wrist 补偿**：同一个最终 AugFM 权重，在同初态、同随机噪声下生成 nominal/perturbed 外部视角对，比较保留真实 wrist 与两边同样 mask wrist 的扰动差值（difference-in-differences）。同时做 wrist-only（mask 外部）作为辅助。先测配对速度误差与前 5 步实际采样动作，再在固定开发 rollout 子集做闭环。如果 mask 使 nominal 和 perturbed 都崩溃，则不能解释为 wrist shortcut；推理期 mask 是 OOD，不能替代重新训练的单相机对照。只有观测依赖证据充分，才考虑独立 scene-only 训练轨道，所有方法统一 mask，主双相机协议继续保留。

C. **任务信息差距**：冻结同一模型，保持示范动作、语言、x_t、t、noise 相同，对比标准/离线扰动/最终在线增强三种输入。统计七维速度及前 5 步采样动作误差、夹爪换向、任务/难度分布。按完整 episode 分组；若现有训练用过所有缓存，缓存内抽样只能称 training-distribution probe，不能伪称 held-out；独立留出新轨迹或在未来匹配训练前按 episode 划分，另用开发环境做泛化诊断，正式测试不用于选配方。若实际存在数据错配/无效变体，先修复并对所有组统一数据版本，不能沿用旧基线。若缓存正确且 Student 已足够鲁棒，不刻意削弱 AugFM；另设预先定义的未见扰动范围，用于检验适用边界。

## 3. 权重：0.07 是否太低

[objective.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/objective.py#L30-L90) 的真实目标（p=perturbed、n=nominal、u=eps-a）：
```
L = mean_32((v_p-u)^2) + lambda * mean_7((v_p-stopgrad(v_Tn))^2)
```
时间和 batch 均取平均。只在前七个真实动作通道，固定教师输出时令 r=32*lambda/7，目标等价于 (u+r*v_Tn)/(1+r)，真实维平方项系数也同时变为原来的 1+r（相对其余 padding 通道）。这不是优化器实际梯度比例。

| lambda | 等效教师目标比例 r/(1+r) | 固定最终 loss 的加权 SD/FM |
|---:|---:|---:|
| 0.03 | 12.06% | 5.01% |
| 0.07 | 24.24% | 11.68% |
| 0.15 | 40.68% | 25.03% |
| 0.30 | 57.83% | 50.07% |

当前系数源于旧 10k clean warmup 的 VLM 梯度校准，而非当前 2k perturbed warmup；[12-15 决策](2026-12-15-base-perturbed-only-training-decision.md) 明确它只是候选默认。较小 scalar loss 不意味着较小梯度，更不能拿不同论文的系数数值直接比较。

需要取得本轮 metrics.jsonl 的 2001/4000 步 diagnostics；[diagnostics.py](https://github.com/AdamWong03/RIDE-VLA/blob/7de3829/ecsd/diagnostics.py) 已测跨 rank 平均后的全模型 raw/weighted grad norm 与 cosine，teacher/student 的七维误差。2001 为 ramp 第一步，比较 raw ratio 或将其换算到固定 lambda，不能拿实际 ramp 权重的很小比例断定蒸馏弱。若日志不存在或不可用，明确标注，不补造。

在存量可用 checkpoint（实际保存 10k/20k/30k，早期如无保存不能事后精确重建）上用多批次、相同输入/flow draw，分别测视觉塔、语言/VLM、action expert 的 R_g=lambda*||g_SD||/||g_FM|| 及 cosine；按真实维 FM 另列诊断，报告梯度裁剪之前的数据，必要时估计 AdamW 实际更新方向。用不同 lambda 做静态梯度/局部更新 probe 只是筛选，不是训练成功率。若方向相容且可用观测分量确实偏弱，优先试 0.15；0.30 只在证据显示需要时使用。若教师条件偏差大、梯度主要是时滞或有害，升权重可能放大问题。不能用一个全模型 ratio 或最终 loss 决定一切，也不引入新自适应权重模块。

## 4. 无 EMA 双分支：它到底改变了什么

### 4.1 必须区分三种做法

令 S_theta 为同一在线模型，T_phi 为历史 EMA，n/p 是配对标准/扰动观测，两个分支共用 x_t,t,epsilon,动作标签、语言、mask 与预处理。定义 D32 为现有 FM，D7 为现有 SD 平方误差。

| 组 | 专家 FM | 一致性目标 | 梯度 |
|---|---|---|---|
| AugFM | D32(S_p,u) | 无 | p |
| EMA-SG（现状） | D32(S_p,u) | D7(S_p,sg(T_n)) | p |
| Online-SG（首选候选） | D32(S_p,u) | D7(S_p,sg(S_n)) | p；n 只提供当步 target |
| Online-Bilateral | D32(S_p,u) | D7(S_p,S_n) | 一致性同时流向 n/p |
| PairedFM（单独基线） | [D32(S_p,u)+D32(S_n,u)]/2 | 无 | n/p |
| PairedFM+CV | 同 PairedFM | D7(S_p,S_n) | n/p；接近 Cross-View 思路但不声称精确复现 |

所有组均保留 deployment EMA=0.999 及相同 Student/EMA checkpoint 选择。Online-SG 不是冻结初始化 teacher，不是两套独立参数，也不是把同一扰动输入前向两次。Same-view EMA 是时间约束对照；same-view Online-SG 在相同确定性前向下 residual/gradient 为零（可作单测），无须另开训练。若 Online-SG 给 clean 分支增加 FM，就已改变直接监督分布，必须另做 paired FM control。双向一致性即使不加 clean FM 也会改变 clean 分支参数梯度，不能当作单向蒸馏。

### 4.2 时间滞后有多大，为什么值得移除

0.999 EMA 每次 optimizer step 更新一次，几何历史权重平均年龄约 999 updates，半衰期约 693 updates；如果从 Base 初值开始，2k 更新后初值的显式系数约 0.135，4k 后约 0.0183。这是参数权重的数学性质，非函数误差或教师准确率。Base 快速学习任务时，标准图像更清晰但教师权重可能仍落后。

在同一样本的输出空间，精确分解：
```
S_p - T_n = (S_p - S_n) + (S_n - T_n)
          = 当前模型的跨观测差异 + 同一标准输入的时间差异
```
也可按 S_p-T_p 与 T_p-T_n 分解。两项可能相关，不能把各自平方范数直接当成百分比；统计向量投影、梯度范数和内积才可解释。Online-SG 精确去掉第二项，但不保证剩余观测目标正确。梯度也不同：共享当前参数但 target detach 时只有 p 的 Jacobian；双向一致性则为两 Jacobian 之差。FM 专家监督降低了常量输出塌缩的风险，但仍可能发生错误一致、模型忽略视觉或训练不稳定。

旧 [12-02 诊断](2026-12-02-aefd-diagnosis-and-improvement-plan.md) 曾报告不同历史配方中 96.4% 的 lag 相关平方量（不可解读为梯度百分比）；Self-SG 的 Direct Vel 梯度 cos 为 VLM +0.0095 / Expert +0.0689（64 样本、成熟旧 checkpoint 的瞬时探针，不是从 Base 的完整训练）。旧 [12-15 诊断](2026-12-15-distillation-diagnosis.md) 的 clean 额外误差下降从 10k 25.98% 到 30k 0.08%；最终 87% 左右 residual 投影来自同输入 Student/EMA 差异，跨视图速度分歧下降 25.1%，但实际执行前 5 步动作示范误差上升 12.2%。这些支持检查 lag，而非证明本次失败由 lag 造成。Online-SG 可能更准确也可能更抖，尤其 teacher 尚不懂任务；必须直接比较相同 checkpoint 上 S_n、T_n、S_p、T_p 对真实目标的误差和梯度，以及闭环效果。

### 4.3 最小实现边界（候选，尚未修改代码）

当前 [aefd/objective.py](https://github.com/AdamWong03/RIDE-VLA/blob/4f1852e/aefd/objective.py) 已构造唯一 Student observation，再用 dataclasses.replace 替换图像得到 nominal。Online-SG 只将 teacher forward 换为同一当前 Student 权重的 no_grad forward，保留 SD 的 detach、shared flow、相同调度和损失归约。不分配第二个训练模型；仍保留 checkpoint EMA。实际实现须测试训练/评估模式差异与随机层，避免重复 stochastic aug、RNG 污染、改变 DDP reducer/compile 行为。可在 no_grad 下使用底层 live module 并验证与训练 forward 等价；不要在 Student backward 前不当切换共享模块模式。验证同输入零 residual、同参数版本、nominal 不产生直接梯度、两分支共享 flow、FM-only 阶段 RNG/梯度一致、部署 EMA 更新不变。内存/时间节省需要实测：少了一份 teacher 权重，但仍有第二次前向和部署 EMA，不能保证节省某个百分比。

## 5. 相近论文与实现的证据边界

### Cross-View Action Consistency for Camera-Robust Vision-Language-Action Policies (Huang et al., 2026)

[论文 arXiv:2608.06965](https://arxiv.org/abs/2608.06965)。共享在线策略、配对两视图 FM、同 flow 坐标下双向速度一致性。论文中 wrist stream masked；same-pair FM-only Camera 79.8±0.8%，方法 87.2±0.4%，三个训练种子。它验证了不需要 EMA 也可进行有效跨视角一致性训练，但它的 FM 监督、输入、flow sampling 都与我们不同，不能把 7.4 pp 直接移植。可检索的论文附录文本还报告了 stop-gradient 84.3% camera/96.7% ID 的变体（K=2、Beta(1.5,1)），主配置不同时间采样，不能归因于 stop-gradient 单一变量；本次未能直接重新打开完整正文/作者训练源码，附录数值只作参考而非决策证据。正式复现前应核对原文对应版本和超参数。我们之前的“同权重无 EMA”并非文献空白，不能把删除 EMA 当作论文创新点。

### PICA-WAM: Visual Perturbation Invariance via Cross-Appearance Self-Alignment in World Action Models (Zou et al., 2026)

[论文 arXiv:2610.26813](https://arxiv.org/abs/2610.26813)，[公开代码（固定版本 0c5d328）](https://github.com/YudeZou/PICA-WAM-release/tree/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin)。实际核对其 RoboTwin InternW0-Delta 实现：
- [data config](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/configs/data/robotwin_pica.yaml)：clean source、p=1 的在线成对外观变换、更丰富光学/组合扰动，几何 p=0.25；不可当作其所有 LIBERO 实验的相同数据配置。
- [alignment module](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/src/wam/model/modules/pica_alignment.py) 与 [losses.py](https://github.com/YudeZou/PICA-WAM-release/blob/0c5d3287758c216b7c4f47b6d01ccea3146428ee/InternW0-Delta-RoboTwin/src/wam/training/losses.py)：EMA 仅 Action Expert，video expert 使用 live 权重 no_grad；第 8 层经 head 对齐第 20 层，teacher 视频噪声较低，negative cosine+valid mask；系数 0.05、EMA 0.9999。不是我们全模型 EMA 的最终速度 MSE，不能据系数推断我们的权重。它说明不直接模仿最终动作是另一种选择，但不证明改为 representation SD 必然有效。公开表中 InternW0-Delta Plus 92.8→93.3%，camera 90.6→86.7%，也非所有扰动都提升。
- WAM 的联合视频生成任务与 VLA 的学习目标不同，不能照搬其额外结构。

### SimSiam / OpenPI

[SimSiam (Chen & He, CVPR 2021)](https://arxiv.org/abs/2011.10566)，[代码](https://github.com/facebookresearch/simsiam)：共享编码器、predictor、stop-gradient，可不依赖 momentum encoder；原论文是无监督表征学习、通常对称化两个方向。只支持“EMA 不是所有自蒸馏的必要条件”，不证明我们的动作输出单向 SD 收敛或有效。[OpenPI 官方 pi05_libero config](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py)：Base、30k、batch=256、horizon=10、discrete_state_input=False、EMA 0.999；官方学习率调度与本项目不同。官方 EMA 是部署/参数平均背景，不等同于训练中的 nominal teacher。对照本项目时不要偷换 state 输入、额外 clean FM、mask 或 LR。

## 6. 最小决策实验：先排错再消融，而非盲跑

**P0，已有资产（无需完整训练）。** 先把 §2 缓存审计完成并取得 §3 真实日志；在相同 checkpoint 上测 S_n、S_p、T_n、T_p（固定 noise/t，按真实维、任务、强度及前 5 步动作统计），比较 EMA-SG / Online-SG / Same-view EMA 的梯度 R、cos、纯观测和同输入时滞贡献；重点观察早期和中晚期变化。若早期没有存档，直接用训练期 2001/4000 记录，或在统一短程 FM 前缀中保存对应状态。只用冻结前向/梯度，不能宣称闭环改善。

**P1，数据 gate 后的最小匹配训练。** 同最新 commit、同 pairs_v2（若 P0 修复则所有组用同一新缓存）、相同双相机 mask、语言、动作、噪声、全模型 trainability、有效 batch 256、EMA 部署与 LR。先对齐 AugFM 和 EMA-SG 0.07 的实现，再测试 Online-SG 0.07；这只改变 target 参数来源。优先共享精确的 2k FM-only 前缀：需保存并恢复 optimizer FP32 master、EMA、LR step、sampler/worker RNG、CPU/GPU RNG 等，若不能精确恢复就从 Base 重新跑各臂并核对前缀指纹；不能用仅权重的 checkpoint 冒充等价续训。保持 2k→4k ramp；先在固定开发评测子集和配对诊断看 6k/10k（早期学习曲线，不用正式 Plus test 调参）。旧 AugFM 可复用的前提是 commit、数据/RNG、评测和可比阶段契约通过审计。

**P2，条件性加入一个强度点。** 如果 P0 显示可用跨观测梯度偏小且方向相容，选择 0.15（必要时 0.30，而非同时铺开）；与相同 teacher 机制的 0.07 对比，若需判断 teacher×lambda 交互，补齐相同 lambda 的另一 teacher 组。若增大只放大时滞/错目标，优先去掉 lag，而不是加 lambda。若无 EMA 信号不稳定且 EMA 更好，保留 EMA。若两者均无益，不继续调参掩盖负结果。

**P3，条件性数据/监督对照。** 若有实际构造 bug，先修复后重新匹配；若 wrist 补偿或覆盖度导致可测信号不足，单独做 matched scene-only 或 pairs_v3（一次只改一个关键因素）。每种数据必须有 AugFM 与 SD 对照，禁止把更弱的 baseline 当成方法收益。若想比较双向/双分支 FM，先在相同数据上跑 PairedFM，再比较 PairedFM+CV，报告监督行数及 compute；不能直接与仅 p-FM 的结果宣称蒸馏增益。Same-view EMA 仍是机制对照。新方法需与 Cross-View 区分并证明额外价值。

**验收**：开发子集预先固定、环境/策略噪声按实例与重规划步绑定；记录 nominal 与扰动绝对成功率、配对差值、每任务/track、执行动作指标、显存及时间。以正式 30k endpoint、完整 LIBERO / 10,030 Plus 和独立训练 seeds 复验支持的方案；早期无收益不能证明 30k 无益，短程只用于排除明显异常或确定下一步候选。明确失败条件：数据/协议不合格不解释方法；可靠且充分的 SD 在匹配控制下仍不提升闭环则不声称成功。不要通过屏蔽腕部、加难度、选择有利 seed 或 test 上调参制造正结果。

## 7. 当前建议与限制

优先顺序：真实数据和日志审计 → 在相同输入上分解教师滞后与观测差异 → 同权重 Online-SG 对照 → 有证据再试更大系数 → 必要时单独扩展数据或改变双分支监督。保持专家动作锚点和现有核心 flow 方法，暂不引入新网络或表示蒸馏。无 EMA 方案可以是更干净的研究对照，但不是自动成立的贡献。

本次实际读取仓库的旧运行版本与当前源码、已提交实验/诊断报告及 PICA-WAM 公开代码，并检索相关论文和 OpenPI 配置。未访问服务器上的真实 pairs_v2、metrics.jsonl、模型权重或完整评测记录；Cross-View 作者训练代码未核实，部分正文页面无法重新打开。以上根因均有可证伪标准，除已确认的统计/实现差异之外不宣称已经证实。本文件不启动任何训练，不修改仿真或真机实现。
