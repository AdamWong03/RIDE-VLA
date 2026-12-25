# RoboTwin 2.0 全 50 任务怎样验证 DirectVel

2026-12-25 · 评审对象为 [`93b225e` 的预注册计划](2026-12-25-robotwin2-full-posttrain-plan.md)。原计划保留。本页区分公开结果、本地核查和待验证建议。尚未跑策略闭环或训练。

**给所有方法同样强的三路视觉扰动，冻结的干净视图教师还能否比纯 Flow Matching 多提高成功率？** 第一轮用官方 co-train π0.5 做 G0 候选，从 2,500 条干净 HDF5 生成同帧配对。先用 G0 检查接口、闭环表现和教师误差，再决定是否投入完整训练。真实杂物重采集单列，避免把数据增量计入蒸馏收益。

## 相比预注册方案有什么变化

保留全 50 任务联合训练、DirectVel 损失、G1/G2/G3 对照、G1b 等时训练和三种子复核。下面是运行前的建议，原预注册判据仍可独立复算。

| 项目 | 原计划 | 本次建议 |
| --- | --- | --- |
| 初始策略 G0 | 寻找干净 π0.5，列出 Motus 待核查 | 排除见过随机化示范的 Motus，先复现官方 `29999` |
| 配对数据 | 先建 SAPIEN 同状态重渲染数据 | 先用同帧 HDF5 做低成本验证。真实重渲染保留为独立实验 |
| 扰动重点 | 纹理、光照、视角和可选杂物 | 优先测三路背景和干扰物，头相机抖动单独测。各组共用相同扰动，隔离蒸馏的增益 |
| 指令 | 两种环境都用 unseen | 官方对照用 Clean-seen 和 Randomized-unseen，另报原定 Clean-unseen |
| 何时扩大实验 | 一项任务冒烟测试后做全量评测 | 增加 8 任务排查与独立轨迹上的教师误差检验，正式结果仍覆盖 50 任务 |
| 如何下结论 | Clean 差值区间跨零时可满足部分条件 | 事先约定可接受的退化幅度，区间过宽时保留不确定结论 |

## 1. 论文怎样影响实验

| 证据 | 对这次实验的影响 |
| --- | --- |
| [RoboTwin 2.0](https://proceedings.mlr.press/v306/chen26j.html) 和 [XPolicyLab 表 II](https://arxiv.org/html/2608.09892v1) | 采用一个策略联合训练 50 个任务，每任务 50 条 `demo_clean`。π0.5 的[官方榜单快照](https://github.com/RoboTwin-Platform/robotwin-platform.github.io/blob/293893a47090320f7b29d1b58ca4f466b29ff75c/data/robotwin_leaderboard.json#L230-L340)为 Clean 70.66%、Randomized 46.00%，均值 58.33%。这些数字用来排查 G0 复现偏差。 |
| [SGCR，表 1–3 和算法 1](https://arxiv.org/html/2612.24176v1) | 同为全 50 任务、仅干净示范的 π0.5。Clean 从 73.4% 到 74.1%，Randomized 从 48.1% 到 64.0%。单纯增加一倍干净样本为 51.8%，随机叠图为 54.1%。只改头图比三路少 4.4 个百分点，随机放置替换块少 7.7 个点。应优先保证三路干扰足够强且保留行动所需内容，让 G1 成为强对照。 |
| [PICA-WAM，表 2](https://arxiv.org/html/2610.26813v1) | InternW0-Δ 的 Randomized 从 71.9% 到 74.7%。它用 EMA 干净分支对齐动作流特征。可借鉴跨外观监督，但冻结教师的末端速度监督仍需独立验证。 |
| [Hindsight Self-Distillation，§3.3](https://arxiv.org/html/2611.25777v1) | 其教师有未来帧信息，师生在同一加噪动作和流时间上比较速度。这里的额外信息换成干净的三路当前帧。严格共享噪声和流时间，保留同视图 G3 来检验普通权重约束能解释多少收益。 |

SGCR 的 π0.5 只有一个训练种子，其区间只反映评测抽样。它从基础模型微调，用独立噪声和时间做两份等权动作损失。64.0% 是外部参照，不能作为本次续训 G2 的预期值。论文单因素结果来自 **DM0.5**，Clean 75.0%，只加杂物降到 50.0%，仅纹理、桌高、灯光分别为 68.4%、69.4%、74.4%。这给出了优先排查杂物的理由，π0.5 上的排序仍要实测。

## 2. 先把 G0 和数据接口跑对

**首选候选**为[官方 Pi_05 co-train 包](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/cotrain_ckpt/Pi_05)。归档头确认有 `29999/params/_METADATA`。我把 OCDBT 索引与本仓库 OpenPI `215abfb` 的 π0.5 抽象模型逐项比较，**51 个参数数组的名称和形状全部匹配**，共 3,353,433,872 个标量。动作输入、输出投影分别为 32×1024 和 1024×32。仅凭形状无法验证动作长度、数据来源或数值等价。

按[复现记录](https://github.com/AI4AI-for-Anything/Faster-RoboTwin/blob/main/docs/evaluation.md#official-protocol-unchanged)和 [XPolicyLab 的加载逻辑](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Pi_05/model.py#L101-L112)，在独立评测目录改 `XPolicyLab/policy/Pi_05/deploy.yml`，显式传解包后的 `29999` 目录。

```yaml
checkpoint_num: 29999
repo_id: RoboTwin_lerobot_v30
train_config_name: pi05_base_aloha_full_sim_arx-x5_seed_0
```

通用默认值是 `59999` 和 `arx_x5_sim`。下载后还要验证训练来源、归档 SHA、实际加载的权重与 `29999/assets/RoboTwin_lerobot_v30/norm_stats.json` 的 SHA，分别记录。这里核过发布元数据和归档索引，未下载完整权重。

- 排除 [Motus](https://huggingface.co/motus-robotics/pi0.5_robotwin2)。它每任务见过 50 条干净和 500 条随机化示范，动作长度 32。[madokalif clean50](https://huggingface.co/madokalif/pi05-robotwin2-clean50-sft) 从该模型继续训练，同样不满足仅干净示范的约束。
- 备选 [Myungkyu 的 JAX 版](https://huggingface.co/Myungkyu/pi0_5_jax_robotwin_vanilla_b128_60k) 明列 50×50、60k 步、相对关节与绝对夹爪，统计量路径为 `assets/aloha_agilex_sim`。[其 LeRobot PyTorch 版](https://huggingface.co/Myungkyu/pi05_robotwin_vanilla_b128_60k) 单独训练，使用绝对关节目标。两者要分别验证。无合格候选再从 π0.5 base 训练干净 G0。

| 项目 | 对齐官方候选时的要求 |
| --- | --- |
| 图像 | 头、左腕、右腕 RGB 全有效。HDF5 中为 `cam_head`、`cam_left_wrist`、`cam_right_wrist`，头图进入接口时叫 `cam_high`。用[官方解码器](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/data/decode_image_bit.py)处理两种颜色编码，原图高 240、宽 320，按 OpenPI 等比缩放补边到 224×224。 |
| 动作 | 顺序为左 6 关节、左夹爪、右 6 关节、右夹爪。[采集端](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/robot/robot.py#L507-L520)记录关节驱动目标。[HDF5 写出](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/utils/pkl2hdf5.py#L147-L182)已将图像和状态的第 t 帧对到下一目标，读取时不要再移一帧。 |
| 模型 | [Aloha 配置](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Pi_05/openpi/src/openpi/training/config.py#L238-L279)用 `adapt_to_pi=False`。未来 50 个目标里的 12 个关节均减去**同一当前帧**关节值，夹爪保留绝对值。用 G0 分位数统计量归一化，逐帧把状态和指令编码成 token，动作补到 32 维。反变换后输出 14 维绝对目标。原生每次预测 50 步，流采样 10 步。 |
| 本仓库 | [recipe.py](../../aefd/recipe.py) 固定 H=10、控制维 7、关闭状态 token，[flow.py](../../aefd/flow.py) 写死两路图，[objective.py](../../aefd/objective.py) 按任务查静态 token，[转换器](../../tools/convert_official_checkpoint.py) 绑定原统计量路径。新增独立 RoboTwin 配置和数据适配，保持原训练入口可复跑。 |
| 训练数据路径 | [cache.py](../../aefd/data/cache.py#L15-L26) 的行格式固定为 8 维状态和 7 维动作。[model.py](../../aefd/model.py#L124-L150) 会裁剪词表，首版先保留全词表，确保每帧离散状态和新指令都能编码。 |

先跑原生推理作为参照。做 PyTorch 转换后，固定同一 HDF5 样本、指令和噪声，逐项比对图像次序、token、归一化结果、单步速度、10 步采样和反归一化动作。再检查双臂和夹爪执行方向。若原生正常、转换后异常，先停在接口排查。

## 3. 配对数据从哪里取

已检查 [HF 版本 `3dc3b79`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/dataset) 的全部 50 个 `dataset/<task>/demo_clean.zip` 中央目录和 `seed.txt`。每包有 50 条 HDF5、50 个任务内唯一的种子，共 23.38 GB 压缩、34.77 GB HDF5，均未附 `_traj_data/*.pkl`。核过文件清单，完整解码仅抽查 `adjust_bottle` 两条示范。

[LeRobot v3.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/lerobot_dataset) 的[本地审计结果](2026-12-25-robotwin2-full-posttrain-review/audit_v30.json)说明严格配对需要绕开一个时间对齐风险。

- 15 fps，548,893 行，全部 546,393 对同轨相邻行满足 `action[t] == state[t+1]`，最大绝对误差为 0。完整 50 步窗口有 426,393 个。2,411 个 `task_index` 对应指令文本，任务分层用 HDF5 路径里的 50 个任务名。
- 按每条示范每路的起止时间换算帧数，25 个 MP4 的索引总数与相应分段吻合。**732 / 2,500 条（29.28%）至少一路比动作行数少 1–2 帧**。头、左腕、右腕各涉及 625、138、101 条，彼此有重叠。这是长度差异统计，无法据此定位每次缺帧。
- `adjust_bottle` 第 0、16 条的状态、动作与新版 HDF5 逐值相同，指令也在各自的 100 个候选中。第 0 条有 139 行、138 帧头图、两路各 139 帧腕图。比较头图 138 帧，以 0–255 RGB 的平均绝对误差计，同下标为 **4.90**，允许跳过 HDF5 中一帧时最小为 **1.56**（下标 31）。这条示范仅补尾帧仍有中途错位风险。
- 旧包 `aloha-agilex_clean_50.zip` 的同任务第 16 条是 seed 19，原始关节序列 174 行。新版同下标为 seed 201，已对齐 141 行。禁止跨版本按序号拼图像、轨迹和动作。

### 数据方案 A，先测仅干净数据的增益

用 `(task, raw_seed, episode, t)` 定位**同一条 HDF5**。一次解码获得三路原图，生成扰动副本，状态、动作窗口、有效步掩码和指令共享。按任务均匀抽样，保持训练与验证轨迹分离。G1、G2、G3 共享样本顺序、扰动、在线增强和流噪声，G1b 的相同训练前缀也一致。

第一组先做三路共享的亮度、色彩、局部背景变化。第二组加入 SGCR 启发的低相关区域替换，按相机从训练集同路视图取素材。用固定 G0 的干净 FM 损失对输入做梯度归因，保护高相关块及邻域，检查目标、手爪、接触点和颜色指令。各组共用预计算的掩码与替换参数，记录掩码计算成本。先在开发集分别测这两组的教师误差，再冻结主实验数据版本。

这是**建议新增的低成本验证**。固定归因图与论文在线归因有差异，图像拼贴仅近似保持标签，不能据此声称做过真实杂物重渲染。若以此作为主实验，需事先修订预注册，明确 G1 也拿到同样的掩码。此时 G2−G1 估计的是给定教师掩码后额外的速度监督收益。另留无需教师的纯图像扰动对照。最好另报原版 SGCR 或匹配计算量的双视图 FM，检验 DirectVel 能否超过已有的强增强方案。

### 数据方案 B，验证原计划的真实重渲染

- 先用一条专家轨迹，在 [`_take_picture` 采样点](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/_base_task.py#L509-L534)同步获取干净、扰动、恢复干净三次画面。两次拍摄间禁止物理步进。[重新加载相机会步进一步，动态光照还会消耗随机数](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/_base_task.py#L403-L440)。独立采样扰动，修改渲染属性后恢复。核对机器人、物体位姿和速度、相机参数、关节目标及恢复图。仅凭同 seed 重跑或[左右臂路径](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/_base_task.py#L593-L607)不能证明同物理状态。
- [官方灯光和背景](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/_base_task.py#L238-L293)主要改变光源 RGB 和桌墙纹理。若用官方纹理仅取 `seen`，保留 `unseen` 给评测，并单报使用额外素材的结果。真实杂物先在含杂物场景跑通专家，再在相同状态隐藏其渲染，过滤碰撞、遮挡关键信息或改变可行动作的样本。新增示范数量单列。桌高改变几何关系，禁止配对。
- 扩到 50 任务前，逐帧核验三路解码和计数、状态与动作有限、配对动作最大绝对差为 0，保存任务分层图例和 `manifest.json` 的 SHA。若重采集，另核验与原始轨迹的对应关系，禁止将无法复现的轨迹标成原示范。

## 4. 评测口径与先后顺序

固定 [RoboTwin `1170211`](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5)、[XPolicyLab `e17e8b0`](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e) 和数据版本。[50 个任务](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/env_cfg/eval/all_tasks.yml)与[步数限制表](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/env_cfg/task_config/_eval_step_limit.yml)集合一致，限制为 400–1,700 步。[open_laptop](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/open_laptop.py#L12-L38) 在 `load_actors` 已设置 `arm_tag`，保留该任务并实测。

| 口径 | 环境与指令 | 用途 |
| --- | --- | --- |
| 官方 Clean | [demo_clean，seen](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/env_cfg/task_config/demo_clean.yml#L7-L16) | 检查遗忘和对齐榜单 |
| 官方 Randomized | [demo_randomized，unseen](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/env_cfg/task_config/demo_randomized.yml#L7-L16) | 主鲁棒性结果。杂物、纹理、灯光、桌高与指令共同变化。头相机显式抖动为 0 |
| 原计划 Clean | 在 Clean 加 `--instruction-type unseen` | 保留预注册的双 unseen 对照。与官方 Randomized 共用同一份随机化结果。相同指令类别仍不能消除场景差异 |
| 机制诊断 | 同物理帧和同一条文本，分开改外观或相机 | 单独报告。相机可借用 [RoboTwin 2.0-Plus 附录](https://arxiv.org/html/2603.22078v5#A1) 的头相机距离 0.85–1.0 倍、三轴各 ±5° 内旋转，关闭 C2 |

建议在任何正式结果可见前，书面修订主评测采用官方两列，保留原计划 Clean 作为额外结果。若维持原预注册主分析，标明 Clean 使用 unseen，另补 seen 再与榜单对照。**同一评测设置内跨方法配对**，不把 Clean 与 Randomized 的同号种子当成仅视觉不同的配对。

1. **先测 1 个任务。** `adjust_bottle` Clean 10 个有效回合，记录加载时间、每回合耗时、显存峰值、专家过滤、策略异常、夹爪和视频。若渲染节点受限，用官方 `serve` 和 `multitask --enable-remote` 分开运行策略与仿真。
2. **再测 [8 个任务](2026-12-25-robotwin2-full-posttrain-review/pilot.yml)。** 开发用 CLI seed 1，每任务每设置 10 个有效回合，共 160 个。按上面榜单的 Clean / Randomized 百分数选取，包含 `adjust_bottle` 99/77、`grab_roller` 99/97、`handover_mic` 98/6、`lift_pot` 98/35、`stack_blocks_three` 77/25、`open_laptop` 93/68、`handover_block` 30/12 和反向的 `place_cans_plasticbox` 31/73。刻意覆盖饱和、大幅退化、双低和反向样本。小样本只定位问题，不外推 50 任务分数。
3. **教师是否值得蒸馏。** 建议每任务另采 2 条未用于训练的干净轨迹，排除 G0 示范和评测种子。8 任务开发集选好扰动后冻结，50 任务这批独立轨迹只用于最终检查。固定 `a, ε, t`，令 `x_t = (1−t)a + tε`、`u = ε−a`。在同一 `x_t` 比较 G0 的扰动与干净预测，定义 `Δ = MSE(v_pert,u) − MSE(v_clean,u)`。只计有效时间步和 14 个控制维，按轨迹再按任务等权，分扰动类型、左右臂和夹爪报告。建议以主混合扰动的任务与轨迹配对 bootstrap 95% 下界大于 0 为开跑条件。若只有极端遮挡有效，先检查标签是否仍可辨认。G0 无干净优势则暂停全量蒸馏。
4. **全量 G0 和正式对照。** 每个设置取 50×100 个通过专家检查的回合，按任务宏平均。CLI seed 0 从 100000 起步，训练 seed 42/43/44 与评测种子分离。[上游先筛专家和重置](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/scripts/eval_policy_xpolicylab.py#L866-L925)，[指令按种子抽取但可能退回任务名](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/scripts/eval_policy_xpolicylab.py#L1060-L1082)。保存候选与实际接受的 `(task, setting, raw_seed, instruction)`、初始场景摘要、失败原因和动作噪声键。各方法校验同一清单，遇到基础设施错误或指令回退需修复并复跑对应项。策略执行失败计失败。原生榜单复现和自定义固定噪声的配对实验分别标注。

### 训练和决策

延续原计划 batch 64、干净/扰动 0.3/0.7、仅扰动分支以 0.6 概率在线增强。建议先锁 10k 更新，对应 64 万个样本，约为完整 50 步窗口数的 1.50 倍。按任务采样时各条轨迹的实际覆盖率另报。各组共享优化器和调度，EMA 为主，末步学生单报。

| 组别 | 唯一需要变化的部分 |
| --- | --- |
| G1 | 仅 FM，使用与蒸馏组相同的扰动和批次 |
| G2 | 只在扰动行额外拟合冻结 G0 看到**干净**三图的速度 |
| G3 | 教师直接复用学生在线增强**完成后**的图像张量。初始化时同权重同输入，关闭随机层后蒸馏误差应接近 0 |
| G1b | 按 G2 实测端到端训练时间匹配 FM 更新数，记录掩码预计算、数据加载及训练各自耗时 |

若 G0 用视频训练而后续换成 HDF5，G2−G0 还包含数据对齐和继续训练的影响。主结论看同数据的 G2−G1 和 G2−G3。

沿用原生 32 维 FM，蒸馏只计前 14 维和有效时间步。只用 G2 seed 42 做[一次校准](../../aefd/calibration.py)，50 个批次、目标梯度占比 0.5，此后共用 λ。切勿用 G3 的近零初始梯度重标定。

**建议收紧预注册判据。** 20,000 次配对重采样，先抽任务、再抽任务内相同评测单元。Randomized 上 G2−G1 和 G2−G3 的 95% 下界均大于 0，且 Clean 上 G2 相对 G0、G1 的下界均高于预定非劣界，才支持干净视图有额外收益。非劣界可预设为 −1 个百分点，属于建议值。若 G2、G3 都优于 G1，且两者差异区间完全落入预定等效带（例如 ±1 个点），才支持一般约束的解释。区间跨 0 且过宽应记为证据不足。多种子阶段对相同回合保留跨方法和跨种子的关联，另报各训练种子差值与均值、标准差。

按原计划估算评测量，G0 只算一次。第一阶段 1 + 3×2 = 7 个检查点，官方两列共 **70,000** 个有效回合。含 G1b 和另外两个训练种子累计 21 个检查点、**210,000** 个回合。若所有检查点都补 Clean-unseen，分别多 35,000 和 105,000 个回合。专家筛选和开发测试另算。

## 5. 复查和试跑命令

从本仓库根目录开始。将 `ROBOTWIN` 设为已安装并固定上述版本的 RoboTwin 仓库绝对路径，`HF_ROOT` 为按官方目录结构下载的数据根目录，`V30` 为可选的解压后 `RoboTwin_lerobot_v30`。[校验文件](2026-12-25-robotwin2-full-posttrain-review/sources.sha256)收录 50 个干净 ZIP 和一个 G0 包的 **HF LFS 预期 SHA-256**，不包含可选的 v3 ZIP。

```bash
D="$PWD/docs/experiments/2026-12-25-robotwin2-full-posttrain-review"
(cd "$HF_ROOT" && sha256sum -c "$D/sources.sha256")

# 可选，依赖 numpy、pyarrow、av、h5py、opencv-python 和上游 data/decode_image_bit.py
PYTHONPATH="$ROBOTWIN/data${PYTHONPATH:+:$PYTHONPATH}" python "$D/audit_v30.py" "$V30" \
  --adjust-bottle "$ROBOTWIN/data/demo_clean/adjust_bottle/aloha_agilex/data"
```

[审计脚本](2026-12-25-robotwin2-full-posttrain-review/audit_v30.py)也可省略 `--adjust-bottle` 仅查时间轴。[最小渲染脚本](2026-12-25-robotwin2-full-posttrain-review/probe_render.py)用 SAPIEN 3.0.0b1 单独运行。在本机 RTX A6000 对一个运动方块做三相机、每路 320×240、干净→改灯→恢复测试。预热后 10 轮位姿、线速度和角速度逐值相同，三路恢复图最大平均绝对误差为 0。一次实测每轮 9 图中位数 219 ms。场景未加载机器人和任务资产，真实回合时延需重新测量。

以下是本地单卡调度。先按第 2 节设置 `deploy.yml`，将 `PI05_CKPT` 指向解包后 `29999` 的绝对路径。在本仓库的 OpenPI 环境运行[参数检查](2026-12-25-robotwin2-full-posttrain-review/check_g0.py) `JAX_PLATFORMS=cpu python "$D/check_g0.py" "$PI05_CKPT"`。它仅读取 OCDBT 索引和形状。策略使用 XPolicyLab 自带 OpenPI uv 环境，仿真使用名为 `robotwin` 的 conda 环境。`arx_x5` 选择 XPolicyLab 的 6+1 双臂动作布局，仿真本体仍为 `aloha-agilex`。

```bash
cd "$ROBOTWIN"
for setting in demo_clean demo_randomized; do
  bash scripts/eval_policy.sh multitask \
    --config "$D/pilot.yml" --policy-name Pi_05 --ckpt-name "$PI05_CKPT" \
    --env-cfg-type arx_x5 --action-type joint \
    --policy-conda-env uv --eval-env-conda-env robotwin \
    --task-config "$setting" --seed 1 --test-num 10 --expert-check \
    --output-dir "$ROBOTWIN/eval_result/g0-pilot/$setting" --dry-run
done
```

已用固定版上游调度脚本及真实配置验证 dry-run，两种设置各生成 8 个串行作业。它仅检查调度。正式启动前先把任务列表缩到 `adjust_bottle`、限定 `demo_clean`，再去掉 `--dry-run`。通过后恢复开发集。全量使用 `env_cfg/eval/all_tasks.yml`、`--seed 0 --test-num 100`，按可用设备调整 GPU 列表，分开保存每次评测结果并校验实际回合清单。
