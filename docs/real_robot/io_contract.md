# NOSD 真机数据 I/O 契约（三原始相机 → 双槽配对观测）

版本：`nosd-real-robot-dataset/1`（代码：`real_robot/converter.py`、`real_robot/openpi_adapter.py`）  
适用于 `pick_place_red_block` 真机试点与后续 NOSD/AugFM 训练数据。**不继承 LIBERO 的 180° 图像旋转、OSC 动作、LIBERO 归一化统计量或 8-D 状态；不修改仿真训练主线 `aefd`。**

## 1. 原始相机与观测视图

三路**原始**相机各自由其宿主采集和落盘，不使用网络传输到达时间做样本对齐：

| 原始槽位 | 角色 | 宿主 | 用途 |
|---|---|---|---|
| `external_a` | Nominal scene camera（标称场景） | Windows | 仅用于构造 NOSD Teacher 的 `scene` 观测 |
| `external_b` | Perturbed scene camera（扰动场景） | Windows | AugFM 与 NOSD Student 的 `scene` 观测 |
| `wrist` | Shared wrist camera（共享腕部） | Jetson | Student/Teacher 共享的 `wrist` 观测 |

转换器输出的模型观测始终是**双槽** `[scene, wrist]`：

- `AugFM`: `external_b + wrist`
- `NOSD Student`: `external_b + wrist`
- `NOSD Teacher`: `external_a + wrist`
- `Same-view SD Teacher`: **完全复用 Student 观测**（`views.same_view_teacher = "student"`，不复制新图像、不引入额外条件）
- **任何模型视图都不会同时看到三路相机**；第三路相机只用于构造/配对 Student 与 Teacher 观测。`views.student` 与 `views.teacher_nominal` 中 `wrist` 条目逐字段相同（含 `image_path`、`frame_index`、`t_capture_mono_ns`）；`camera_order = ["external_a","external_b","wrist"]` 仅用于记录三路原始来源，不是模型输入顺序。

每个 sample 的 JSON 记录：

- `camera_valid_mask`: `{"list": [true,true,true], "by_camera": {external_a:true, external_b:true, wrist:true}}`（三路配对全部有效才进入正式样本；顺序与 `camera_order` 一致）；
- `source_frames`: 三路各自选中的原始帧（`camera`、`image_path`、`episode_relative_path`、`frame_index`、`t_capture_mono_ns`、`t_capture_host_mono_ns`、`timestamp_source`）；`image_path` 是相对数据集输出目录的路径，当前实现不复制原始图像、直接引用原始 episode 内的图像文件（因此训练/移动数据集时须保留原始 episode 目录结构）；
- `views`: `slots=["scene","wrist"]`、`student`、`teacher_nominal`、`same_view_teacher="student"`；
- `instruction` / `instruction_shared=true`：同一语言指令在 Student、Teacher、AugFM、Same-view 之间共享；默认来自 episode `meta.instruction`，可由 converter 配置统一覆盖（manifest 记录来源 `config.instruction` 或 `episode.meta.instruction`）。

## 2. 状态、动作与原始标签

| 通道 | 维数 | 顺序（7-D） | 单位/说明 |
|---|---|---|---|
| state | 7 | `joint_1_deg ... joint_6_deg, gripper_feedback` | 关节角度（度，pymycobot 读数，待现场确认方向/零点/有效范围）；夹爪反馈值（当前 0–100，待硬件确认） |
| action label | 7 | `joint_1_target_deg ... joint_6_target_deg, gripper_target` | 6 个绝对关节目标角 + 1 个夹爪目标；**使用 `actions.jsonl` 的 `requested`（原始专家标签）**；`dispatched_action` 与 `dispatch_trace` 单独保留用于审计；最终单位/方向/开合方向待现场确认 |

- `actions.jsonl` 保留每次动作请求的 `requested`、`dispatched_action`、`accepted`、`dispatched`、`dry_run`、校验 violations、下发 trace、反馈状态与各自时间戳；转换器**只把实际已执行动作**（`accepted && dispatched && !dry_run` 且有整型 `t_dispatch_mono_ns`、记录完整）作为候选样本，跳过的动作不生成样本。
- 动作分块：`action_horizon = H`（配置默认 10；试点 smoke 用 3）。对每个样本 `i`，块内第 `j` 个位置取第 `i+j` 个已执行动作的 `requested` 原始标签；超出实际动作尾部时重复最后一个动作的标签，同时把 `action_valid_mask[j]=false`、`indices[j]` 重复最后 `seq`（`pad_length` 记录补齐长度）。
- 样本保留 `raw_expert_action`、`raw_dispatched_action`、`action_equal_requested_dispatched`、`action_seq`、`action_chunk={'start_index','indices','valid_mask','horizon','pad_length'}`。

## 3. 时间与因果对齐契约

- 统一时间轴：合并后的 `*_mono_ns` 字段位于 **Windows 参考 monotonic 时钟**；Jetson 原始 monotonic 值保存在 `*_host_mono_ns`（状态/动作/事件为 `t_host_mono_ns` / `t_request_host_mono_ns` / `t_dispatch_host_mono_ns` / `feedback_t_host_mono_ns` 等；相机为 `t_capture_host_mono_ns` / `t_receive_host_mono_ns` / `t_write_host_mono_ns`）。Windows 帧的 `*_host_mono_ns` 与统一值相同。
- 相机时间戳语义：当前 OpenCV/用户态实现为 `timestamp_source="user_space_receive"`，在 `read()` 返回后立刻采样用户态接收时刻；`t_device_ns` / `t_driver_ns` 为 `null`（无设备/驱动时间戳暴露时）。**不把用户态接收时间伪称为硬件曝光时间**；若后续驱动提供设备时间戳，可另存并通过 `timestamp_source` 区分。
- **决策因果截断**：`t_decision_cutoff = min(t_request_mono_ns, t_dispatch_mono_ns)`。样本的状态与每路图像只能选择 `t <= cutoff` 的最新记录，且在最大年龄窗口内（默认 `max_state_age_ms=250`、`max_observation_age_ms=250`）；`t_request < t_dispatch` 时以请求时间为决策时刻，避免把请求之后到实际下发之间才产生的图像当作决策输入。**动作执行之后才产生的视觉信息不得作为该动作的决策输入。**
- 配对质量门槛（converter 配置）：三帧最大-最小时间差 `max_camera_skew_ms <= 100`；nominal–perturbed `<= 100`；wrist–scene `<= 100`；三帧附近物理状态关节最大差 `<= 10°`（`max_pair_state_joint_deg`）；样本保留 `image_state_skew_ms`、`image_action_decision_skew_ms`、`image_action_execution_skew_ms`、`state_action_decision_skew_ms`、`state_action_execution_skew_ms` 以及相机间 skew。
- 分布式时钟：若 episode 携带 `meta.distributed.timesync_calibration`，转换器计算 `uncertainty_half_rtt_ms = rtt_median_ns/2e6` 与 `drift_ppm`；默认要求 `<= max_clock_uncertainty_ms=10.0` 且（当 `drift_estimated=true` 时）`|drift_ppm| <= max_clock_drift_ppm=100`，否则正式模式拒绝；`drift_estimated=false`（样本跨度不足以估计漂移）时记录 `drift_ppm=0` 且不伪造 ppm 估计。
- **禁止**用重复帧掩盖丢帧，也不得按数组下标/帧序号硬配对；所有对齐基于时间戳。未通过样本写入 `rejected_samples.jsonl`（含逐项原因与指标），原始数据保留不删除。

## 4. 转换器正式模式（`--mode formal`）准入门禁

以下任一条件出现即拒绝整条 episode（记录在 `manifest.json` / `quality_report.json` 的 `formal_gate_reasons`）：

1. 缺 `COMPLETE` 标记、schema/schema_version 不符、`status != completed`、`manual_abort=true`、`success != true`；
2. `dry_run=true`、`write_enabled=false`、config snapshot 含 `backend=mock`、未开启硬件写、`safety.verified!=true`、任一相机 `source=synthetic`、状态 `source=mock`；
3. 无动作；任一动作未被执行/未被接受/为 dry-run（`unexecuted_or_unaccepted_actions`）、`accepted_action_not_dispatched`、动作记录字段非法；
4. `DatasetValidator` 不认为 `valid_demonstration`（错误包括状态错误码非白名单/当前真机 `error_code=2`、时间戳非单调、丢帧超限、对齐超限、状态/动作非法等）；
5. 缺任一必需相机流或无有效帧、指令为空；
6. 时钟质量超限（见第 3 节）；
7. 有效样本比例低于 `min_valid_sample_ratio=0.8`（或没有有效配对样本）。

此外，episode 的 split 必须按**完整 episode** 划分（`val_episode_ids` 显式指定或按 `sha256(seed:episode_id)` 确定性划分，train/val 互斥，`splits.json` 含 `leakage_check=passed`）；**真实机器人归一化统计量仅由 train split 的状态与有效动作标签计算**，不读取 val，也不继承仿真统计量。

## 5. OpenPI 32-D 适配器（`real_robot/openpi_adapter.py`）

- 真实 state/action 7-D 先按 OpenPI quantile 公式归一化：`2*(x-q01)/(q99-q01+1e-6)-1`，**不裁剪到 [-1,1]**（常数列 `q01==q99` 原样保留），然后**在末尾补零**到 32 维（与 pi0/pi0.5 `PadStatesAndActions` 在 Normalize 之后的语义一致）。
- `openpi_action_channel_mask` 前 7 通道为 `true`，后 25 通道为 `false`；策略输出 32-D 动作时只反归一化前 7 维（`from_openpi_actions`）。
- `norm_stats.json` 结构：`{"norm_stats": {"state": {q01,q99,mean,std}, "actions": {...}}, "metadata": {...}}`；metadata 记录 `statistics_source="train_split_only"`、`embodiment`/`normalization="quantile_q01_q99_no_clip"`/`padding="zero_after_normalize"`、真实维数 7/7/32、state/action layout、train/val episode IDs、dataset schema 与 test_only 标记。
- 不导入/复用 LIBERO stats、OSC 或 8-D 状态。

## 6. 数据集输出目录

转换器要求输出目录不存在或为空（防止不同数据集混写），输出结构：

```
<out>/
  manifest.json                schema、mode、任务/指令、相机角色与视图定义、OpenPI 适配器信息、counts、episodes 记录（含 formal_gate_reasons / validator 摘要 / split / 质量指标）、isolation
  norm_stats.json              train-only 7-D 统计量（OpenPI 结构）
  samples.jsonl                每个有效样本一行（instruction、views、source_frames、timestamps、skews、action_chunk、camera_valid_mask、split）
  rejected_samples.jsonl       被拒绝样本及原因/指标/相机有效掩码
  splits.json                  train/val episode 列表与互斥检查
  quality_report.json / .md    样本计数、skew 分位数汇总（P50/P95/max/mean）、相机掉帧率、时钟同步质量汇总、逐 episode 记录
  samples_train.npz / samples_val.npz  训练/验证数组（val 为空时 manifest 的 val_npz 可为 null）
  TEST_ONLY_DO_NOT_TRAIN       仅 test_only 模式写入的显式隔离标记
```

`.npz` 字段：`state_raw (N,7) f32`、`actions_raw (N,H,7) f32`、`action_valid_mask (N,H) bool`、`camera_valid_mask (N,3) bool`、`action_indices (N,) i64`、`action_chunk_indices (N,H) i64`、`decision_mono_ns` / `execution_mono_ns` / `state_mono_ns (N,) i64`、`openpi_state_norm32 (N,32) f32`、`openpi_actions_norm32 (N,H,32) f32`、`openpi_action_channel_mask (32,) bool`、`camera_order (3,)`。

## 7. test_only 与 formal 隔离

- `--mode test_only`（用于单元测试/mock/离线 smoke）：忽略 formal 门禁，但输出目录写入 `TEST_ONLY_DO_NOT_TRAIN` 标记；`manifest.isolation.formal_training_allowed=false`，`quality_report` 明确标注 TEST ONLY。**不得把 test_only 输出用于正式训练。**
- 正式模式拒绝写入/解析带 `TEST_ONLY_DO_NOT_TRAIN` 的目录；test_only 拒绝覆盖已有 formal 数据集目录；任何模式都拒绝写入非空目录。输出目录必须与正式训练数据目录分开。
- mock/dry-run/unexecuted/aborted/对齐失败/时钟质量不足的 episode 在 formal 模式一律拒绝；test_only 接受这些数据仅用于验证转换逻辑（不改变原始数据，不进入正式数据）。

## 8. 校验与退出码（CLI）

```bash
python -m real_robot convert --episodes <episodes_dir> --out <new_out_dir> \
  --mode formal --converter-config configs/real_robot/converter_pick_place.yaml
```

- 成功退出码 0，stdout 输出 JSON 摘要（mode、counts、task_id、instruction、norm_stats_digest、files）；`ConversionError` 退出码 2，stderr/stdout 输出 `{"ok": false, "error": ...}`。
- 转换器另行写入 `quality_report.json/.md` 与 `manifest.json`；所有原始 episode 数据保持只读，不删除/覆盖。
- 当前阶段无真机写入，任何真实采集 episode 若带 `dry_run=true`、`error_code=2` 或未执行动作，只能作为 test_only/链路验证数据，formal 转换必定拒绝。
