# NOSD 真机试点数据格式说明（`nosd-real-robot/1`）

本文档描述 `real_robot` 采集系统写出的原始 episode 数据格式（schema `nosd-real-robot/1`）。
该格式与 LIBERO 仿真数据格式**不兼容也不复用其约定**：没有 8 维 LIBERO state、没有 7 维 OSC 增量动作、没有 q99 归一化、没有 180° 图像旋转、没有 `agentview`/`wrist` 槽位假设。仿真到真机的转换属于后续 DatasetConverter 的职责。

## 1. 基本单位与动作/状态定义

| 项 | 定义 |
|---|---|
| 关节角 `joints_deg` | 6 维，J1..J6 绝对关节角，单位：度（°），来自 `pymycobot.get_angles_coords()[:6]` |
| 末端位姿 `eef_pose_mm_deg` | 6 维 `[x, y, z, rx, ry, rz]`，位置单位 mm、姿态单位度，来自 `get_angles_coords()[6:12]`（即 `get_coords()`）；**Euler 角约定/基坐标系待现场确认** |
| 夹爪状态 `gripper_value` | 标量，设备原始单位 0..100，来自 `get_gripper_value()` |
| 专家目标动作 `requested` | `{"joint_targets_deg": [6 个绝对目标关节角，度], "gripper_target": 0..100}`；动作向量 = 6 维绝对关节目标 + 1 维夹爪目标（7 维） |
| 实际下发动作 `dispatched_action` | 通过安全检查后真正下发的动作；当前阶段真实后端禁止写，因此真机记录中始终为 `null` |
| 时间戳 | 每个采样同时保存 `*_mono_ns`（`time.monotonic_ns()`，主机内单调，用于排序/对齐）与 `*_wall_ns`（Unix epoch ns，可跳变，用于日历时间）。所有时间戳为整数纳秒 |

动作语义为“绝对关节目标 + 夹爪目标”，不是增量动作；策略/数据转换所需的归一化统计量在转换阶段另行计算，原始采集不做归一化。

## 2. Episode 目录结构

```
<episodes_dir>/<episode_id>/
├── meta.json                  # 起始元数据 + 结束状态/计数（原子写入）
├── COMPLETE                   # 仅在干净的 finalize 成功后原子写入
├── events.jsonl               # 生命周期 / 安全 / 错误 / 人工标记事件
├── robot_state.jsonl          # 每一条有效 RobotState 采样一行
├── actions.jsonl              # 每一次动作请求（含被拒绝的请求）一行
└── camera_<name>/
    ├── frames.jsonl           # 每帧一行：时间戳、文件、尺寸、掉帧统计
    └── frames/
        └── <frame_index:06d>_<t_capture_mono_ns>.png   # 原始图像（默认 PNG，无旋转/无缩放）
```

- `episode_id` 默认由 `ep_<YYYYmmdd_HHMMSS>_<task_id>_<uuid6>` 生成；同一 `episodes_dir` 下不重复。
- 相机目录名带 `camera_` 前缀；`name` 来自配置（如 `cam0`、`wrist`），`position_label` 记录安装位置标签（如 `head`/`wrist`，现场确认前为 `unlabeled_verify_on_site`）。
- 原始图像按采集原始像素保存，不继承 LIBERO 的 180° 旋转规则，也不做 resize/crop。

## 3. `meta.json`

### 3.1 起始字段（创建时写入）

| 字段 | 说明 |
|---|---|
| `schema_version` | `"nosd-real-robot/1"` |
| `episode_id`, `task_id`, `instruction`, `operator`, `notes` | 轨迹 ID、任务 ID、自然语言指令、操作员、备注（`task_id`/`instruction` 必填） |
| `created_mono_ns`, `created_wall_ns`, `created_iso` | 轨迹创建时间 |
| `software_version` | `real_robot` 包版本（当前 `0.1.0`） |
| `git_commit` | 采集时仓库 git commit（无 git 时为 `null`） |
| `config_version` | 配置快照的 sha256 前 16 位十六进制；用于快速比对配置 |
| `config_snapshot` | 完整 `AppConfig` 字典（机器人、安全 profile、相机、手柄、遥操作、录制器、校验器、UI） |
| `hostname`, `platform`, `python` | 主机与解释器信息 |
| `dry_run`, `write_enabled` | 该轨迹是否 dry-run、后端是否允许真实写入；当前真机只读阶段分别为 `true`/`false` |
| `safety_profile` | 当次使用的 `SafetyProfile` 完整内容（含 `verified`、限位、错误码白名单、速率限制等） |
| `cameras` | 相机配置列表，每项含 `name`, `position_label`, `source`, `device_by_path`, `width`, `height`, `fps`, `pixel_format`, `fourcc`, `save_format`, `color_order` 以及运行时 `runtime`（解析路径 `resolved_path`、`path_source`、实际宽高、实际 fourcc、后端等） |
| `recorder`, `teleop`, `state_target_hz` | 录制器/遥操作配置快照与状态目标频率（默认 10 Hz） |
| `status` | 初始 `"recording"` |
| `extra` | 额外元数据（扩展用） |

### 3.2 结束字段（finalize 时更新）

| 字段 | 说明 |
|---|---|
| `status` | `"completed"` \| `"aborted"` \| `"error"`；异常退出时保持 `"recording"` 且无 `COMPLETE` |
| `ended_mono_ns`, `ended_wall_ns`, `ended_iso`, `duration_s` | 结束时间与时长 |
| `stop_reason` | 例如 `operator_stop`, `manual_abort`, `runtime_shutdown`, `duration_elapsed` |
| `manual_abort` | 是否人工/系统中止；非 `completed` 时强制为 `true`（`error` 保留传入值并可由 `episode_error` 事件确认） |
| `success` | 人工成功标记：`true` / `false` / `null`；**非 `completed` 轨迹强制为 `null`** |
| `success_marked_mono_ns` | 标记成功的时间 |
| `counts` | 见 3.3 |
| `error` | 错误信息（如 `aborted` 带 error） |

### 3.3 `counts`

```json
{
  "state_samples": 14,
  "action_requests": 14,
  "actions_dispatched": 14,
  "actions_rejected": 0,
  "events": 3,
  "safety_events": 0,
  "cameras": {
    "cam0": {
      "camera_name": "cam0",
      "frames_written": 14,
      "frames_queue_dropped": 0,
      "capture_dropped_sum": 0,
      "bytes_written": 57427,
      "write_errors": []
    }
  }
}
```

- `safety_events` 统计 `safety_violation`, `safety_stop`, `action_rejected`, `aborted`, `state_read_error`, `camera_error` 事件数。
- `finalize` 前的 `counts` 为 `{}`；异常退出时缺失最终 counts，校验器会结合实际文件行数检查一致性。

## 4. `COMPLETE`

仅由 `EpisodeWriter.finalize()` 在所有数据文件 flush/fsync 后原子写入：

```json
{
  "schema_version": "nosd-real-robot/1",
  "episode_id": "...",
  "status": "completed",
  "success": true,
  "manual_abort": false,
  "error": null,
  "ended_mono_ns": 0,
  "ended_wall_ns": 0
}
```

规则：

- **没有 `COMPLETE` 的目录一律视为不完整轨迹**。进程崩溃、断电、被 kill 时只留下 `meta.json`（`status: "recording"`）和已写入的部分文件。
- `COMPLETE` 存在但 `meta.json` 与其中的 `status`/`episode_id` 不一致时，校验器报错。
- 对已完成轨迹事后修改成功标记（`mark_success` after finalize）会同步重写 `COMPLETE`（`meta.json` 原子替换），并追加 `after_finalize: true` 的 `success_marked`/`success_cleared` 事件；不会修改已采集的原始数据。
- 即使 `meta.json` 被人工伪造成 `success: true`，只要缺 `COMPLETE` 或 `status != completed`，`DatasetValidator` 仍判定 `valid_demonstration=false` 并报 `incomplete_episode` / `success_on_incomplete_episode` 等错误。

## 5. `robot_state.jsonl`

每行一条有效状态采样，按采集顺序写入（`seq` 从 0 单调递增）。字段：

| 字段 | 说明 |
|---|---|
| `seq` | 本轨迹内状态序号（0 起）。仅用于审计/计数，**不作为跨流对齐依据** |
| `t_mono_ns`, `t_wall_ns` | 状态采样时间（`read_state` 完成包读取后打点） |
| `source` | 状态来源：`"mock"` / `"pymycobot-readonly"` |
| `joints_deg` | 6 维实际关节角（°） |
| `gripper_value` | 实际夹爪读数（0..100） |
| `eef_pose_mm_deg` | 6 维实际末端位姿（mm/deg） |
| `error_code` | 控制器错误码整数（当前真机为 2；安全校验在 `allowed_error_codes` 不包含该值时拒绝一切动作） |
| `is_moving`, `is_paused` | 控制器状态（来自 `pymycobot` 状态查询，带短 TTL 缓存） |
| `fresh_mode` | 当前控制模式（真机实测为 1） |
| `power_on`, `controller_connected` | 电源/控制器连接状态 |
| `read_latency_ms` | 本次 `read_state` 实际耗时 |

- 含 NaN/Inf/非法长度的状态不会写入 JSONL，而是由录制器追加 `state_invalid` 事件；状态读取异常追加 `state_read_error` 事件。
- 状态采样由独立线程按 `teleop.loop_hz`（默认 10 Hz）轮询；Jetson 实测单次组合查询约 104 ms，因此实际状态频率约 9.6 Hz。

## 6. `actions.jsonl`

每次调用 `RobotInterface.request_action()` 都会写入一行，**包括被安全层拒绝的请求**（`accepted: false`, `dispatched: false`）。

| 字段 | 说明 |
|---|---|
| `seq` | 动作请求序号（0 起） |
| `source` | 请求来源，例如 `"teleop"`（未来 `"policy"` 共用同一路径） |
| `request_id` | 全局唯一请求 ID（`req-<seq:N>-<uuid8>`） |
| `t_request_mono_ns`, `t_request_wall_ns` | 请求生成时间 |
| `requested` | `{"joint_targets_deg": [...6...], "gripper_target": float}`，专家/策略请求目标 |
| `accepted` | 安全校验是否通过 |
| `violations` | 拒绝原因列表（如 `safety_profile_unverified:...`, `robot_error_code_nonzero:2`, `joint_limit:...`, `joint_step_exceeds:...`, `state_stale:...`, `command_rate_exceeded:...`） |
| `dry_run` | 是否 dry-run（不实际下发） |
| `dispatched` | 是否真正下发了动作（当前真实后端恒为 `false`） |
| `dispatched_action` | 实际下发的动作（`null` 或与 `requested` 同构；下发前若发生钳位/修改会如实记录） |
| `t_validate_mono_ns` | 安全校验完成时间 |
| `t_dispatch_mono_ns`, `t_dispatch_wall_ns` | 实际下发时间（未下发为 `null`） |
| `feedback_state` | 下发后立即回读的一次状态（仅在真实/mock 下发路径存在；dry-run/拒绝为 `null`） |
| `feedback_t_mono_ns` | 反馈状态时间戳 |
| `note` | 备注（如错误信息） |
| `state_seq_at_request` | 请求时刻录制器最近一条状态 `seq`（仅审计，可能为 `null`/滞后；**不用于对齐**） |
| `state_mono_ns_at_request` | 上述最近状态的 `t_mono_ns`（仅审计） |
| `raw_input` | 遥操作时的原始输入快照：`intent`（关节方向/夹爪/步长/reset）、`step_deg`、`axes`、`buttons`（键为字符串化编号） |

对齐时 `requested` 与 `robot_state.jsonl` 应基于时间戳做最近邻匹配（见第 8 节）。

## 7. 相机流 `camera_<name>/frames.jsonl` 与图像

每帧一行：

| 字段 | 说明 |
|---|---|
| `camera_name` | 相机 `name` |
| `frame_index` | 该相机接受的有效帧序号（0 起连续）。仅用于该相机内部审计，**不用于跨相机配对** |
| `t_capture_mono_ns`, `t_capture_wall_ns` | 帧采集完成时间戳（`source.read()` 返回后立即打点；不是硬件曝光时间，UVC 首帧有 ~1.1 s 预热） |
| `t_write_mono_ns`, `t_write_wall_ns` | 异步写盘完成时间戳 |
| `write_duration_ms` | 编码+写盘耗时 |
| `filename` | 相对 `camera_<name>/` 的图像路径 `frames/<frame_index:06d>_<t_capture_mono_ns>.png` |
| `width`, `height`, `channels` | 实际图像尺寸/通道数（写入前校验必须与运行时相机尺寸一致，否则记无效帧、不写入） |
| `pixel_format`, `color_order` | 源像素格式（真机 `YUYV`；OpenCV 解码为 BGR，故 `color_order: "BGR"`） |
| `dropped_since_prev` | 与上一有效帧之间由采集时间间隔推算的掉帧数（间隔 > 1.5×期望周期时估算） |
| `queue_depth` | 提交写入时异步队列深度 |

- 每个相机有独立采集线程与独立异步写队列（带 `frames_queue_dropped` 统计）。写队列满会丢帧并计数；`counts.cameras.<name>` 汇总 `frames_written` / `frames_queue_dropped` / `capture_dropped_sum` / `bytes_written` / `write_errors`。
- 实际帧率以 `frames.jsonl` 时间戳统计为准；Jetson 实测 640×480 YUYV 实际约 15.0 fps（中位间隔 67.9 ms），配置已按实测设为 15 fps。
- 图像默认 PNG 无损保存；640×480 单帧约 0.43 MB，15 fps 约 6.5 MB/s（约 390 MB/min），长时间采集需评估存储或用 `save_format: jpg`（配置里 `jpeg_quality` 可调）。

## 8. 时间戳对齐规则（转换/校验阶段必须遵守）

1. **禁止按 `frame_index` 或行号强行配对**。不同相机独立采集/异步写盘，状态、动作、图像三者的频率与相位不同，帧计数可能因丢帧、启动先后而不一致。
2. 所有跨流对齐以同一主机内的 `*_mono_ns` 为准（`wall_ns` 可跳变，只用于展示/日历时间；不要用它做对齐）。
3. 相机-相机对齐：对每个 A 流时间戳，在 B 流时间戳中按**绝对时间差最近邻**匹配（二分查找），可设 `max_pair_delta_ms` 过滤远距离匹配；统计配对偏移的中位数/95 分位/最大值。校验阈值 `validator.max_camera_skew_ms`（默认 50 ms）。工具：`alignment.nearest_offsets_ms()`、`python -m real_robot camera-diagnose`。
4. 状态-动作对齐：每条动作请求按 `t_request_mono_ns` 与最近的状态 `t_mono_ns` 计算时间差（`validator.max_action_state_skew_ms`，默认 150 ms）；`state_seq_at_request` 仅作审计提示。
5. 多相机与动作/状态都只是“按时间戳最近邻关联”，不要求每条记录唯一使用；如有需要可在转换阶段做插值，但原始采集不插值、不丢时间戳。
6. `t_capture_mono_ns` 是软件读回帧的时刻，不补偿 USB/曝光延迟；未来做严格同步需硬件触发或在现场标定延迟。

## 9. 生命周期与 `valid_demonstration` 判定

| 场景 | `status` | `COMPLETE` | `success` | `valid_demonstration` |
|---|---|---|---|---|
| 正常停止 + 人工标记成功 + 全量校验无 error + 非 dry-run | `completed` | 有 | `true` | **true** |
| 正常停止但未标记成功/标记失败 | `completed` | 有 | `null`/`false` | false |
| 人工中止（`abort()` / `stop_recording(aborted=True)`） | `aborted` | 有 | 强制 `null` | false |
| 运行异常（显式 error finalize） | `error` | 有 | 强制 `null` | false |
| 进程崩溃/断电/kill（异常退出） | `recording` | **无** | 不可信（即使被改为 true 也不认可） | false |

`DatasetValidator` 判定 `valid_demonstration == true` 需要同时满足（详见 `real_robot/validator.py`）：

- 存在且一致地完成 `COMPLETE`，`meta.json` 可解析、schema/`episode_id` 正确，无 error 级问题；
- `status == "completed"`、`manual_abort == false`、`success is True`；
- 非 dry-run（除非显式 `validator.allow_dry_run_demonstrations: true`）；
- 状态/动作/相机各流满足完整性、时间戳单调、无 NaN/越界、动作-状态对齐、相机文件存在且可解码、无超阈值丢帧/时间偏差等要求。

默认 `require_success_marked: true`，即验证器不会自动把任何轨迹标记为成功；没有人工 `mark_success(True)` 的轨迹只算有效采集数据，不算成功示教。

## 10. 事件 `events.jsonl`

每行 `{"t_mono_ns", "t_wall_ns", "type", ...detail}`。主要类型：

- `recording_started`：`task_id`, `instruction`
- `success_marked` / `success_cleared`：`value`, `note`；finalize 后修改带 `after_finalize: true`
- `recording_finalized`：`status`, `stop_reason`, `manual_abort`, `success`
- `action_rejected`：`request_id`, `violations`, `source`（每次被拒绝动作也计入 safety_events）
- `state_invalid`：`violations`（未通过有限性/合法性检查的状态）
- `state_read_error` / `camera_error`：读取异常/相机异常（带错误信息）
- `safety_violation`, `safety_stop`, `aborted`, `episode_error`：安全与生命周期事件

## 11. 校验报告（`DatasetValidator`）

`python -m real_robot validate --episodes <dir> --report-json <file> --report-md <file>`：

- 逐 episode 输出 `errors` / `warnings` / `infos` / `metrics` / `valid_demonstration` / `demo_invalid_reasons` / `status` / `complete` / `success`。
- 数据集汇总 `summary`：`episodes_total`, `episodes_quality_ok`, `episodes_with_errors`, `valid_demonstrations`, `errors_total`, `warnings_total`, `issue_codes`。
- 退出码：0=无 error（可能存在 warning 或非成功轨迹）；2=存在 error。
- 主要检查项（issue code 示例）：`incomplete_episode`, `episode_still_recording`, `episode_not_completed`, `success_on_incomplete_episode`, `success_on_aborted_episode`, `complete_meta_mismatch`, `complete_success_mismatch`, `invalid_meta`, `invalid_state`, `state_timestamp_non_monotonic`, `state_gap_exceeds`, `state_jump_exceeds`, `too_few_state_samples`, `robot_error_code_nonzero`, `invalid_action`, `action_joint_out_of_bounds`, `action_timestamp_non_monotonic`, `action_state_skew_exceeds`, `action_step_exceeds`, `accepted_action_not_dispatched`, `dispatched_requested_mismatch`, `rejected_but_dispatched`, `dry_run_dispatched_contradiction`, `invalid_feedback_state`, `camera_frame_file_missing`, `invalid_camera_frame`, `camera_resolution_mismatch`, `camera_timestamp_non_monotonic`, `camera_frame_index_non_monotonic`, `camera_gap_exceeds`, `dropped_frames_detected`, `camera_skew_exceeds`, `no_camera_time_overlap`, `metadata_count_mismatch`, `camera_untracked_files`, `dry_run_episode`, `success_not_true`。完整列表与 error/warning 级别以 `real_robot/validator.py` 为准。

## 12. 兼容性约定

- 当前 `real_robot` 版本 `0.1.0`，接口/数据 schema 均为 `nosd-real-robot/1`。任何字段语义变更必须升级 `schema_version`。
- 原始数据只追加不原地改写（成功标记更新除外，且同步更新 `COMPLETE` 并记录事件）。
- 未来扩展多相机只需在配置 `cameras` 列表增加条目（按 USB by-path 稳定标识）；目录/JSONL 结构与对齐逻辑不变。未来真实运动/策略执行应复用同一 `RobotInterface.request_action()` 记录路径，保持 `actions.jsonl` 字段一致。
