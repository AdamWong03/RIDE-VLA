# 真实控制后端设计评审（离线实现，未授权真机写入）

> **历史文档说明（Phase 3 设计评审）**：本文件记录当时“真实写入禁用、Planned 后端未接入、`safe_stop` 禁用”的离线设计状态。**Phase 6（2026-12-17）已完成真实 `PymycobotTransport`/`PymycobotControlBackend` 实现并接入 `RobotInterface.from_config`**：默认配置仍为 dry-run/只读；仅 git-ignored 本地配置满足完整 `safety.verified: true`（含 `verified_by/verified_at` 等审计字段）+ `robot.allow_hardware_writes: true` 时启用真实控制，启动前用只读固件关节限位检查 profile 边界；`safe_stop` 调用官方 `MyCobot.stop()` 并记录 trace（现场必须实测确认，不能替代物理急停）。当前实现、代码审查、实测测试结果与现场控制验收门槛见 [`phase6_control_report.md`](phase6_control_report.md)、[`phase6_onsite_control_checklist.md`](phase6_onsite_control_checklist.md)，手柄操作见 [`teleop_guide.md`](teleop_guide.md)。错误码 2 已通过一次现场授权清错恢复 0 并 120 s 稳定，见 [`error_code2_focused_investigation_20261217.md`](error_code2_focused_investigation_20261217.md)；清错授权不是运动授权，真实运动尚未执行。以下正文保留为历史记录。

本文件评审未来 JetCobot 真实控制后端的设计，并说明本阶段已完成的离线实现与测试。**本阶段未启用任何真实机械臂写入：** 真实配置仍为 `allow_hardware_writes=false`、`safety.verified=false`，`PymycobotReadOnlyBackend` 的写方法与 `safe_stop` 抛 `HardwareWriteDisabled`，`PlannedPymycobotControlBackend` 未接入 `load_config` / `RobotInterface.from_config`，也没有创建 `pymycobot.MyCobot` 实例。

相关实现：`real_robot/control_backend.py`；离线测试：`real_robot/tests/test_control_backend.py`（7 个测试通过）；已有安全层：`real_robot/robot.py`；动作/状态类型：`real_robot/types.py`；计划记录字段：`robot_state.jsonl` / `actions.jsonl`。

## 1. 目标与非目标

**目标**

- 遥操作与未来 VLA 策略共用同一套动作语义、安全校验层与执行记录，不允许任何旁路直接调用 SDK 写入。
- 记录“请求动作、实际下发动作、反馈状态、各阶段时间戳”，区分 accepted / dispatched / partial dispatch / rejected / dry-run。
- 在保持真实写入禁用前提下，用可注入的内存 transport 对完整下发路径做离线单元测试，提前暴露部分下发、失败时序和记录缺口。

**非目标（本阶段禁止）**

- 不向真实机械臂发送 `send_angles`、`set_gripper_value`、任何清错/模式/初始化指令；
- 不实现或绕过真实急停/安全停止；`safe_stop` 设计评审通过和现场验证前不启用；
- 不将 mock transport 测试结果当作真机安全验证。

## 2. 动作与安全语义（遥操作 / VLA 共用）

- `Action`：6 个绝对关节目标角（单位：度，待现场/厂商确认末端关节范围与方向约定）+ 1 个夹爪目标（0–100，待硬件确认开合方向/有效区间）。不做相对坐标、OSC 或 LIBERO 8-D 映射。
- 所有动作必须经过 `RobotInterface.request_action()`：
  1. `SafetyValidator.validate()` 使用显式 `SafetyProfile` 校验（配置限位、步长、状态新鲜度、错误码白名单、速率、电源/连接、`verified` 标志）；
  2. 未验证 profile 或 `error_code != 0` 时拒绝；真机当前 `error_code=2` 因此保持拒绝；
  3. 只有 `accepted=true` 才可能进入后端 `apply_action()`；dry-run 时只记录请求与校验结果，不写硬件；
  4. 校验、下发尝试、反馈读取和失败都写入同一 episode 的 `actions.jsonl` / `events.jsonl`。

`RobotInterface.from_config()` 在实例化后端之前就检查非 mock 配置：`allow_write=true` 抛 `HardwareWriteDisabled`，`safety.verified=true` 抛 `UnsafeActionError`，`allow_hardware_writes=true` 抛 `HardwareWriteDisabled`。`load_config()` 同样拒绝加载带写入开关或 `verified=true` 的真实配置。这些门禁已有测试覆盖，不依赖后端自身自觉。

## 3. 计划后端结构（`PlannedPymycobotControlBackend`）

- 名称 `pymycobot-planned-offline`，`supports_writes=True`，但**只能通过构造函数注入 transport**；模块不导入 pymycobot，不存在默认真实 transport。
- 离线 transport `FakePymycobotTransport`：
  - 模拟只读 getter：`get_angles_coords`、`get_gripper_value`、`get_error_information`、`is_moving`、`is_paused`、`get_fresh_mode`、`is_power_on`、`is_controller_connected`；
  - 模拟写调用：`send_angles(angles, speed)` 与 `set_gripper_value(value, speed)`，记录 `method`、参数、`started_mono_ns`、`completed_mono_ns`、成功/失败及错误；支持注入延迟、断连、下一次角度/夹爪失败。
- 读取状态：`read_state()` 组合 getter；有 TTL 状态缓存以降低串口压力（真实值需按硬件实测确定，当前不启用真实 transport）。
- 下发顺序：先 `send_angles(joint_targets_deg, speed)`，成功后 `set_gripper_value(gripper_target, gripper_speed)`；动作 trace 记录：
  - `transport`、`speed`、`gripper_speed`、`calls[]`（各底层调用起止时间/参数/结果）；
  - `send_started_mono_ns`（第一次调用的真实开始时间）、`send_completed_mono_ns`（最后一次调用完成时间）；
  - `angles_command_completed`、`gripper_command_completed`、`partial_dispatch`、`error`。
- `RobotInterface.request_action()` 在正常和异常路径都会复制 trace 到 `CommandResult`，填充 `dispatch_started_mono_ns` / `dispatch_completed_mono_ns`；若后一个 gripper 命令失败而角度命令已成功，trace 标记 `partial_dispatch=true`，接口层记录 `dispatched=true`、实际已下发动作、`violations` 含 `dispatch_failed`、`accepted=false` 并抛出/返回错误，避免把部分下发伪装成“完全成功”或“完全未执行”。
- 注意：`actions.jsonl` 的 `requested` 与 `dispatched_action` 分开保存；转换器使用 `requested` 作为原始专家动作标签、保留 `dispatched_action` 与 `dispatch_trace` 供审计；formal 模式要求 `accepted && dispatched && !dry_run` 且有 `t_dispatch_mono_ns`。

## 4. 已知风险与必须现场解决的问题

1. **非原子下发**：`send_angles` 与 `set_gripper_value` 是两条独立串口命令，中间失败会产生部分下发（已能被 trace 标识，但机械臂仍可能已移动）。真实启用前必须定义部分失败的现场处理 SOP（停止、保持、人工复位）并验证软件停止能力。
2. **`safe_stop` 当前不可用**：`PlannedPymycobotControlBackend.safe_stop()` 明确抛 `HardwareWriteDisabled`，因为 pymycobot 没有经过验证的“立即停止/保持当前位置”语义；不能用 `stop()` 或改模式猜测，也不能把软件停止当作独立急停。必须在现场确认物理急停/断电方式，并验证失效安全停止行为后才可设计启用。
3. **最后一条命令后的反馈滞后**：`send_angles` 返回仅表示命令已发送/被接受，不表示到位。当前 trace 的 `send_completed_mono_ns` 只作为“命令完成发送”时间；后续转换/训练使用的状态仍来自实际 `robot_state` 时间戳，不假设命令完成即到位。
4. **速度/步长/频率单位未验证**：`speed`、`gripper_speed`、`fresh_mode` 对实际轨迹的影响必须现场标定；`SafetyProfile` 限位/步长/工作空间目前为空且未验证。
5. **错误码 2**：当前真机 `error_information=2`，安全层拒绝动作；真实启用前必须按 `error_code2_diagnostic_report.md` 获得厂商确认并清除/解除，不能绕过错误码白名单。
6. **串口独占与并发**：已有 `SingleInstanceLock` 防止多进程同时打开 `/dev/mycobot`；任何诊断/服务都不得绕过锁并发访问。
7. **时间同步与记录**：Jetson 本地执行时间戳使用 Jetson monotonic 时钟；分布式合并时再映射到 Windows 参考时钟，原始 `*_host_mono_ns` 保留。下发时间 `t_dispatch_mono_ns` 代表开始下发还是完成发送必须在代码中明确：当前接口在 `apply_action` 返回后记录 `t_dispatch_mono_ns`（命令序列完成或部分完成时刻），trace 保留底层开始/完成时刻供进一步对齐；本阶段不将其称为硬件执行时间。

## 5. 离线测试覆盖（`test_control_backend.py`，7 passed）

- 正常完整下发：验证 `send_angles`→`set_gripper_value` 调用顺序、参数、trace 时间戳、`dispatched_action` 与 `requested` 一致、`RobotState` 反馈与 episode 记录字段；
- gripper 在 angles 成功后失败：`partial_dispatch=True`、`dispatched=True`、`dispatched_action` 保留已尝试动作、错误可见；
- angles 首次调用失败：无部分 gripper 调用、失败可见；
- 未验证安全配置：在调用后端前被拒绝（transport 无写调用）；
- `safe_stop`：锁存停用并抛 `HardwareWriteDisabled`，不调用任何停止/写 API；
- 断连/非法状态：返回读取错误；
- 真实配置守卫：`RobotInterface.from_config` 在实例化后端前拒绝写入/未验证配置，且 planned backend 未接入 `from_config`。

## 6. 进入真机运动的准入门槛（全部满足才可讨论启用）

1. `error_code2_diagnostic_report.md` 的厂商确认：错误含义、清除步骤、无残留故障；只读复核 `error_information=0`；
2. 现场完成 `onsite_checklist.md`：物理急停/断电、工作空间、硬件限位、最大速度/步长、夹爪有效范围、失效安全停止与超时行为均经现场验证并签署 `SafetyProfile`（`verified=true` 仅限授权的真机配置，不入库机器特定路径/凭据）；
3. 明确现场人员书面/口头授权与监督范围；首次运动只做最小、低速、可随时断电的点动验证；
4. 将真实 transport 的接入做成显式代码评审，并补充真实硬件急停/停止回路的现场测试记录；
5. 确认无并发进程占用串口，且 `RobotInterface`/Recorder 记录链路与数据留存策略符合现场要求。
