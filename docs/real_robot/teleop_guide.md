# JetCobot 手柄遥操作简明操作说明（Phase 6）

适用分支：`real-robot/jetcobot-nosd`。**默认配置 `configs/real_robot/jetcobot.yaml` 仍为 dry-run/只读（`allow_hardware_writes: false`、`safety.verified: false`）；真实运动必须先按 [`phase6_onsite_control_checklist.md`](phase6_onsite_control_checklist.md) 完成现场安全验收并取得单独、明确的现场运动授权。此前的清错授权不构成运动授权。**

所有动作（遥操作与未来 VLA 策略）共用 `RobotInterface.request_action()`、`SafetyValidator(SafetyProfile)` 与本机 Recorder 日志；没有网页运动端点，Windows/网页不能绕过 Jetson 本地安全层。物理急停始终是主安全停止手段，软件 `MyCobot.stop()` 仅作辅助且须现场实测确认。

## 1. 默认按键与摇杆映射（DragonRise `/dev/input/js0`）

映射来自厂商手册/历史设备记录，**现场使用前必须用 `joystick-probe --print-events` 与 dry-run 预览逐项确认物理轴/按键与方向**；差异可在本地配置修改，不修改仓库默认值。

| 物理输入 | 配置字段（默认值） | 功能 |
|---|---|---|
| 左摇杆 上下 | axis `1`，sign `-1` | J1 正/负（每次 tick 一个 `step_deg`） |
| 左摇杆 左右 | axis `0`，sign `-1` | J2 正/负 |
| 十字键 上下 | axis `7`，sign `-1` | J3 正/负 |
| 右摇杆 上下 | axis `3`，sign `-1` | J4 正/负 |
| 右摇杆 左右 | axis `2`，sign `-1` | J5 正/负 |
| B / X | button `1` / `3` | J6 正 / 负 |
| A / Y | button `0` / `4` | 夹爪增大 / 减小（每 tick 一个 `gripper_step`） |
| R1 | button `7` | 夹爪预置为 `teleop.gripper_close_value`（默认 20，**现场标定后修改**） |
| R2 / R2 扳机 | button `9` / axis `4` | 夹爪预置为 `teleop.gripper_open_value`（默认 100，**现场标定后修改**） |
| **L2 扳机（按住）** | axis `5` 归一化 ≥ 0.99 **或** button `8` | **持续按压使能（deadman）**；未按住时不请求/不下发任何关节或夹爪动作 |
| L1 / 左摇杆按下 | button `6` / `13` | 步长增大 / 减小（边沿触发，范围 `step_min_deg..step_max_deg`，默认 1–3°，初始 2°） |
| SELECT | button `10` | 仅把预览目标重置为当前实测状态（无运动、**不是自动归位**） |
| START | button `11` | 独立 teleop/ui 模式下切换本地录制开始/停止；由 `JetsonService` 托管分布式会话时忽略此键（由统一 UI 会话控制） |
| 可选标记/中止键 | `mark_success_button` / `mark_failure_button` / `abort_button`（默认 null） | 本地配置可绑定；中止键触发安全停止并锁存；分布式服务模式下忽略 |

说明：

- `enable_axis: null` 且 `enable_button: null` 时为失效关闭（永远不使能），不会默认允许运动。
- 本实现仅做关节空间遥操作，**不实现末端 IK**；启动时预览目标从当前实测状态初始化，**没有自动归位/初始化位姿**；归位需单独验证和授权，不能通过 SELECT 或启动实现。
- 夹爪预置 20/100 与步长 2°/1–3° 只是初始 UI 默认值，不是经现场验证的安全范围；现场标定后在 git-ignored 本地配置中设置 `teleop.*`、`joystick.*` 与 `safety.gripper_min/max`。

## 2. 使能与安全行为

1. **按住 L2 使能 + 操作摇杆/夹爪键**：每个 teleop tick（默认 10 Hz）把预览目标按步长推进，并调用 `RobotInterface.request_action()` 校验；只有校验通过且为真实写入模式才下发。未按 L2、无动作请求、SELECT 重置或目标与上一次请求重复时只做 `preview_action` 预览校验，**不会下发，也不会写入录制动作记录**。
2. **松开 L2**：立即停止新动作请求，并把预览目标重置到当前实测状态；机械臂完成最后一个小步进后停止（这是离散小步进控制行为，不是急停）。需要立即停止时使用物理急停；授权现场可测试软件安全停止键 `x`。
3. **异常自动锁存停止**（Jetson 本地执行，不依赖 Windows 网络）：手柄断开、状态读取失败、错误码非 0/缺失、电源或控制器连接异常、`is_paused`、下发失败/部分下发、下发后反馈读取失败，都会锁存停止：调用后端 `MyCobot.stop()`（真实写入模式下；须现场验证其减速/停止行为）、中止当前录制（`status=aborted`，不能标记成功）、写入 `safety_stop` 事件与完整 trace，并拒绝后续动作与新的录制。**不会自动清错、不绕过保护、不自动恢复运动**；需现场检查后重启进程。
4. 手柄断连启动也会立即锁存故障并停止（不会用“无手柄”状态继续运动）。
5. 默认/未验证配置或错误状态时，只读预览仍拒绝动作（`safety_profile_unverified`、`robot_error_code_nonzero` 等），不会下发。

## 3. 启动命令

从仓库根目录运行（Jetson 上 `export PYTHONPATH=.`）。**先 dry-run 确认映射与候选动作**：

```bash
# 只读：手柄探测 + 当前映射/意图（只读设备，不控制机械臂）
python3 -m real_robot joystick-probe --config configs/real_robot/jetcobot.yaml --seconds 3 --print-events

# 只读：机械臂状态/错误码（即使本地配置打开写入，robot-state 也强制只读通道）
python3 -m real_robot robot-state --config configs/real_robot/jetcobot.yaml --samples 5 --interval 0.2

# dry-run 遥操作预览（不下发；按 L2+摇杆看候选目标，SELECT 重置预览）
python3 -m real_robot teleop --config configs/real_robot/jetcobot.yaml \
  --task-id pick_place_red_block \
  --instruction "Pick up the red block and place it in the tray."
```

现场安全验收签署且获得单独运动授权后，使用本地 git-ignored 配置（如 `configs/real_robot/jetcobot.local.yaml`）启动真实控制：

```bash
# 本地配置需完整 safety profile + verified_by/verified_at + robot.allow_hardware_writes: true
# 启动前确认物理急停可用、工作空间清空、无其他进程占用 /dev/mycobot、单人操作/监督就位
python3 -m real_robot teleop --config configs/real_robot/jetcobot.local.yaml \
  --task-id pick_place_red_block \
  --instruction "Pick up the red block and place it in the tray." \
  --episodes-dir data/real_robot/episodes
```

启动输出会打印当前模式：`Dry-run teleop started (writes disabled)` 或 `REAL-WRITE teleop started ...`、backend、profile、`allow_write`、`dry_run`。真实写入必须同时满足：配置中 `safety.verified: true`（完整审计 profile，`verified_by`/`verified_at` 非空，关节/工作空间/步长/夹爪范围完备，`allowed_error_codes` 仅 `[0]`，要求 power/controller 检查）、`robot.allow_hardware_writes: true`；backend 构造函数还会读取固件限位 getter 检查 profile 关节限位不超出固件范围，失败即关闭串口并拒绝启动。

鼠标/键盘不足时也可用统一 UI 查看状态；HTTP UI 仍为只读（POST 全部 405），不提供运动接口。分布式三相机会话（`JetsonService` + Windows UI）的录制开始/停止/成功标记由 UI 会话流程管理，此时手柄 START/标记键被忽略以免破坏分布式会话；本地机械臂控制仍由 Jetson 本地手柄 + 安全层执行。

## 4. 录制操作

**独立 `teleop` 终端/FIFO 交互**（终端焦点在运行时按键）：

| 键 | 功能 |
|---|---|
| `r` | 开始/停止录制（`--task-id`/`--instruction` 写入 episode 元数据；停止为 `completed`，仍需 `s` 标记成功） |
| `s` | 标记人工成功（`success=true`） |
| `f` | 标记人工失败（`success=false`） |
| `a` | 中止当前录制（`status=aborted`、`manual_abort=true`、`success=null`）；无活动录制时只提示，不触发停止 |
| `x` | 软件安全停止：锁存停止；真实写入模式调用后端 `MyCobot.stop()`；若正在录制会自动中止该 episode |
| `q` | 退出；真实写入模式下若尚未停止会先尽力发送一次关闭安全停止再关闭串口 |

- 手柄 START 在独立 `teleop`/本地 `ui` 模式下等价于 `r` 切换录制；可选 `mark_success_button`/`mark_failure_button` 等价于 `s`/`f`；`abort_button` 等价于安全停止（会中止录制）。
- 交互式终端中按键才生效；非交互 `--duration` 模式可用手柄按钮（独立模式）或 API。
- 录制目录 `data/real_robot/episodes/<episode_id>/`（或用 `--episodes-dir`），包含 `meta.json`、`COMPLETE`、`events.jsonl`、`robot_state.jsonl`、`actions.jsonl`、`camera_<name>/frames.jsonl` 与图像；原始/大规模数据不要提交 Git。
- 仅实际请求的动作（`request_action`）会写入 `actions.jsonl`；空闲/未按使能/SELECT/重复预览不产生“accepted 但未下发”的脏动作记录。真实写入动作记录包含 `requested`、`dispatched_action`、完整 `dispatch_trace`、各阶段单调时间戳与 `feedback_state`；失败/部分下发和 `safety_stop` 均保留。
- 发生任意故障锁存后，录制会被自动中止，不能在该 runtime 内重新开始录制；检查现场并重启进程后再测。

## 5. 速度、步长与周期

- **步长**：`teleop.step_default_deg` / `step_min_deg` / `step_max_deg`（默认 2°/1°/3°），L1/左摇杆按下调节；每 tick 各方向目标增加一个 `step_deg`。夹爪 `teleop.gripper_step`（默认 2）。
- **硬件速度**：`robot.speed`（关节）与 `robot.gripper_speed`（夹爪），pymycobot 1–100；这是命令速度参数，不是安全运动范围的证明，必须在本地配置按厂商资料与现场实测明确填写。真实控制每次动作按“绝对关节目标 `send_angles(..., speed)` → 整数夹爪值 `set_gripper_value(..., gripper_speed)`”顺序发送（夹爪目标按设备整数分辨率 1 归一化，requested/dispatched 记录一致）。
- **控制周期**：`teleop.loop_hz` 默认 10 Hz（状态轮询与遥操作同周期）；`robot.status_cache_ttl_s` 默认 1.0 s 仅缓存 `is_moving/is_paused/fresh_mode/power/controller`，状态/错误码/角度/夹爪每次读取。现场必须实测实际控制周期与通信延迟并按结果调整本地配置的 `max_state_age_s`/`max_command_rate_hz`/`status_cache_ttl_s`。
- 录制后用离线脚本汇总实际时序（只读分析文件）：

```bash
python3 scripts/real_robot/summarize_control_timing.py data/real_robot/episodes/<episode_id> \
  --json-out /tmp/control_timing.json
```

输出包括状态读取延迟、实际状态/动作周期、`send_angles`/`set_gripper_value` 调用耗时、请求→下发完成、下发→反馈状态延迟与所有 `safety_stop` 事件及后端 stop trace。所有时间为主机单调时钟围绕 SDK 调用返回的时刻，**不是硬件曝光时间或执行器到位时间**。

## 6. 故障与异常快速处理

1. 任何异常（异常方向/幅度、碰撞风险、异响、掉落、错误码非 0、手柄/通信异常、急停触发）：**立即使用物理急停/断电**。
2. 记录现象与时间；若进程仍在运行可按 `x` 触发软件安全停止并锁存，或直接结束进程；不要尝试在锁存状态下继续操作或自动清错。
3. 保留 `data/real_robot/episodes/<episode_id>/` 原始目录、`events.jsonl` 中的 `safety_stop` trace 与现场记录；该 episode 不得用于正式训练。
4. 现场排查并按安全流程重新上电/复位后，再重新运行 dry-run 确认，必要时重新签署/授权。
