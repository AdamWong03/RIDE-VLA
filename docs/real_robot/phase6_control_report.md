# Phase 6 真实控制后端、手柄遥操作与现场验收准备报告

日期：2026-12-17（Asia/Shanghai）  
分支：`real-robot/jetcobot-nosd`（基于 `024dbf9`；不修改仿真训练主线 `aefd`）  
**状态声明**：本轮完成了真实控制后端、离线测试/代码审查、手柄遥操作体验与故障保护、现场验收清单与操作说明。**未执行任何真实机械臂运动或夹爪动作**：只有此前“一次授权清错”的授权，不能作为运动授权。Windows 物理环境下的真实三相机部署/验收与 5 条真实专家示范也**尚未执行**（当前工具环境无 Windows 物理设备/相机/GUI 访问权限，且需前置现场验收与单独授权）；不以合成测试替代真实验收，未生成虚假的真实采集结果或真实数据质量报告。

相关文档：
- 现场安全与真实控制验收简洁清单：[`phase6_onsite_control_checklist.md`](phase6_onsite_control_checklist.md)
- 手柄与录制操作说明：[`teleop_guide.md`](teleop_guide.md)
- 错误码 2 专项排查与已执行清错证据：[`error_code2_focused_investigation_20261217.md`](error_code2_focused_investigation_20261217.md)（2026-12-17 授权清错恢复 0，120 s 只读监测稳定；非运动授权）

## 1. 本轮交付与实际状态

| 交付项 | 状态 | 说明/证据 |
|---|---|---|
| 真实 pymycobot 控制后端 | 已实现并离线测试 | `real_robot/control_backend.py`、`real_robot/robot.py`、`real_robot/config.py`；默认配置仍 dry-run/只读 |
| 离线测试 | 已执行通过 | 本地 111 passed；Jetson 系统 Python 3.10.12 + pymycobot 3.4.6 临时副本 105 passed（全部测试均未打开真实串口/未发送运动） |
| 代码审查 | 已完成（见第 3 节） | 重点审查安全门禁、串口锁、自动运动/清错调用缺失、部分下发/停止 trace、手柄使能与故障锁存 |
| 现场安全验收记录 | **未执行（待现场）** | 尚无单独现场运动授权；已交付可签署清单，初始错误码 2 清错记录不替代运动验收 |
| 可用的手柄遥操作程序 | 已实现并离线验证 | L2 持续按压使能、步长选择、夹爪/录制控制、无自动归位/无 IK、故障锁存停止；见 `teleop_guide.md` |
| 简洁操作说明 | 已完成 | `teleop_guide.md`（按键表、安全行为、CLI、录制、速度/周期、时序汇总脚本） |
| 三相机实际采集结果 | **无法在本环境验收/采集** | 本环境无 Windows 物理相机/GUI/USB 访问权限；真实 Windows 双外置 + Jetson 腕部部署/预览/TimeSync/连续采集/光学同步须在具备 Windows 物理设备访问权限的环境现场执行；不以合成数据替代 |
| 第一批真实示范质量报告 | **未采集（被前置条件阻塞）** | 任务 `pick_place_red_block` / 指令 `Pick up the red block and place it in the tray.` 与试点手册/转换流程已就绪；需真实控制、安全保护、三相机同步均验收且获授权后采集 5 条真实示范，再自动合并/质量检查/正式转换/回放；当前没有真实示范数据可报告质量 |

## 2. 实现概要

### 2.1 真实控制后端与配置/安全门禁

- `real_robot/control_backend.py`
  - 新增真实 `PymycobotTransport`：**先获取单实例文件锁 `SingleInstanceLock`，再检查串口设备并懒加载构造 `pymycobot.mycobot.MyCobot`**；只转发只读 getter、绝对关节 `send_angles`、整数夹爪 `set_gripper_value` 与官方 `MyCobot.stop()`；不暴露/不调用厂商初始化位姿、自动运动、错误清除、模式/限位/标定、电源/舵机释放等 API；关闭时关闭串口并释放锁；错误/异常路径释放锁。
  - `PymycobotControlBackend`（保留 `PlannedPymycobotControlBackend` 兼容别名）：真实状态回读（`get_angles_coords` 无效时回退 `get_angles`+`get_coords`，检查 `get_gripper_value`/`get_error_information` 非 None、有限值与状态字段）；状态缓存带 TTL 且独立记录 getter 异常；构造时若传入 safety profile，则调用固件只读关节限位 getter，确认 profile 关节边界不超出固件范围，否则抛 `UnsafeActionError` 并拒绝启用；
  - 下发顺序固定“关节绝对目标 `send_angles` → 整数夹爪 `set_gripper_value`”，`dispatch_trace` 记录请求/实际下发动作、每次调用起止单调时间戳、完成布尔值、部分下发/错误、夹爪量化标记；`safe_stop` 调用 `transport.stop()`（官方 `MyCobot.stop()` / ProtocolCode.STOP）并记录完整 `last_stop_trace`，失败时保留错误并报告；
  - 夹爪目标在 `RobotInterface` 入口按后端声明的设备分辨率 `1.0` 归一化为整数，使 `requested`/`dispatched_action` 在记录中一致（不触发 validator 的 mismatch）。
  - `FakePymycobotTransport` 仅用于离线测试，新增 stop/固件限位/注入 stop 失败/关闭状态等能力；真实后端不依赖 FakeSystem、不使用 ROS mock/FakeSystem 状态。
- `real_robot/config.py`
  - 默认 `configs/real_robot/jetcobot.yaml` 保持 `robot.allow_hardware_writes: false`、`safety.verified: false` 且所有安全边界 `null`；新增 `robot.speed`/`gripper_speed`（1–100 命令参数，非安全限值）与 `SafetyProfile.verified_by`/`verified_at`。
  - 新增 `validate_real_safety_profile()`：真实 verified profile 必须具有非默认/非 mock `profile_id`、非空 `verified_by/verified_at`、6 关节 min/max 有限且 min≤max、3 维工作空间 min/max 必填有限且 min≤max、可选 orientation 成对合法、正 `max_joint_step_deg`/`max_gripper_step`、`0 <= gripper_min < gripper_max <= 100`、`allowed_error_codes` 严格等于 `[0]`（禁止白名单错误码 2）、`require_power_on`/`require_controller_connected` 必须为 true、正 `max_state_age_s`/`max_command_rate_hz`。
  - `load_config()`：真实后端 `verified: true` 时必须通过完整 profile 校验；`allow_hardware_writes: true` 必须同时 `verified: true`；默认未验证配置仍可加载为只读 dry-run；不完整/危险 verified profile 抛 `ValueError`；不自动填入名义限值。
- `real_robot/robot.py`
  - `RobotInterface.from_config()`：默认真实配置仍选 `PymycobotReadOnlyBackend`（只读 getter，写/safe_stop 禁用）；仅当配置显式 `allow_hardware_writes: true` 且完整必有审计字段的 `verified: true` 时才创建 `PymycobotTransport` + `PymycobotControlBackend`；调用方不能通过 `allow_write=True` 覆盖 `allow_hardware_writes=false`；构造失败时关闭并释放 transport；`cmd_robot_state` 强制 `allow_write=False`，诊断命令始终只读。
  - `RobotInterface` 默认 `allow_write=False`/`dry_run=True`；新增 `preview_action()` 只做状态+安全校验，取下发/速率/历史目标副作用，无硬件写；`request_action()` 异常时锁存 `_stopped`，对下发失败/部分下发/反馈读取失败自动尽力调用后端 `safe_stop` 并把 `auto_stop` 信息写入 `dispatch_trace`（不自动清错/不自动恢复）；`safe_stop` 返回后端 stop trace；`preview_action` 也应用夹爪整数归一化。
  - 单实例锁仍为 POSIX `flock` 文件锁；`RobotInterface` 只依赖显式 `SafetyProfile`（未验证拒绝全部动作）。

### 2.2 手柄遥操作与故障锁存

- `real_robot/config.py` / `joystick.py`：`JoystickConfig` 增加 L2 持续按压使能（默认 axis 5 阈值 0.99 或 button 8；均未配置则失效关闭）、步长减键改左摇杆按下 button 13 避开 L2、START 录制切换键、可选标记/中止键；`JoystickIntent` 增加 `enable`；`LinuxJoystick` 读取出现 OSError（如拔出手柄）时关闭失效 fd 并标记 `connected=false`/error，`snapshot` 反映断连；`MockJoystickSource` 新增仅测试用的 `auto_cycle_axis`。
- `real_robot/teleop.py`：预览目标从实测状态初始化（无自动 home/初始化动作）；未按使能或 SELECT 重置时目标回实测状态并只走 `preview_action`（带 `deadman_released`/`reset_target_preview_only`，不下发/不记录执行动作）；有效运动/夹爪请求必须按住使能；重复目标抑制（`duplicate_target_suppressed`）；SELECT 仅重置预览（`reset_target_preview_only`），无自动归位；只做关节空间，不实现末端 IK；`TeleopTick` 暴露 `enable_held`/`action_requested`。
- `real_robot/runtime.py`
  - `_check_robot_health` 对错误码缺失/非白名单（默认仅 0）、power/controller 异常、paused 锁存故障；`_robot_loop` 对状态读取异常锁存；`_teleop_loop` 对手柄断连、teleop 下发/状态失败、反馈读失败、接口已锁存等锁存；`_latch_fault` 调用 `robot.safe_stop`、写 `safety_stop` 事件（含 stop_result/backend trace/error）、更新 hub 并自动中止活动录制（`aborted`，不能标记成功）；故障锁存后不再执行 teleop tick 或开始新录制，不自动恢复/不清错。
  - 修复手柄断连仅置空 axes 不锁存的问题；运行时 `safe_stop()`（操作员停止）同样锁存、写完整事件并中止活动录制。
  - 只有 `tick.action_requested=True` 的动作才写入 `actions.jsonl`；空闲/未按使能/SELECT/重复预览不产生“accepted 但未下发”的脏动作记录；录制中保留安全事件与动作 trace。
  - 手柄 START/标记/可选中止键在独立 teleop/ui 模式控制本地录制；`JetsonService` 托管分布式会话时设 `gamepad_recording_control=False`，忽略这些本地手柄键，确保 Windows UI 会话状态权威且不脱同步。
  - `stop()` 在真实写入模式且尚未停止时尽力发送一次 `runtime_shutdown` 安全停止；不自动清错。
- `real_robot/cli.py`：`teleop` 启动打印模式（dry-run vs REAL-WRITE）、后端/profile/allow_write/dry_run、完整按键提示；键盘 `r/s/f/a/x/q`（`a` 仅中止活动录制，无录制时提示用 `x`；`x` 安全停止并锁存）；`cmd_robot_state` 强制只读；`--task-id`/`--instruction` 默认保持原样，现场使用 `pick_place_red_block` 与规定指令。
- `scripts/real_robot/summarize_control_timing.py`：只读离线汇总 episode 的状态读取延迟、状态/动作周期、下发调用耗时、请求→下发/下发→反馈延迟和 `safety_stop` 事件，供现场 3.4 验收使用；未引入与当前实验无关的模块，不修改仿真主线。

## 3. 代码审查记录（离线评审）

审查方式：逐文件核对调用面与门禁、检查测试覆盖、在本地和 Jetson Python 3.10.12 环境运行全部测试（不触碰真实串口/不发送运动）。无外部在线代码审查服务可用。

| 审查点 | 结论/处理 |
|---|---|
| 是否复用厂商启动即自动运动代码 | 否。真实 transport 只实例化 `MyCobot` 并显式调用白名单 getter/`send_angles`/`set_gripper_value`/`stop`；无 `init_pose`、无 `set_angles([0,...])`、无 `set_fresh_mode`、无舵机释放/清错/标定调用；测试断言 transport 不暴露 `clear_error_information`/`set_fresh_mode`/`send_radians`/`power_on`/`set_gripper_calibration`/`release_all_servos`。 |
| 是否依赖 FakeSystem 模拟状态 | 否。真实状态只来自 pymycobot getter；`MockRobotBackend`/`FakePymycobotTransport` 仅测试/dry-run mock 路径；`from_config` 非 mock 后端不实例化任何模拟状态。 |
| 默认 dry-run/只读 | 保留。默认 yaml `allow_hardware_writes=false`、`verified=false`；`load_config`/`from_config` 拒绝缺字段/未验证写入；`from_config(real_cfg, allow_write=True)` 未配置显式写入时抛 `HardwareWriteDisabled`；`robot-state` 强制只读。 |
| 单实例串口管理 | `PymycobotTransport` 在打开串口前获取 `SingleInstanceLock`；测试验证持锁/竞争锁时不构造 `MyCobot`，关闭后释放锁可再次获取；真实后端关闭串口；`close` 路径兜底。 |
| 真实 profile 审计与名义极限 | 必须 `verified_by/verified_at`、唯一非默认 profile id、完整限值/工作空间/夹爪范围、`allowed_error_codes==[0]`、强制 power/controller；默认 yaml 全 null；固件只读限位 getter 校验 profile 关节范围不超出固件（超限启动失败并关闭 transport）；不把 nominal 值当 safe range。 |
| 错误状态检测 | 状态读取检查 `get_error_information` 非 None 并转 int；`SafetyValidator` 拒绝非允许错误码（默认仅 0）、power/controller 异常、paused、state stale、NaN/非法；runtime robot loop 对错误码/状态异常主动锁存停止；没有清错/白名单绕过代码。 |
| 动作校验与下发 | 全部经 `RobotInterface.request_action()` → `SafetyValidator`；步长、关节/夹爪/工作空间、速率、状态年龄等显式 profile；检查动作有限值；夹爪整数分辨率在接口归一化并保持 requested/dispatched 记录一致；只在下发成功/部分下发/反馈状态等明确标记；部分下发 `partial_dispatch=true` 且 `dispatched=true`/`accepted=false`。 |
| 完整日志 | actions 记录 requested/dispatched/feedback/dispatch_trace 时间戳；stop 返回/事件保存 `last_stop_trace`、backend_stop_called/error；录制中 `safety_stop` 事件带 stop_result 与后端 trace；实际动作记录仅来自 `action_requested`，不含空闲预览脏动作；时序汇总脚本支持验收测量。 |
| 停止路径 | `safe_stop` 锁存 stop；真实写入调用官方 `MyCobot.stop()` 并记录 trace；下发失败/反馈失败自动停止；操作员 `x`/可选中止键/手柄断连/状态错误等 runtime 锁存并中止录制；**物理急停仍是主停止手段，`MyCobot.stop()` 实际减速/停止行为必须现场实测，未验证前不宣称安全停止已验证**。 |
| 遥操作 UX 与共享安全层 | L2 持续按压使能（未配置使能字段失效关闭）；未按/空闲/SELECT/重复目标只预览不下发；SELECT 只重置预览，启动无自动归位/无 IK；步长边沿调节；夹爪增量/预置；录制键/终端热键；遥操作与未来策略共用 `Action` + `RobotInterface.request_action()` + `SafetyValidator` + 录制；`JetsonService` 分布式会话禁用手柄录制/标记键防止状态脱同步。 |
| 异常不自动恢复/不清错 | runtime 故障锁存后跳过遥操作、拒绝新录制、自动中止活动录制；无自动 clear_error、无自动初始化/恢复代码；重启进程是显式人工恢复路径；测试覆盖断连不恢复。 |
| 本地安全不依赖 Windows | 实时安全线程、使能、故障锁存、`safe_stop`、录制中止全部在 Jetson runtime 本地执行；Windows UI 无运动端点（全部 POST 405 的既有测试保持）；分布式服务禁用本地录制键是会话状态一致性而非把安全交给 Windows。 |
| 串口/并发与状态缓存 | `MyCobot` 自带线程锁；`PymycobotControlBackend` 状态缓存有锁且记录 getter 错误；缓存 TTL 只覆盖状态字段，角度/夹爪/错误码每次读取；现场必须实测周期/延迟并设置 profile/cache 参数（不声称当前默认 TTL 验证过安全实时性）。 |
| 残余风险（必须现场/后续确认） | 1) `MyCobot.stop()` 的真实减速/停止语义/延迟未在真机验证；2) 软件非原子下发（关节成功、夹爪失败）会部分执行，现场需规定停止/人工处理 SOP；3) 无独立硬件看门狗，需物理急停/断电与厂商安全回路；4) 串口锁仅在单机本地文件系统有效；5) pymycobot `is_moving` 等状态字段 TTL 仅用于状态展示/故障检测辅助，不当作位置闭环；6) 手柄物理映射/方向需现场逐项确认；7) 所有真实运动仍需单独现场授权。 |

## 4. 离线测试与静态验证结果（实际执行）

测试环境/命令（均未打开真实串口、未发送真实运动；`FakePymycobotTransport`/`MockRobotBackend` 仅离线 mock）：

1. 本地沙箱（Linux x86_64，Python 3.10，pytest，CPU）：

```bash
PYTHONPATH=/tmp/pydeps:. python3 -m pytest -q real_robot/tests tests/test_real_robot_contract.py --disable-warnings
# 实际结果：111 passed in 42.78s（完整日志见 test_logs/phase6_pytest_sandbox_20261217.log）
```

2. Jetson 系统环境（`jetson@192.168.124.36`，Python 3.10.12，已安装 pymycobot 3.4.6/opencv 4.10.0/numpy/pyyaml/pytest 7.4.4；代码仅上传到 `/tmp/phase6_robot_check` 临时目录执行离线测试，未修改 `/home/jetson/RIDE-VLA`，未打开真实串口/未发送运动）：

```bash
cd /tmp/phase6_robot_check
PYTHONPATH=. python3 -m pytest -q real_robot/tests --disable-warnings
# 实际结果：105 passed in 39.18s（完整日志见 test_logs/phase6_pytest_jetson_20261217.log）
# 其中 Phase 6 核心 tests/test_control_backend.py + test_teleop.py + test_robot.py：
# 实际结果：51 passed in 2.60s
```

（本地多出的 6 项为 `tests/test_real_robot_contract.py` 真机训练契约测试；Jetson 临时副本未包含该顶层测试文件。）

3. 时序汇总脚本冒烟：在离线 mock episode 上运行 `scripts/real_robot/summarize_control_timing.py` 返回 0 并输出状态/动作周期、读取延迟字段（mock backend 无真实 `dispatch_trace` 时下发耗时为 null；真实控制后端会填充 trace）。

### 4.1 覆盖要点（相关测试文件）

- `real_robot/tests/test_control_backend.py`：完整下发与 trace/记录字段、部分下发（角度成功后夹爪失败）、角度失败无部分夹爪、夹爪整数归一化与 trace、反馈读失败自动停止锁存、未验证 profile 不可启用写、`safe_stop` 调用 transport stop + trace、stop 失败上报并锁存、断连/非法状态、固件关节限位校验（超限/读取失败）、真实 `PymycobotTransport` 假 `MyCobot` 工厂转发/量化/关闭/锁顺序与竞争（打开前持锁、关闭后释放）、缺串口/锁占用不构造 `MyCobot`、默认配置拒绝写入、完整 verified 本地配置经 `from_config` 接入 `PymycobotControlBackend`（monkeypatch transport）并正确下发/关闭、超固件限位时构造失败并关闭 transport、12 类不完整/危险 verified profile 拒绝、mock profile 不可冒充真实。
- `real_robot/tests/test_teleop.py`：Linux js_event 解析、手柄断连 OSError 标记、映射/主轴抑制/使能轴或键/R2 预置/SELECT/步长减键无 L2 冲突、Mock 自动循环轴、控制器死区使能释放/空闲不请求/重复抑制/SELECT 仅预览/未验证拒绝/锁存拒绝、runtime 使能释放无下发与活动输入 mock 下发、手柄断连锁存停止+中止录制+重连不恢复、错误码/状态读错误锁存、下发失败锁存、独立手柄录制切换与分布式服务模式忽略、`JetsonService` 相关分布式会话测试等。
- `real_robot/tests/test_robot.py`：既有安全校验器/只读后端/锁/配置守卫测试，补充下发失败锁存与重置。
- 既有 recorder/validator、UI/CLI、distributed、windows_ui 测试更新为主动手柄输入（避免旧“空闲自动动作”假设），全部通过；UI 只读 POST 405、mock 全链路录制与校验仍通过。

**重要**：以上全部为离线/mock/假 transport 测试，不等于真机安全验证；真实机械臂运动、夹爪动作、真实 Windows 三相机部署和真实示范采集均尚未执行。

## 5. 尚未执行/当前阻塞项（必须如实保留）

1. **真实控制现场验收**：尚无单独现场运动授权，未执行任何 `send_angles`/`set_gripper_value`/真实 `stop` 动作；未验证物理急停、实际关节方向/反馈、夹爪范围、实际控制周期/通信延迟、停止/手柄失联/通信异常真机行为；现场验收签发表为空白。下一步由现场人员按 `phase6_onsite_control_checklist.md` 执行并签署，且只在获得单独授权后设置 git-ignored 本地 verified+allow_hardware_writes 配置。
2. **真实三相机系统部署**：本工具环境无 Windows shell/GUI/物理 USB 相机访问权限，无法在 Windows 上实际部署两台外部相机、绑定身份、打开统一 UI 查看三路真实预览、做真实 TimeSync/连续采集/光学同步标记验证；不以合成 external 相机结果冒充真实三相机采集结果。需在具备 Windows 物理设备访问权限的环境中按既有 phase4/distributed 文档与 `phase6_onsite_control_checklist.md` 执行并保存截图/日志。
3. **第一批真实专家示范**：任务 ID `pick_place_red_block`、指令 `Pick up the red block and place it in the tray.` 与试点手册/合并/校验/formal 转换/回放流程已就绪，但真实控制验收与三相机验收均未完成，未采集 5 条真实示范，因此没有真实示范数据质量报告可出具；不伪造数据或质量结果。
4. **GitHub 远端推送**：当前环境无可用 GitHub 凭据，仅做本地分支提交；不将 SSH/GitHub 凭据写入任何文件/日志/命令历史文件。

## 6. 现场下一步（顺序）

1. 在 Jetson 上部署本轮提交并保持默认配置 dry-run；先按 `phase6_onsite_control_checklist.md` 第 0–2 节完成授权、物理急停/空间/只读错误码确认、本地配置准备与 dry-run 手柄映射确认。
2. 取得单独现场运动授权后，按第 3 节逐项完成低速小幅度关节控制、六关节方向/真实反馈、夹爪方向与可用范围、实际控制周期/通信延迟、停止/手柄失联/通信异常保护验证；逐项记录并签署，任何异常按停止判据立即停止、不自动清错/恢复。
3. 在 Windows 物理环境完成真实三相机部署、预览、TimeSync、连续采集与光学同步验收并保存实际证据；随后按 `pilot_pick_place_manual.md` 采集 5 条真实示范，自动合并/质量检查/formal 转换/可视化回放（原始数据/本地配置不入库）。
4. 将 GitHub 推送放到有本地授权凭据的环境执行（只推 `real-robot/jetcobot-nosd`，不修改 `aefd`）。
