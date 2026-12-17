# NOSD 真机试点：最小可用专家示教采集系统（JetCobot + Jetson）

分支：`real-robot/jetcobot-nosd`（从 `aefd` 创建，不修改仿真训练主线）。  
代码目录：`real_robot/`、配置：`configs/real_robot/jetcobot.yaml`、文档：`docs/real_robot/`。

> **最新状态（2026-12-17，Phase 6）**：JetCobot 错误码 2 已通过一次现场授权的 `clear_error_information()` 恢复为 0，并完成 120 s 只读监测稳定（证据见 [`error_code2_focused_investigation_20261217.md`](error_code2_focused_investigation_20261217.md)；**清错授权不是运动授权**）。Phase 6 已实现真实 `PymycobotTransport`/`PymycobotControlBackend` 并接入 `RobotInterface.from_config`：默认 `jetcobot.yaml` 仍 dry-run/只读、`verified: false`；仅 git-ignored 本地配置显式 `safety.verified: true`（完整审计 profile）+ `robot.allow_hardware_writes: true` 才启用真实控制，启动前用固件只读限位 getter 校验 profile 关节范围。手柄遥操作已增加 L2 持续按压使能、步长选择、夹爪/录制控制、无自动归位/无末端 IK、故障锁存停止与完整日志。**尚未执行任何真实运动**；Windows 物理环境下的真实三相机部署与 5 条 `pick_place_red_block` 示范仍待现场验收（当前环境无 Windows 物理相机访问权限，不能用合成测试替代验收）。请直接阅读：
> - 手柄操作：[`teleop_guide.md`](teleop_guide.md)
> - 现场安全与真实控制验收清单：[`phase6_onsite_control_checklist.md`](phase6_onsite_control_checklist.md)
> - Phase 6 实现、代码审查、离线测试结果与阻塞项：[`phase6_control_report.md`](phase6_control_report.md)
>
> 以下第 1–11 节保留为历史阶段记录，其中“真实写入禁用 / 错误码 2 未解决 / Planned 后端”等旧表述已被本节与 Phase 6 文档取代。

当前阶段目标：在 **Yahboom JetCobot + Jetson Orin NX** 上建立可运行、可离线验证的专家示教采集链路——状态读取、相机采集、手柄映射、dry-run 遥操作动作预览、episode 录制、质量校验、本地只读监控 UI。**所有真实硬件写操作默认禁用**，真实机械臂只做只读查询；本次交付不包含任何真机运动/夹爪写路径，也未进行真机运动测试。

## 1. 架构与数据流

```
DragonRise /dev/input/js0 ──► JoystickMapper ──► TeleopController ──┐
 (只读 8 字节 js_event)         (意图/步长/夹爪)     (候选绝对关节目标)  │
                                                                    ▼
/dev/mycobot ─(getter only)─► PymycobotReadOnlyBackend ──► RobotInterface.request_action()
 (1000000 baud, pymycobot)     + SingleInstanceLock          │ 1. SafetyValidator (显式 SafetyProfile)
                                                             │ 2. dry-run / mock dispatch
                                                             ▼
UVC /dev/video0 ──► CameraInterface ──► CameraStream ──► CommandResult (requested/accepted/dispatched/timestamps)
(by-path, YUYV, 无旋转)     (帧时间戳/掉帧)      │
                                                  ▼
                                  EpisodeWriter ──► <episodes_dir>/<episode_id>/
                                    ├ meta.json / COMPLETE / events.jsonl
                                    ├ robot_state.jsonl
                                    ├ actions.jsonl
                                    └ camera_<name>/frames.jsonl + frames/*.png
                                                  │
                                                  ▼
                       DatasetValidator ──► 逐条轨迹 + 数据集质量报告 (JSON/Markdown)
                                                  │
                       DryRunRuntime / LiveHub ──► 本地只读 UI (/、/state、/stream MJPEG、/healthz；POST 全部 405)
```

模块（`real_robot/`）：

| 文件 | 职责 |
|---|---|
| `types.py` | `Action`（6 绝对关节目标 + 1 夹爪目标）、`RobotState`、`CommandResult`；所有字段单位与双时间戳（monotonic/wall ns）显式化 |
| `config.py` | 配置 dataclass、`load_config`、`mock_config`；`SafetyProfile` 与 SDK 名义限位分离；真实配置 `verified: false`、限位为 `null`；`load_config` 拒绝非 mock 后端的 `verified: true` 或 `allow_hardware_writes: true` |
| `robot.py` | `RobotInterface`（共享动作安全校验层，dry-run 默认）、`SafetyValidator`、`SingleInstanceLock`（`flock` 串口互斥）、`MockRobotBackend`、`PymycobotReadOnlyBackend`（仅 getter；`apply_action`/`safe_stop` 抛 `HardwareWriteDisabled`） |
| `cameras.py` | `CameraInterface`（by-path 解析、帧序号/双时间戳/宽高/像素格式/掉帧统计、形状校验、无旋转）、`OpenCVCameraSource`、`SyntheticCameraSource`、`CameraStream`、`CameraFrameWriter`（每相机异步队列）、`collect_cameras` |
| `alignment.py` | 纯时间戳最近邻对齐诊断与 `stream_stats`；禁止按帧序号配对 |
| `joystick.py` | `LinuxJoystick`（只读 `/dev/input/js*`）、`JoystickMapper`（候选映射 + 死区 + 主轴抑制 + 步长/夹爪/重置意图）、`probe_joystick`、`MockJoystickSource` |
| `teleop.py` | `TeleopController`：从实测状态初始化预览目标（启动时不发送初始位姿），每次 tick 生成候选动作并交给 `RobotInterface.request_action()`；不直接写硬件 |
| `recorder.py` | `EpisodeWriter`：episode 元数据、状态/动作/事件/相机帧落盘、人工成功标记、中止/异常退出语义、`COMPLETE` 标记（原子写 + fsync） |
| `validator.py` | `DatasetValidator`：丢帧/无效帧、时间戳单调性、多相机偏差、动作-状态对齐、NaN/非法状态/异常动作、轨迹完整性、元数据与文件一致性；逐条 + 数据集 JSON/Markdown 报告 |
| `runtime.py` | `DryRunRuntime` + `LiveHub`：状态轮询线程、相机线程、手柄/遥操作线程、录制 API（`start_recording` / `mark_success` / `stop_recording(aborted=...)`）、`safe_stop` 锁存；默认 dry-run，仅测试可显式开启 mock 模拟写入 |
| `ui.py` | 纯标准库 `ThreadingHTTPServer` + 单页 HTML（无前端框架）；只读展示相机 MJPEG、机器人反馈/错误码、手柄与候选动作、录制状态/计数、同步与掉帧、最近事件；所有 POST 返回 405 `read_only_ui` |
| `cli.py` / `__main__.py` | 全部命令行入口 |

## 2. 安全边界（本阶段硬性约束）

- **真实硬件写入在代码层被禁用**：`configs/real_robot/jetcobot.yaml` 中 `robot.allow_hardware_writes: false`、`safety.verified: false` 且所有限位为 `null`；`load_config` 对 `backend: pymycobot` + `allow_hardware_writes: true` 或 `safety.verified: true` 直接报错拒绝加载。`PymycobotReadOnlyBackend` 只调用只读 getter（`get_angles_coords`/回退 `get_angles`+`get_coords`、`get_gripper_value`、`get_error_information`、状态查询），写方法与 `safe_stop` 均抛 `HardwareWriteDisabled`。
- **未验证安全配置拒绝一切动作**：`SafetyValidator` 在 `verified: false` 时对所有动作报 `safety_profile_unverified:<id>`；真机当前 `error_code=2` 也会触发 `robot_error_code_nonzero:2`。真机 dry-run UI 中 `teleop.accepted=false`，动作仅作为预览/诊断记录，不会下发。
- **UI 只读**：绑定 `127.0.0.1`，没有运动/录制控制端点，任何 POST 返回 405；即使网页被远程访问也不能使能机械臂。
- **遥操作与未来策略共用同一安全入口**：两者都必须调用 `RobotInterface.request_action()`，经同一 `SafetyValidator` 校验与同一录制路径记录；启动时不自动发送初始位姿（预览目标仅从实测状态初始化）。
- **未完成轨迹不自动视为成功**：缺 `COMPLETE`、`status=recording/aborted/error`、`manual_abort=true` 或未 `mark_success(True)` 的轨迹，`valid_demonstration` 恒为 false；非 completed 轨迹的 `success` 强制为 `null`。
- **重要声明**：本仓库中的 mock/合成数据测试只验证代码逻辑与数据链路，**不是真机安全验证**。真实机械臂首次运动、夹爪动作、带写入的遥操作与闭环策略执行必须先完成 `docs/real_robot/onsite_checklist.md` 中现场人员确认的最小操作清单，并由现场人员明确授权与监督。

## 3. 环境

- Jetson（`ssh jetson@192.168.124.36`，Jetson Orin NX 16GB，L4T R36.4.7 / Ubuntu 22.04.5）：系统 Python 3.10.12，已存在 `pymycobot 3.4.6`、`opencv 4.10.0`、`numpy 1.23.5`、`pyyaml 6.0.2`、`pytest 7.4.4`；无需安装 OpenPI 训练环境，也无需改动厂商原始目录。
- 设备：`/dev/mycobot -> ttyUSB1`（1,000,000 baud）、UVC 相机 by-path `/dev/v4l/by-path/platform-3610000.usb-usb-0:2.2:1.0-video-index0 -> video0`（`0c45:6340`，无序列号，最大 640×480 YUYV）、手柄 `/dev/input/js0`（DragonRise `0079:181c`，设备名 `Controller`）。
- 本机任何装有 Python 3.10+、`numpy`、`pyyaml`、`opencv-python`、`pytest` 的 Linux 环境可运行 mock/合成数据测试与 CLI（不需要 pymycobot；只有 `pymycobot` 后端懒加载导入）。

## 4. 启动命令

以下命令均从仓库根目录运行（Jetson 上把代码放在任意非厂商目录，例如 `/tmp/nosd_real_robot_test` 或你自己的工程目录；不要覆盖厂商原始目录）。先设置 `PYTHONPATH=.`（或 `pip install -e .` 后直接 `python3 -m real_robot`）。

### 4.1 真机只读（不发送任何运动/模式/清错指令）

```bash
cd <repo_root>
export PYTHONPATH=.

# 1) 机械臂只读状态采样（6 次，间隔 0.1 s）；当前真实读数含 error_code=2
python3 -m real_robot robot-state --config configs/real_robot/jetcobot.yaml --samples 6 --interval 0.1

# 2) 单相机预览/截图（无 DISPLAY 时用无头采集 + snapshot）
python3 -m real_robot camera-preview --config configs/real_robot/jetcobot.yaml --seconds 4 --snapshot /tmp/nosd_preview.png

# 3) 单相机（当前硬件）/ 多相机并行采集
python3 -m real_robot camera-collect --config configs/real_robot/jetcobot.yaml --out /tmp/nosd_collect --seconds 5
python3 -m real_robot camera-collect --config configs/real_robot/jetcobot.yaml --out /tmp/nosd_collect --seconds 5 --camera cam0

# 4) 时间对齐诊断（只按时间戳最近邻，不按帧序号）
python3 -m real_robot camera-diagnose --path /tmp/nosd_collect --expected-fps 15 --report-json /tmp/nosd_diag.json

# 5) 手柄只读探测与映射查看（--print-events 打印原始 js 事件；按键/摇杆物理验证需现场人员操作）
python3 -m real_robot joystick-probe --config configs/real_robot/jetcobot.yaml --seconds 3 --print-events

# 6) dry-run 遥操作（仅预览/校验，不写硬件；录像需在交互终端按 r 开始/结束，s 标记成功，f 标记失败，a 中止/安全停止，q 退出）
python3 -m real_robot teleop --config configs/real_robot/jetcobot.yaml \
  --episodes-dir data/real_robot/episodes --task-id pick_block --instruction "pick up the red block"

# 7) 本地只读监控 UI（默认 127.0.0.1:8765；SSH 端口转发到本地浏览器查看）
python3 -m real_robot ui --config configs/real_robot/jetcobot.yaml --host 127.0.0.1 --port 8765
# 在你自己的电脑上： ssh -L 8765:127.0.0.1:8765 jetson@192.168.124.36
# 然后浏览器打开 http://127.0.0.1:8765/   （/state JSON、/stream?camera=cam0 MJPEG、/healthz）
# 也可用 --duration 10 做定时自检后自动退出
```

说明：真机配置当前 `safety.verified: false`，`teleop`/`ui` 中收到的候选动作都会被安全层以 `safety_profile_unverified`（以及真机 `robot_error_code_nonzero:2`）拒绝并记录，不会下发；把真机 episode 保存下来只用于验证录制/校验链路（`valid_demonstration` 为 false，`dry_run=true`）。

### 4.2 mock / 合成数据（离线开发与验收）

```bash
cd <repo_root>
export PYTHONPATH=.

python3 -m real_robot robot-state --mock --samples 2 --interval 0.05
python3 -m real_robot camera-preview --mock --max-frames 3 --snapshot /tmp/mock_preview.png
python3 -m real_robot camera-collect --mock 2 --out /tmp/mock_collect --seconds 0.7   # 2 路合成相机
python3 -m real_robot camera-diagnose --path /tmp/mock_collect --expected-fps 10 --report-json /tmp/mock_diag.json
python3 -m real_robot joystick-probe --mock --seconds 0
python3 -m real_robot teleop --mock --duration 1.2 --status-every-s 0.4
python3 -m real_robot validate --episodes /tmp/mock_episodes --report-json /tmp/report.json --report-md /tmp/report.md
python3 -m real_robot ui --mock --host 127.0.0.1 --port 8765
```

注意：`teleop --mock` 与 `ui --mock` 仍然只以 dry-run 运行（`writes disabled`）。只有在单元测试或离线脚本中显式使用 `mock_config(verified_safety=True)` + `DryRunRuntime(cfg, mock_allow_write=True)` 才会模拟“已下发”的 mock 写入，用于演练录制/校验全链路（绝不可用于真机）。

## 5. 录制与校验流程

UI 本身只读，不提供录制按钮（满足“UI 不允许远程使能机械臂运动”的边界）；录制通过以下两种方式启动：

1. **交互式 teleop**：运行 `teleop`（真机只读或 `--mock`），在终端按 `r` 开始/结束录制，`s`/`f` 标记人工成功/失败，`a` 中止当前录制（或未录制时请求安全停止锁存），`q` 退出；退出时默认自动结束仍在进行的录制（`--stop-recording-on-exit`）。
2. **Python API（离线/测试）**：
   ```python
   from real_robot.config import mock_config
   from real_robot.runtime import DryRunRuntime
   cfg = mock_config(verified_safety=True, num_cameras=1, frame_size=(320, 240))
   rt = DryRunRuntime(cfg, mock_allow_write=True)  # 仅 mock 测试
   rt.start()
   rt.start_recording("pick_block", "pick up the red block", operator="operator")
   ...
   rt.mark_success(True, note="demonstration looks correct")   # 人工成功标记
   meta = rt.stop_recording(aborted=False, reason="operator_stop")
   rt.stop()
   ```
   真机只读场景应使用 `DryRunRuntime(load_config("configs/real_robot/jetcobot.yaml"))`（或默认 `mock_allow_write=False`），所有动作都会被安全层拒绝但完整记录，便于检查数据链路与 UI。

中止与异常退出：

- `stop_recording(aborted=True, reason=...)` / `EpisodeWriter.abort()` → `status="aborted"`、`manual_abort=true`、`success=null`，写 `COMPLETE` 但校验器判 `valid_demonstration=false`。
- 进程崩溃/被 kill/断电 → 无 `COMPLETE`，`meta.json` 保持 `status="recording"`，校验器报 `incomplete_episode` / `episode_still_recording`。
- 正常停止（`status="completed"`）但未调用 `mark_success(True)` → `success=null`，`valid_demonstration=false`（`success_not_true`）。

校验：

```bash
python3 -m real_robot validate --episodes data/real_robot/episodes \
  --report-json reports/validation.json --report-md reports/validation.md
```

退出码 0 表示无 error（仍可能包含 warning 或非成功轨迹，需要查看每个 episode 的 `valid_demonstration`）；退出码 2 表示存在 error。字段与判定规则详见 [`data_format.md`](data_format.md)。

## 6. 测试

```bash
cd <repo_root>
# 沙箱/本机（若 pytest 不在系统环境，可安装到临时目录，例如 pip install --target /tmp/pydeps pytest）
PYTHONPATH=.:/tmp/pydeps python3 -m pytest real_robot/tests -v
```

当前 5 个测试文件、共 **36 个测试**（2026-12-16 沙箱实测全部通过且连续 3 次稳定通过，日志见 [`docs/real_robot/test_logs/pytest_sandbox.log`](test_logs/pytest_sandbox.log)）：

| 测试文件 | 覆盖内容 |
|---|---|
| `tests/test_robot.py` | Action/RobotState 有限性、未验证安全配置拒绝、关节/夹爪/工作空间/错误码/过期状态/NaN/暂停/速率等安全拒绝、dry-run 不下发、mock 写入与失败/断连注入、只读后端写拒绝、单实例串口锁、配置加载安全守卫（含 `allow_hardware_writes=true` 拒绝） |
| `tests/test_cameras_alignment.py` | 合成相机帧/时间戳/统计、掉帧与无效帧形状检测、设备不可用报错、CameraStream 最新帧、多相机并行采集写盘与 manifest、时间戳最近邻对齐（含乱序记录不按索引配对）、写队列满丢帧统计 |
| `tests/test_teleop.py` | Linux js_event 解析、手柄映射/死区/主轴抑制/按钮/夹爪/步长/重置、TeleopController dry-run 无写入、步长边沿、SELECT 重置候选、未验证 profile 仅预览拒绝、锁存停止后拒绝 |
| `tests/test_recorder_validator.py` | 单/双相机 mock episode 端到端与元数据、动作-状态与多相机偏差指标、中止轨迹强制非成功、缺 `COMPLETE`/伪造 success 不完整检测、损坏图像/NaN 状态/越界动作/时间戳非单调、多相机偏差超限、严格阈值下掉帧检测、未验证 dry-run 拒绝动作但记录、混合数据集报告与 Markdown |
| `tests/test_ui_cli.py` | UI `/`、`/healthz`、`/state`、MJPEG `/stream`、所有 POST 405 只读、无写调用；CLI 全部 mock 子命令、validate 对有效/损坏目录退出码 0/2、UI CLI 启停 |

实际测试记录（mock/合成数据 + Jetson 真机只读采集）见 [`test_report.md`](test_report.md) 与 [`test_logs/`](test_logs/)。再次强调：mock 测试仅验证逻辑链路，不等于真机安全验证。

## 7. 当前实测结论与已知限制

- Jetson 真机只读状态：`joints_deg [0.96, 12.21, -104.5, -13.88, 18.1, 40.86]`、`gripper 98.0`、`eef [130.7, -47.3, 170.5, 156.02, 2.49, -133.02]`、`fresh_mode=1`、`power_on=1`、`controller_connected=1`、`is_moving=false`、`is_paused=false`、`error_code=2`；单次只读状态组合查询约 104 ms（首次含状态刷新约 257 ms），10 Hz 轮询接近上限（实测约 9.6 Hz）。**错误码 2 未做任何处理，严禁自行清除，需现场向厂商/负责人确认含义与处理方式。**
- 真机 UVC 相机：按 by-path 解析到 `/dev/video0`，640×480 YUYV，OpenCV 请求 10 fps 时驱动回报 10 fps 但实测仍约 15.0 fps（中位间隔 67.9 ms，p95 68.3 ms，5 s 76 帧无丢帧/无效帧）；配置已按实测把 `cameras[0].fps` 改为 15.0，再次 2 s 预览确认约 15.0 fps。相机无序列号，多相机接入需用 by-path 并现场核对位置标签。图像为原始 BGR 无旋转，640×480 PNG 约 0.43 MB/帧（15 fps 约 6.5 MB/s）。
- 手柄：只读探测确认 `/dev/input/js0` 可打开、设备名 `Controller`、收到 23 个初始状态事件、静止时 axes 0/1/2/3/6/7=0、axes 4/5=-32767、buttons 0..14=0；**尚未做物理按键/摇杆逐项确认**，配置中的轴/按键映射与符号来自厂商手册/历史设备记录，必须由现场人员按 `joystick-probe --print-events` 实测确认后才可用于任何安全决策。
- 当前未实现（留待真机写路径获批后）：真实 `apply_action`/夹爪写入、真实急停/看门狗/通信超时断开硬件链路、DatasetConverter、PolicyClient、Evaluator；串口锁只在单机文件系统内生效。
- `get_coords()` 的 Euler 角约定与基坐标系尚待现场确认；Pymycobot 状态查询（`is_moving` 等）带 1 s TTL 缓存，不用于高频闭环判断。
- 训练服务器地址/数据回传方式在第一阶段未找到，仍需确认。

## 8. 文档索引

- 数据格式：[`data_format.md`](data_format.md)
- 现场人员最小操作清单与授权门槛：[`onsite_checklist.md`](onsite_checklist.md)
- 本阶段（第二阶段）测试报告（含日志文件清单）：[`test_report.md`](test_report.md)
- 第一阶段硬件调查：交付物 `hardware_inventory.md`
- **第三阶段（三相机分布式采集/TimeSync/转换器）**：
  - 架构、协议与启动/部署命令：[`distributed_architecture.md`](distributed_architecture.md)
  - 第三阶段测试报告（相机质量、TimeSync、真实 Jetson service 集成、转换器 smoke、限制）：[`phase3_test_report.md`](phase3_test_report.md)
  - 错误码 2 只读诊断与厂商问题清单：[`error_code2_diagnostic_report.md`](error_code2_diagnostic_report.md)
  - 真实控制后端设计评审（离线实现）：[`control_backend_design_review.md`](control_backend_design_review.md)
  - 三相机原始 → 双槽配对观测 I/O 契约与 OpenPI 32-D 适配：[`io_contract.md`](io_contract.md)
  - `pick_place_red_block` 5 条真实专家示教试点手册：[`pilot_pick_place_manual.md`](pilot_pick_place_manual.md)
  - 下一阶段现场最小操作清单：[`phase3_onsite_checklist.md`](phase3_onsite_checklist.md)
  - **第四阶段（本地部署与现场验收）**测试报告：[`phase4_test_report.md`](phase4_test_report.md)
  - 第四阶段现场最小剩余操作清单：[`phase4_onsite_checklist.md`](phase4_onsite_checklist.md)

## 9. 第三阶段增量摘要（2026-12-16）

- **代码已增量实现**（不修改仿真主线 `aefd`）：`windows_camera.py`、`windows_app.py`（三路预览统一本地 UI，无运动端点）、`netlink.py`、`timesync.py`、`distributed.py`（Jetson service/客户端/分布式 Recorder/自动拉取校验合并）、`control_backend.py`（计划写后端仅离线测试，真实写入继续禁用）、`openpi_adapter.py`、`converter.py`（三路原始→双槽视图、formal/test_only 隔离、train-only norm）。

- **配置/脚本**：`configs/real_robot/{jetson_wrist.yaml,windows_host.example.yaml,converter_pick_place.yaml}`；`scripts/real_robot/{jetson_start.sh,windows_start.bat}`。本地机器特定相机分配写入 `runs/.../camera_assignments.local.json`（被 `.gitignore` 忽略），不得提交。

- **测试**：全量 `real_robot/tests` 共 76 个测试通过（含新增 windows_camera/control_backend/timesync/distributed/windows_ui/converter 40 个）；Jetson 远程 Python 兼容子集 25 passed；真实 Jetson wrist 10 min（9000 帧、0 丢帧、15 fps、约 6.45 MB/s）与 20 s 新时间戳字段采集、真实 TimeSync 日志、真实 Jetson service + 合成 external 的分布式集成、CLI converter formal 拒绝/test_only 隔离均已实测。详见 [`phase3_test_report.md`](phase3_test_report.md)。

- **约束仍生效**：真实机械臂写入禁用、`safety.verified=false`；`error_code=2` 未解决；未进行真实 Windows 物理相机探测/双相机 10 min/真实三相机光学同步测试，也不将合成 external 数据称为真实配对数据。真实运动仍须按现场清单取得厂商/负责人确认与授权。


## 10. 第四阶段增量摘要（本地部署与现场验收，2026-12-16）

- **已实测**：从离线 bundle 干净导入并核对 tree/commit；Jetson 部署 `/home/jetson/RIDE-VLA` 并验证启动；真实腕部 UVC 640×480 YUYV 连续采集 601.94 s（9,000 帧、15.0 fps、0 队列丢帧、1 次捕获丢帧、3.90 GB PNG、CPU 区间 p50 66.47%/p95 70.83%、磁盘吞吐 p50 6.50 MB/s）；PNG 多压缩级别 vs JPEG 微基准及 32 s 真实 JPEG q95 采集（451 帧、0 丢帧、34.36 MB），建议用现有 `save_format: jpg`/`jpeg_quality: 95` 配置项降低存储/编码开销；跨主机 TimeSync 390.5 s 长测（784 次 exchange、781 成功、3 超时、10 异常、RTT median 67.35 ms/p95 369.30 ms，逐轮半 RTT 中位 11.07 ms 且 51/98 轮超 10 ms，聚合拟合 +151.02 ppm 但受网络非对称混杂，不可直接当硬件漂移）；真实 Jetson service + 真实腕部 + 真实只读机械臂的非运动分布式 episode（外部相机在沙箱集成为 64×48 合成源，仅协议演练）完成握手/60 文件 SHA-256 拉取/合并/validator，`valid_demonstration=false`（error_code=2、dry_run、外部合成掉帧），`actions_dispatched=0`、`actions_rejected=36`；6 项负例（断连/不完整/缺帧文件/缺相机流/缺校准/时钟质量异常）均不会被标为 formal 有效，并修复了缺校准合并崩溃缺陷；`real_robot/training_smoke.py` 在明确 `test_only` 数据上通过 π0.5 ECSD FM/NOSD/Same-view 接口 CPU smoke（真实 `ecsd` objective/EMA/checkpoint 源码 + 极小替身网络，声明 stub runtime、无正式训练结果），并记录共享腕部在线增强、LIBERO 专用 DatasetSpace、action_valid_mask 未进 loss 等接口注意点；全套 `real_robot/tests` 79 passed。
- **沙箱无法执行/仍待现场**：Windows 本机真实双外置 USB 相机枚举、身份绑定、方向检查、双外置 ≥10 min 连续采集与真实三相机统一界面浏览器截图（工具环境无 Windows shell/USB 相机）；三路共同视觉变化标记的光学同步验证（需现场）；GitHub 远端推送（沙箱无可用凭据，需在有凭据环境推送 `real-robot/jetcobot-nosd`）；真实机械臂错误码 2 未解决，真实写入继续禁用，不发送运动、不全量清除错误。详见 [`phase4_test_report.md`](phase4_test_report.md) 与 [`phase4_onsite_checklist.md`](phase4_onsite_checklist.md)。

## 11. 真机 AEFD 训练适配与一键启动（独立分支增量）

- 已将远端最新仿真 `aefd` 分支（`79c3b8d`，原 `ecsd/` 已重命名为 `aefd/`）合并进 `real-robot/jetcobot-nosd`，保留 AEFD/AugFM/Same-view 三臂、FP32 EMA 与流匹配核心；真机新增 `aefd/real_robot_contract.py`、`aefd/real_robot_inputs.py`，不使用 LIBERO `DatasetSpace`、8-D state、OSC 动作或 180° 图像旋转。
- 真机契约：7-D state（6 关节角 + 夹爪反馈）与 7-D action（6 关节目标 + 夹爪目标），按 converter `norm_stats.json` 的 OpenPI quantile 公式归一化后零填充到 32；FM 保留 32 维，SD 保留真实 7 维；共享腕部槽不参与在线增强（`REAL_ROBOT_AUGMENT_SLOTS=(True, False)`），Student/AugFM=`external_b+wrist`，NOSD/AEFD Teacher=`external_a+同一 wrist`，Same-view 复用 Student 观测对象，三条臂共享同一语言条件/动作标签/流坐标；正式训练默认拒绝 `test_only`、`TEST_ONLY_DO_NOT_TRAIN`、mock/dry-run 或不合格 episode。图像由 `preprocess_real_frame` 解码 RGB 后等比缩放 pad 到 224，**不旋转**。
- 真机训练入口：`python -m aefd.train --dataset-kind real_robot --arm {aefd,augfm,same_view} --init <pi05_base_jax2pt> --data <formal converter 输出目录> --out <新输出目录> [--action-horizon 10]`；`--norm-stats` 自动使用 `<data>/norm_stats.json`，不使用 `--paraphrase-file`。
- 真实 π0.5 GPU 接口验证入口：`python -m aefd.real_robot_verify --init <pi05_base_jax2pt> --dataset <显式隔离的 test_only converter 输出> --out <新目录>`。该脚本**无 CPU/替身网络回退**，要求真实 CUDA GPU 与 π0.5 Base 权重，对 `augfm`/`aefd`/`same_view` 分别执行真实前向、反向、有限梯度、EMA 更新、学生/EMA checkpoint 保存与重载及 7 维动作推理，输出目录带 `TEST_ONLY_DO_NOT_TRAIN` 标记、不得用于正式实验。原 Phase 4 的 `real_robot/training_smoke.py` 替身网络脚本已移除，不作为真机模型验证。
- 采集默认改为 JPEG quality 95（`save_format: jpg`、`jpeg_quality: 95`、`default_save_format: jpg`），保留 `save_format: png` 无损选项；Windows 一键启动/关闭用 `scripts\real_robot\start_all.bat` / `stop_all.bat` / `status_all.bat`（`system_ctl.py` 经本机授权 SSH 控制 Jetson，并后台启动本地 `windows-app` 打开浏览器），Jetson 配套 `jetson_stop.sh` 优雅停止服务。
- 当前执行环境仍无 Windows 物理相机/USB/桌面访问、无真实 GPU 与 π0.5 Base 权重/训练 OpenPI 环境；因此真实 Windows 三相机界面验收、真实局域网 TimeSync/光学同步与真实 π0.5 GPU 测试需在具备条件的环境执行，不能由合成相机或替身网络结果替代。

## 12. Phase 6 增量摘要（真实控制后端、遥操作与现场验收准备，2026-12-17）

- **已完成代码/离线验收**：真实 `PymycobotTransport`（单实例 flock 锁先于串口打开；仅 getter、绝对 `send_angles`、整数 `set_gripper_value`、官方 `MyCobot.stop()`；不包含任何厂商初始化/自动运动/清错/模式/限位/标定调用；无 FakeSystem 依赖）与 `PymycobotControlBackend`（真实状态回读、错误码/状态检测、固件只读限位校验、动作校验、完整 dispatch/stop trace，夹爪整数分辨率归一化）；默认 `jetcobot.yaml` 仍 dry-run/只读，完整审计 verified profile + `allow_hardware_writes: true` 本地配置才启用写入。手柄遥操作增加 L2 持续按压使能、L1/左摇杆按下步长、夹爪与录制控制、无空闲下发、无自动归位/无末端 IK、手柄拔插/读取异常检测、运行期故障锁存停止并自动中止录制且不自动恢复；`JetsonService` 托管分布式会话时禁用手柄录制/标记键防止会话脱同步；新增只读时序汇总脚本 `scripts/real_robot/summarize_control_timing.py`。
- **文档/交付**：操作说明 [`teleop_guide.md`](teleop_guide.md)；现场安全与真实控制验收简洁清单 [`phase6_onsite_control_checklist.md`](phase6_onsite_control_checklist.md)；实现、代码审查、离线测试与阻塞项报告 [`phase6_control_report.md`](phase6_control_report.md)。具体测试数字与现场阻塞项见报告。
- **尚未执行（明确阻塞）**：真实机械臂运动/夹爪动作（尚无单独现场运动授权，只有此前清错授权）；现场安全验收记录（待现场人员按清单执行签署）；Windows 物理环境真实三相机部署/预览/TimeSync/连续采集/光学同步（当前环境无 Windows 物理相机访问权限，不能用合成测试替代）；`pick_place_red_block` 5 条真实专家示范采集及质量报告（需前置验收与授权，尚未采集）。默认配置继续关闭真实写入，不自动清错、不自动恢复运动。
