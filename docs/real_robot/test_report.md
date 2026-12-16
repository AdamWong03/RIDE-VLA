# 第二阶段非运动测试报告（2026-12-16）

本阶段只进行了：独立工程开发、离线单元/集成测试（mock 硬件 + 合成相机）、只读机械臂查询、真实相机只读采集、只读手柄探测、只读 UI 的本地 HTTP 自检。**未发送任何真实机械臂运动/夹爪/清错/模式/初始化命令；未做真机写入；mock 测试不是真机安全验证。**

## 1. 测试环境

| 环境 | 配置 |
|---|---|
| 离线测试沙箱 | Linux x86_64，Python 3.10.12，`numpy 2.2.6`，`opencv 5.1.0`，`pyyaml 6.0.4`，`pytest 9.2.0`（临时目录 `/tmp/pydeps`） |
| 真机 Jetson | `jetson@192.168.124.36`，Jetson Orin NX 16GB，L4T R36.4.7 / Ubuntu 22.04.5，Python 3.10.12、`pymycobot 3.4.6`、`opencv 4.10.0`、`numpy 1.23.5` |
| 部署位置 | 仅上传到 Jetson `/tmp/nosd_real_robot_test`（未改动厂商代码目录、未改动仓库主线） |

## 2. 单元/集成测试（mock + 合成数据）

执行命令：

```bash
cd RIDE-VLA
PYTHONPATH=/tmp/pydeps:. python3 -m pytest real_robot/tests -v
```

结果：**36 passed in 23.41s**（连续 3 次完整运行均全部通过；完整逐项日志：[`test_logs/pytest_sandbox.log`](test_logs/pytest_sandbox.log)）。

| 测试文件 | 通过数 | 验证点 |
|---|---:|---|
| `real_robot/tests/test_robot.py` | 12 | 状态/动作有限性检查；未验证 profile 拒绝所有动作；关节限位/关节步长/夹爪限位/夹爪步长/工作空间/错误码非零/过期状态/NaN/暂停/速率限制拒绝；验证 profile 缺限位也拒绝；dry-run 通过校验但不下发、mock 无写调用；mock 下发记录 requested/dispatched/feedback；mock 写失败与断连注入；无效后端状态拒绝；safe_stop 锁存与 reset；只读后端写操作抛 `HardwareWriteDisabled`；单实例串口锁互斥；`load_config` 拒绝真机后端 `verified=true` 或 `allow_hardware_writes=true` |
| `real_robot/tests/test_cameras_alignment.py` | 7 | 合成相机帧/时间戳/统计；掉帧与无效帧（错误形状）检测；缺失设备报错与 fallback；CameraStream 最新帧；双相机并行采集写盘、manifest 与图像解码；纯时间戳最近邻对齐（乱序记录不按索引配对）；写队列满丢帧统计 |
| `real_robot/tests/test_teleop.py` | 5 | Linux js_event 8 字节解析（init/axis/button）；手柄映射、死区、主轴抑制、按钮抵消、夹爪/步长/SELECT；遥操作 dry-run 不写后端、步长边沿只变一次、SELECT 重置；未验证 profile 预览被拒；锁存停止后动作被拒 |
| `real_robot/tests/test_recorder_validator.py` | 9 | 单相机 mock episode 端到端（meta/COMPLETE/state/actions/camera/PNG 可解码/计数）；双相机 episode 与相机偏差指标；人工中止即使先标记成功也强制 `status=aborted, success=null, valid_demonstration=false`；缺 COMPLETE 且 status=recording（并伪造 success=true）仍判不完整/无效；损坏状态 NaN、状态时间戳非单调、越界动作、缺图像文件均报错；多相机时间偏差超阈值（+500 ms）报 `camera_skew_exceeds`；严格阈值（`max_dropped_frames_per_camera=0`）下 `dropped_since_prev` 超限报 `dropped_frames_detected`；未验证安全配置 dry-run 录制动作全部被拒并写 `action_rejected` 事件；混合有效/无效数据集报告与 Markdown |
| `real_robot/tests/test_ui_cli.py` | 3 | UI `/`、`/healthz`、`/state`、MJPEG `/stream` 返回真实 JPEG；所有 POST（`/move`,`/api/action`,`/recording/start`,`/state`）均 405 `read_only_ui`；UI 运行后后端写调用为空；CLI 全部 mock 子命令；`validate` 对有效 episode 退出码 0、缺 COMPLETE 副本退出码 2；`ui --mock` 子进程启停 |

额外沙箱集成演练（双相机 mock episode + 校验器 + CLI 冒烟）：

- 脚本通过 `DryRunRuntime(mock_allow_write=True)`（**仅 mock 测试配置**）录制 2 相机 episode `ep_mock_2cam_demo`：14 条状态、14 次动作请求全部下发（mock）、两路相机各 14 帧，0 丢帧、0 队列丢帧；`DatasetValidator` 汇总 `valid_demonstrations=1, errors_total=0, warnings_total=0`。报告：[`test_logs/mock_episode_2cam_validation_report.md`](test_logs/mock_episode_2cam_validation_report.md) / `.json`；样本数据目录在交付物 `test_logs/mock_episode_2cam/`。
- 全部 CLI 子命令（`robot-state --mock`, `camera-preview --mock`, `camera-collect --mock 2`, `camera-diagnose`, `joystick-probe --mock`, `teleop --mock`, `validate`）退出码均为 0，日志：[`test_logs/mock_cli_smoke.log`](test_logs/mock_cli_smoke.log)。

## 3. Jetson 真机只读测试

全部通过已授权的本地 SSH 运行；代码目录 `/tmp/nosd_real_robot_test`；只使用真机配置 `configs/real_robot/jetcobot.yaml`（`allow_hardware_writes: false`、`safety.verified: false`、限位 `null`）。

### 3.1 机械臂只读状态查询
命令：`python3 -m real_robot robot-state --config configs/real_robot/jetcobot.yaml --samples 6 --interval 0.1`  
日志：[`test_logs/jetson_robot_state_readonly.log`](test_logs/jetson_robot_state_readonly.log)

实测（6 次采样一致，机械臂未动）：

- `joints_deg = [0.96, 12.21, -104.5, -13.88, 18.1, 40.86]`
- `gripper_value = 98.0`
- `eef_pose_mm_deg = [130.7, -47.3, 170.5, 156.02, 2.49, -133.02]`
- `error_code = 2`（保持原样，未清除/未处理）、`is_moving=false`、`is_paused=false`、`fresh_mode=1`、`power_on=1`、`controller_connected=1`
- `read_latency_ms`：稳态约 103.8–105.2 ms；首次/末尾含状态缓存刷新约 257–262 ms → 约 9.6 Hz 状态轮询，10 Hz 候选频率接近实测上限。
- 退出码 0。

### 3.2 真实 UVC 相机单相机预览与快照
命令：`python3 -m real_robot camera-preview --config configs/real_robot/jetcobot.yaml --seconds 4 --snapshot /tmp/nosd_real_robot_test/real_preview.png`  
日志：[`test_logs/jetson_camera_preview_readonly.log`](test_logs/jetson_camera_preview_readonly.log)

实测：

- by-path 解析成功：`/dev/v4l/by-path/platform-3610000.usb-usb-0:2.2:1.0-video-index0` → `/dev/video0`（`path_source=by_path`）；640×480、YUYV、BGR；请求 fps=10.0 时 `actual_fps_reported=10.0`，但实际 4.0 s 收到 61 帧（`actual_fps≈15.0`，`frames_invalid=0`、`dropped_frames=0`、`read_failures=0`）。
- 快照保存为 640×480 PNG，无旋转/无缩放；已取回交付物 `test_logs/jetson_real_preview.png`（画面为真实相机视野，左下可见线缆）。
- 根据实测把配置 `cameras[0].fps` 改为 15.0 后再次预览 2 s：31 帧、`actual_fps≈15.0`、0 无效帧、0 丢帧（日志：[`test_logs/jetson_camera_preview_15fps.log`](test_logs/jetson_camera_preview_15fps.log)）。

### 3.3 真实相机异步写盘采集 + 时间对齐诊断（单相机）
命令：
```bash
python3 -m real_robot camera-collect --config configs/real_robot/jetcobot.yaml --out /tmp/nosd_real_robot_test/real_collect --seconds 5
python3 -m real_robot camera-diagnose --path /tmp/nosd_real_robot_test/real_collect --expected-fps 10 --report-json /tmp/nosd_real_robot_test/real_collect_diagnose.json
```
日志：[`test_logs/jetson_camera_collect_diagnose.log`](test_logs/jetson_camera_collect_diagnose.log)  
诊断 JSON：[`test_logs/jetson_real_collect_diagnose.json`](test_logs/jetson_real_collect_diagnose.json)  
清单：[`test_logs/jetson_real_collect_manifest.json`](test_logs/jetson_real_collect_manifest.json)

实测：

- 5 s 采集窗口内写入 76 帧（76 帧有效时间戳跨度 4.998 s，fps=15.005），`frames_written=76`、`frames_queue_dropped=0`、`capture_dropped_sum=0`、`write_errors=[]`、总字节 32,938,770（约 0.43 MB/帧 PNG）。
- 时间戳统计：中位间隔 67.90 ms、p95 68.28 ms、最大间隔 68.63 ms（阈值 200 ms 下 gaps=0）、非单调计数 0。
- 该次采集为单相机，`pairs={}`、`within_threshold=null`；多相机对齐逻辑由单元/集成测试验证（含 `cam0__cam1` 偏差指标与 +500 ms 偏差检测）。
- 已取回首帧 `test_logs/jetson_real_collect_first_frame.png`（640×480×3，CV 读取正常）。

### 3.4 手柄只读探测
命令：`python3 -m real_robot joystick-probe --config configs/real_robot/jetcobot.yaml --seconds 3 --print-events`  
日志：[`test_logs/jetson_joystick_probe_readonly.log`](test_logs/jetson_joystick_probe_readonly.log)

实测：`/dev/input/js0` 打开成功、`connected=true`、`device_name="Controller"`、收到 23 个初始状态事件（`events_received=23`）、`error=null`；静止快照 axes `{0:0,1:0,2:0,3:0,4:-32767,5:-32767,6:0,7:0}`、buttons `{0..14: 0}`；当前意图全零（`active=false`）；输出包含完整 `mapping`（轴绑定/按键绑定/夹爪/步长/重置/扳机配置）可检查。**未进行物理摇杆/按键操作验证，配置映射与符号需现场确认（见 onsite_checklist A3）。**

### 3.5 真机只读本地 UI 自检
在 Jetson 上以 `ui --config configs/real_robot/jetcobot.yaml --host 127.0.0.1 --port 18765 --duration 10` 启动，再用 `curl` 本地查询。  
日志：[`test_logs/jetson_ui_readonly.log`](test_logs/jetson_ui_readonly.log)；`/state` 快照：[`test_logs/jetson_ui_state.json`](test_logs/jetson_ui_state.json)

实测：

- `GET /healthz` → `{"ok": true, "read_only": true}`
- `GET /state` → `dry_run=true`、`write_enabled=false`、`robot_backend="pymycobot-readonly"`、`safety_profile_id="unverified-jetcobot-on-site"`、`safety_verified=false`；机器人状态实时显示（`error_code=2`、`fresh_mode=1`、`power_on=1` 等）；相机 `cam0` 实时统计 `frames_valid=25`、`actual_fps≈15.0`、0 丢帧/无效帧；`joystick.snapshot.connected=true`；`teleop.accepted=false`、`teleop.violations=["safety_profile_unverified:unverified-jetcobot-on-site", "robot_error_code_nonzero:2"]`（证明候选动作被安全层拒绝、未下发）；`recording.active=false`。
- `POST /move` → HTTP 405，`{"error": "read_only_ui"}`。
- `GET /stream?camera=cam0&max_frames=1` → HTTP 200，`Content-Type: multipart/x-mixed-replace; boundary=frame`，返回 27,065 字节，以 `--frame\r\n` 开头、包含完整 JPEG（SOI `ff d8 ff` 与 EOI `ff d9`）。
- `GET /` 返回 12,352 字节 HTML；`ui` 进程正常退出（exit 0），stdout：`Read-only UI on http://127.0.0.1:18765/ (dry_run=True)`。
- 未向 0.0.0.0 暴露（仅 127.0.0.1）；网页远程通过 SSH 端口转发访问。

## 4. 验收项对照

| # | 验收要求 | 结果与证据 |
|---|---|---|
| 1 | 相机连续采集并显示图像 | 沙箱合成相机测试 + UI MJPEG 测试；Jetson 真实相机 4 s/5 s 连续采集（15 fps、0 丢帧）与 `/stream` 真实 JPEG 返回 |
| 2 | 手柄被识别、按键映射可检查 | 单元测试解析 js_event/LinuxJoystick；Jetson `joystick-probe` 识别 `/dev/input/js0`、输出完整 mapping 与初始事件；物理按键逐项验证待现场（A3） |
| 3 | 机械臂只读状态显示 | Jetson 6 次只读状态采样 + UI `/state` 实时显示关节/位姿/夹爪/错误码 2/模式 |
| 4 | mock episode 开始/停止/保存/校验 | `test_recorder_validator.py` 单/双相机端到端 + 沙箱双相机 sample + CLI `validate` 报告（1 条有效示教、0 error） |
| 5 | 异常动作、无效状态、失联场景在 mock 测试中被拒绝 | `test_robot.py` 安全拒绝矩阵、mock 写失败/断连注入、后端无效状态拒绝；`test_teleop.py` 未验证/锁存停止拒绝；真机只读 UI 中错误码 2 + 未验证安全配置导致 `accepted=false` |
| 6 | 不完整轨迹不被当作有效成功示教 | 中止 episode 强制 `success=null`、缺 COMPLETE/伪造 success 检测、干跑与非成功轨迹 `valid_demonstration=false` 测试通过 |
| 7 | 多相机接口可扩展、单相机可用 | 双相机并行采集/录制/偏差检测测试通过；Jetson 单相机真实采集/诊断通过；相机按 USB by-path 稳定解析、配置列表可扩展 |
| 8 | 未启用真实硬件写入 | `PymycobotReadOnlyBackend` 仅 getter；真机配置写禁用/安全未验证、`load_config` 拒绝放开；Jetson 全程只读查询/采集，无运动命令、无清错/改模式；UI 全部 POST 405 |

## 5. 测试日志与交付物索引（`outputs/test_logs/`）

仓库内 `docs/real_robot/test_logs/` 保存了同一份顶层日志与图片（便于随分支审阅）；样本 episode（`mock_episode_2cam/`）、双相机合成采集（`mock_collection/`）保留在交付物 `outputs/test_logs/` 中。

| 文件 | 说明 |
|---|---|
| `pytest_sandbox.log` | 36 个 pytest 测试完整逐项输出 |
| `mock_cli_smoke.log` | mock CLI 全部子命令实际输出 |
| `mock_episode_2cam_validation_report.md/.json` | 双相机 mock episode 校验报告 |
| `mock_episode_2cam/`、`mock_collection/`、`mock_preview.png` | 沙箱生成的样本 episode、双相机采集与预览（仅合成数据） |
| `jetson_robot_state_readonly.log` | Jetson 机械臂只读状态 6 次采样 |
| `jetson_camera_preview_readonly.log` / `jetson_camera_preview_15fps.log` | 真实相机预览与实测 fps 配置复测 |
| `jetson_camera_collect_diagnose.log` / `jetson_real_collect_diagnose.json` / `jetson_real_collect_manifest.json` | 真实相机 5 s 异步写盘采集与诊断 |
| `jetson_joystick_probe_readonly.log` | 真实手柄只读探测与 mapping |
| `jetson_ui_readonly.log` / `jetson_ui_state.json` | 真机只读 UI HTTP/MJPEG 自检 |
| `jetson_real_preview.png` / `jetson_real_collect_first_frame.png` | 真实相机快照与采集首帧（640×480，原始无旋转） |

## 6. 未覆盖/待现场验证事项

- 真实机械臂运动、夹爪动作、真实遥操作下发、带真实写入的录制：本阶段禁止且代码未开放；错误码 2、急停、工作空间/速度限制、停止行为等需现场确认（见 [`onsite_checklist.md`](onsite_checklist.md)）。
- 手柄摇杆/按键物理方向与符号、十字键/扳机事件类型：当前仅验证设备打开与初始快照/映射输出，需现场逐项按键确认。
- 多相机同时采集的真实 USB 带宽/供电、额外相机 by-path 与位置标签、相机外参标定：无第二台真实相机，需现场扩展测试。
- `get_coords()` 的 Euler 角/基坐标系约定、`fresh_mode=1` 的运动语义、串口断开/超时在真实硬件上的行为：需厂商/现场确认与后续受控测试。
- 真实写入层、watchdog、硬件停止链路、DatasetConverter、PolicyClient、Evaluator：尚未实现，留待后续阶段与授权。
