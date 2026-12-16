# Windows + Jetson 三相机分布式采集架构与部署说明

分支：`real-robot/jetcobot-nosd`（基于第二阶段 `bea7087` 增量开发，不修改 `aefd` 仿真主线）

## 1. 角色划分

| 宿主 | 负责 | 不负责 |
|---|---|---|
| **Windows PC** | `external_a`（Nominal scene）、`external_b`（Perturbed scene）两路外部 USB 相机采集与原始落盘；统一本地 UI（三路预览、设备身份/方向、任务指令、录制、成功/失败、日志拉取/合并、状态显示）；TimeSync 客户端；`DistributedSessionRecorder`；自动合并与质量校验 | **不实例化 RobotInterface，不发送任何机械臂运动/夹爪/清错/模式指令**；不依赖 Windows 做实时安全停止 |
| **Jetson** | `wrist`（Shared wrist，已有 UVC）真实采集与落盘；机械臂只读状态/错误码；手柄读取与 dry-run 候选动作；本地安全层/录制；TimeSync 服务端；会话控制协议、文件清单/分块下载；服务关闭时中止活动录制 | 不采集 external_a/b；不等待 Windows 网络才能做本地安全停止；当前阶段真实写入保持禁用 |

所有安全保护、错误码白名单、限位/速度约束只在 Jetson 本地 `RobotInterface`/`SafetyValidator` 执行。Windows UI 没有运动端点：`POST /api/motion*`、`POST /api/robot*`、路径含 `move` 的 POST 返回 403 `motion_disabled_on_windows`；其它未知路径 404。**预览/录制/标记成功/切换相机不依赖机械臂运动使能**，可在真机只读或错误码 2 未解决时用于非运动测试/数据链路演练（但此类数据不满足正式训练门禁）。

## 2. 代码模块

| 文件/脚本 | 说明 |
|---|---|
| `real_robot/windows_camera.py` | Windows 设备枚举（PowerShell `Win32_PnPEntity` 的 Camera/Image 类 -> CIM）；DirectShow 名称（可选 pygrabber）；按索引打开并探测分辨率/fps/fourcc；`WindowsCameraSource` 优先使用 GUID（`CAP_PROP_GUID`）> DirectShow 预期名称 > 显式索引；支持 `rotate_deg`（90/180/270）与 `flip_h`/`flip_v`；`t_receive_mono_ns` 为 OpenCV read 返回后的用户态时间，`t_device_ns`/`t_driver_ns` 为 None，`timestamp_source="user_space_receive"` |
| `real_robot/windows_app.py` | `WindowsHostRuntime`（外部相机流、Jetson 状态/预览代理、TimeSync 周期校准、分布式录制器、本地设备分配 JSON）；`UnifiedUIServer` 单页 3 路 MJPEG + 操作端点；`make_unified_server` |
| `real_robot/netlink.py` | 持久 TCP 行 JSON 客户端/服务端（`TCP_NODELAY`、断线重连、最大行限制） |
| `real_robot/timesync.py` | 四时间戳交换公式、RTT 过滤/残差剔除、漂移估计（样本跨度不足 2 s 时 `drift_estimated=false`、`drift_ppm=0`，不伪造 ppm）、完整 JSONL 日志、偏移跳变/wall jump/失败/RTT spike 检测 |
| `real_robot/distributed.py` | `JetsonService`、`DistributedJetsonClient`、`DistributedSessionRecorder`、`merge_distributed_episode`、`pull_and_merge_cli_helper`、`load_calibration_from_jsonl` |
| `real_robot/windows_camera.py` 测试与主程序共用 `CameraInterface`/`CameraStream`/`CameraFrameWriter` 既有接口 |
| `real_robot/control_backend.py`、`openpi_adapter.py`、`converter.py` | 计划控制后端（离线）、OpenPI 32-D 适配器、真实数据转换器 |
| `configs/real_robot/jetson_wrist.yaml` | Jetson 服务配置（仅 `wrist` 相机，真实 config 禁止写入/未验证 safety） |
| `configs/real_robot/windows_host.example.yaml` | Windows 示例配置（相机身份字段为 null 占位；本地分配写入 `runs/.../camera_assignments.local.json`，gitignore 忽略 `*.local.json`） |
| `configs/real_robot/converter_pick_place.yaml` | `pick_place_red_block` 正式转换配置 |
| `scripts/real_robot/jetson_start.sh` / `jetson_stop.sh` | Jetson 一键前台启动（写 PID 文件）/ 优雅停止 `jetson-service`（仅 TERM，不 SIGKILL） |
| `scripts/real_robot/start_all.bat` / `stop_all.bat` / `status_all.bat` | Windows 一键启动/关闭/状态：自动经本机已授权 OpenSSH 启动或停止 Jetson 服务，并后台启动本地 `windows-app`、打开浏览器；不保存任何 SSH 密码 |
| `scripts/real_robot/system_ctl.py` | 上述一键脚本的控制逻辑（`start`/`stop`/`status`；可用环境变量覆盖 SSH 目标、Jetson 仓库路径、端口） |
| `scripts/real_robot/windows_start.bat` | Windows 前台直接启动 `windows-app`（默认 Jetson `192.168.124.36:8766`、本地 UI `127.0.0.1:8765`；可通过环境变量覆盖） |

## 3. 时间同步（应用层四时间戳）

- 每次交换：client `t1` 发送，server 收到 `t2`，server 发送 `t3`，client 收到 `t4`；`rtt=(t4-t1)-(t3-t2)`，`offset=((t2-t1)+(t3-t4))/2`，真值边界 `[t3-t4, t2-t1]`（对任意非负路径时延成立，不假设链路对称）；中点估计不确定度以 `rtt/2` 表示。
- 一轮多次采样，优先保留低 RTT 样本（阈值 `max(rtt_min*1.5, rtt_min+0.2ms)`），再按残差 MAD/阈值剔除离群点；保留全部原始 exchange/round/calibration/anomaly 记录到 `timesync.jsonl`，不只保存最终 offset。
- 偏移参数 `server_mono - client_mono`；映射 `server_to_client` 使用 `t_client = t_server - offset - drift*(...)`；跨主机合并时 Jetson 原始 monotonic 字段保存到 `*_host_mono_ns`，统一字段写入 Windows 参考时钟。
- 漂移（ppm）仅在保留下来的样本时间跨度 `>= 2s` 时估计；单轮短采样（几十~几百 ms）的拟合噪声可达上千 ppm，不足以分离亚毫秒偏移与真实漂移，因此显式 `drift_estimated=false`、`drift_ppm=0`（保留 `drift_span_ns`），避免虚假高精度。长时间周期校准日志可用于离线重新拟合。
- 异常检测：交换失败、首轮后 RTT 中位数尖峰、offset 跳变超过 100ms、client/server wall clock 相对 monotonic 偏移跳变超过 200ms，均写入日志并在 UI/合并元数据中可见。

## 4. 分布式 episode 录制生命周期

1. Windows UI/API 调用 `start_session`：若尚无校准先执行 round；生成 `session_id` 与 `episode_id`；调用 Jetson `record_prepare`；本地写 `session.json` 状态 `prepared`。
2. `record_start`：Jetson 在本地 `DryRunRuntime` 启动录制（写 `meta.json` 等，`distributed` 字段带 session/episode ID）；Windows 收到 ack 后启动 `external_a`/`external_b` 的 `CameraFrameWriter`，记录 `windows_started_mono_ns/wall_ns`、`jetson_start_ack` 与当前 calibration；随后 `record_confirm_start`（确认失败记录 error，但不丢弃已开始的原始采集）。
3. 录制中：Windows 帧按 `camera_name` 路由到各自 raw 目录（`camera_external_a`、`camera_external_b`）；Jetson 写 `camera_wrist`、`robot_state.jsonl`、`actions.jsonl`、`events.jsonl`。Windows 定期拉取 Jetson `status` 与 `preview("wrist")` 用于统一 UI 显示（预览不作为训练数据；训练用 Jetson 原始 wrist 文件）。
4. 成功/失败标记：`mark_success(value, note)` 透传 Jetson；失败（`value=false`）或未标记不视为有效 demo。
5. `stop`（正常停止或中止）：Windows 记录 `windows_stopped_mono_ns`；先调用 Jetson `record_stop(aborted, reason)`（服务端幂等；异常/中止也会 finalize；无 `COMPLETE` 或 error 标记为异常）；随后关闭并排空本地相机写入器；`confirm_stop` 回传 Windows 停止时间。Jetson 停止 ack 失败时保留 Windows 原始数据并标记 `abnormal`，**不自动合并**。
6. 自动拉取与合并：`episode_manifest` 列出 Jetson episode 文件（大小 + SHA-256）；按 512 KiB 分块 `read_file` 下载到 `windows/sessions/<sid>/<eid>/jetson_raw/`；逐文件校验 size 与 sha256，写 `pull_manifest.json`（含 remote session）；调用 `merge_distributed_episode` 输出到 `windows/episodes/<episode_id>/` 并运行 `DatasetValidator`。`retry_pull_and_merge` 支持失败重试（需要时先幂等 stop 标记中止再拉取）。
7. 原始数据保留：Windows raw（`sessions/<sid>/<eid>` 含 `session.json`、external 相机目录、`jetson_raw`）与 Jetson `root/sessions/<sid>/<eid>`（含 `service_session.json`、`meta.json`、`COMPLETE`、相机/状态/动作/事件）都不删除；合并输出是带 `merge_report.json` 的新目录。

**ID/完整性异常与训练排除**：ID 格式限制防路径穿越；session/episode ID 任意一侧不匹配、缺 `meta.json`/`COMPLETE`、Jetson 非 completed、Windows 未 stopped、任一侧 session error、重复相机名、必需相机缺失、缺时间同步校准、Windows/Jetson 中止不一致等写入 `abnormal_reasons`，合并状态 `error`（或真实中止时 `aborted`）、`success=null`、`valid_demonstration=false`；转换器 formal 模式同样拒绝。服务端 `record_*` 操作若 session ID 不匹配会把 session 标记 `session_id_mismatch_during_<op>` 并禁止继续。

标记合并产物状态：`completed`（双方完成且验证正常/成功标记按人工）、`aborted`（双方中止一致）、`error`（完整性/一致性/错误问题）。`manual_abort=true` 时 `success=null`。

## 5. Jetson 服务协议（行 JSON / TCP 8766 默认）

- `timesync`（四时间戳）、`ping`、`status`（slim runtime 状态：robot、joystick、teleop、cameras、recording、sync、events）、`preview`（返回 `wrist` 最新帧 JPEG base64 与元数据；不含写入功能）；
- `record_prepare`、`record_start`、`record_confirm_start`、`record_mark_success`、`record_stop`、`record_confirm_stop`；
- `episode_manifest`（同 session 正在录制时拒绝读取）、`read_file`（相对路径安全检查、offset/max_bytes 上限 2 MiB、返回 base64 chunk/eof/最终 sha256）、`list_sessions`。
- 所有请求写 `root/link_requests.jsonl` 审计日志；session 状态写 `root/sessions/<sid>/session.json`（开始后同步写 `episode/service_session.json`）。

## 6. 统一 Windows 本地 UI

- 绑定 `127.0.0.1`，页面 `GET /`、状态 `GET /state`、健康 `GET /healthz`、设备探测 `GET /api/devices?refresh=1`、MJPEG `GET /stream?camera=external_a|external_b|wrist`；
- 页面包含：三路相机实时预览；external_a/external_b 设备身份（OpenCV index/GUID/expected name）和方向（旋转 0/90/180/270、水平/垂直翻转）设置并即时持久化到本地 ignored JSON；Jetson 连接/错误状态；真实机械臂状态/错误码；手柄输入/候选动作；跨主机时钟同步质量；每相机 FPS/掉帧/统计；任务与语言指令输入（默认 `pick_place_red_block` / `Pick up the red block and place it in the tray.`）；录制开始/停止、成功/失败/中止标记；自动日志拉取、合并与校验状态；
- 录制时可切换相机被拒绝（409）；任务/指令为空返回 400；错误、缺帧、未完成等标记在 merge 状态中可见；
- 录制/预览/合并独立于运动使能；页面不包含运动按钮或隐藏运动请求。

## 7. 启动与部署（简洁命令）

### 7.1 一次性部署（示例路径按现场调整）

```bash
# 在本机克隆仓库并切到分支（已有本地分支则跳过）
git clone -b real-robot/jetcobot-nosd https://github.com/AdamWong03/RIDE-VLA.git
cd RIDE-VLA

# Jetson 端更新：在 Jetson 仓库目录切到 real-robot/jetcobot-nosd 后 git pull
# （若推送暂不可用，可拷贝本分支代码；不要把 SSH 凭据/机器配置/原始数据提交到 Git）
```

Jetson 依赖：Python 3.10、`pymycobot==3.4.6`、`opencv-python`、`numpy`、`pyyaml`（第二阶段已具备）；不需要完整 OpenPI/ROS。  
Windows 依赖：Python 3.10+、`opencv-python`、`numpy`、`pyyaml`（可选 `pygrabber` 改善 DirectShow 名称；不装也能用 CIM + OpenCV）。可在仓库根创建 `.venv`，`windows_start.bat` 会自动优先使用 `.venv\Scripts\python.exe`。

```powershell
# Windows 首次：项目根目录
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install opencv-python numpy pyyaml
# 可选：.venv\Scripts\python -m pip install pygrabber

# 1) 枚举实际连接的相机（只读诊断，不会开运动；把输出保存发给工程人员）
.venv\Scripts\python -m real_robot camera-probe > camera_probe.json
# 2) 一键启动 Jetson 服务（经本机已授权 SSH）+ 本地 Windows 统一程序并打开浏览器
scripts\real_robot\start_all.bat
# 一键关闭本地 Windows 程序并优雅停止 Jetson 服务
scripts\real_robot\stop_all.bat
# 查看本地 UI 健康与 Jetson 端口状态
scripts\real_robot\status_all.bat
# 也可前台直接启动本地程序：scripts\real_robot\windows_start.bat
```

说明：采集默认使用 **JPEG quality 95**（`save_format: jpg`, `jpeg_quality: 95`；`recorder.default_save_format: jpg`），配置中改回 `save_format: png` / `default_save_format: png` 即可使用无损 PNG 选项。`start_all.bat` 的 SSH 目标/仓库路径可用环境变量 `NOSD_JETSON_SSH`（默认 `jetson@192.168.124.36`）、`NOSD_JETSON_REPO`（默认 `/home/jetson/RIDE-VLA`）覆盖。

```bash
# Jetson 仓库根目录：
chmod +x scripts/real_robot/jetson_start.sh
scripts/real_robot/jetson_start.sh
# 等价手工命令：
python3 -m real_robot jetson-service \
  --config configs/real_robot/jetson_wrist.yaml \
  --host 0.0.0.0 --port 8766 \
  --root runs/real_robot/jetson --server-id jetson-jetcobot
```

```bash
# 可选：独立时间同步测量（Windows 或任意测试主机执行，日志完整保留）
python -m real_robot timesync --host 192.168.124.36 --port 8766 \
  --client-id windows --duration 30 --rounds 6 --interval 4 \
  --samples-per-round 8 --sample-interval 0.01 --log runs/real_robot/windows/timesync.jsonl

# 可选：手工拉取并合并已有原始 session（不依赖 UI）
python -m real_robot distributed-merge \
  --windows-raw runs/real_robot/windows/sessions/<sid>/<eid> \
  --jetson-raw <拉取或已有 jetson_raw 目录> \
  --merged runs/real_robot/windows/episodes/<eid> \
  --sync-log runs/real_robot/windows/timesync.jsonl
```

Windows 首次使用：打开 UI → 设备下拉刷新/选择每个 external 相机（优先 GUID）与方向 → 观察三路预览与 Jetson 连接/机器人状态 → 确认时间同步质量 → 校准后再开始录制。若 `camera-probe` 无法检测/选择设备，按输出中的 CIM/Camera 名称和 OpenCV index 现场核对；**本地机器特定相机分配只写入 `runs/real_robot/windows/camera_assignments.local.json`，不要提交到 Git**。

## 8. 当前实际测试范围与限制（如实说明）

- 本执行环境是 Linux 无 USB 相机/Windows 的沙箱：**无法访问 Windows 物理 USB 相机，因此未进行真实 Windows 双外部相机的设备探测、真实 GUI 截图或 Windows 双相机 ≥10 分钟实测**。相关代码/诊断入口已实现并通过合成/注入设备测试；真实探测必须在 Windows 运行 `camera-probe` 与 `windows-app` 完成。
- Jetson 真实 `wrist` 相机已完成：第二阶段 10 分钟采集（旧时间戳字段）与第三阶段 20 秒采集（新字段验证）；真实 TimeSync、真实 Jetson service + 沙箱代 Windows 主机（external_a/b 为合成相机）的分布式录制/拉取/合并已完成；具体数据见 `phase3_test_report.md` 与 `test_logs/phase3_*`。
- 真实 Windows ↔ Jetson 物理网络下的三相机同步误差、静态共视闪光/运动标记延迟标定、真实 USB 丢帧与连续采集需现场按 `onsite_checklist.md` 执行。
- 真实机械臂运动、清错、模式/保护修改、夹爪写入仍被禁止；当前 `error_code=2` 未解决前只读/合成测试数据仅用于工程验证，不可直接用于正式训练。
