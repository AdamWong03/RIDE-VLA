# 第三阶段非运动测试报告（相机质量、TimeSync、分布式录制/合并、转换器）

日期：2026-12-16（Asia/Shanghai）  
分支：`real-robot/jetcobot-nosd`（基于 `bea7087`）；**全程未发送任何真实机械臂运动/夹爪/清错/模式/保护指令**。

## 0. 测试环境与限制

- 控制/开发沙箱：Linux x86_64，Python 3.10.12，numpy 2.2.6，cv2 5.1.0，PyYAML 6.0.4，pytest 9.2.0（依赖安装于 `/tmp/pydeps`）；**无 Windows、无物理 USB 相机、无 `/dev/video*`**。
- Jetson：`jetson@192.168.124.36`，Python 3.10.12，pymycobot 3.4.6，cv2 4.10.0，numpy 1.23.5，pytest 7.4.4；真实 wrist UVC 相机 `/dev/video0`（by-path `platform-3610000.usb-usb-0:2.2:1.0-video-index0`，640×480 YUYV ~15 fps）。
- **未进行的真实测试（不得伪造）**：Windows 物理 USB 双相机设备探测/身份绑定/真实双相机 ≥10 min 连续采集；真实 Windows 本机 Unified UI 截图；真实 Windows↔Jetson 物理网络三相机静态闪光/运动标记延迟标定。沙箱中 `camera-probe` 明确返回 `is_windows=false, devices=[]`（`test_logs/phase3_camera_probe_sandbox.json`），不虚构检测结果。上述代码/入口已实现并在合成/注入设备下测试，需在现场 Windows 执行。

## 1. 单元/集成测试

- 沙箱全量 pytest（`real_robot/tests`）：**76 passed**（日志 `test_logs/phase3_pytest_sandbox.log`；本次新增 40 个测试：windows_camera 5、control_backend 7、timesync 5、distributed 5、windows_ui 3、converter 15；保留/适配 Phase 2 测试 36 个）。
- 新增测试覆盖：
  - Windows 相机枚举解析/注入设备探测/GUID 优先/名称/索引回退/方向与时间戳字段；
  - 计划控制后端完整/部分下发、失败、未验证安全拒绝、safe_stop 禁用、真实配置守卫；
  - TimeSync 不对称延迟边界、低 RTT/残差过滤、漂移、漂移 span 保护、完整日志、异常检测、loopback 服务器/客户端；
  - Jetson service ↔ client ↔ WindowsHostRuntime（loopback 三相机合成）分布式录制、校验和拉取、非零时钟偏移映射、异常 session ID/缺 COMPLETE/中止、UI HTTP 端点与三路 MJPEG、禁止运动端点、设备分配持久化；
  - 转换器 formal 准入门禁（mock/dry-run/未执行/aborted/成功率/时钟/缺相机/合成相机/质量比例）、三路原始→双槽视图（wrist 完全一致）、因果性（dispatch 前 +3ms 帧不被选中）、动作块 padding/index/mask、train-only 统计、按整 episode 划分、OpenPI 32-D、test_only 隔离。
- Jetson 远程运行所选 Python 兼容测试（`test_timesync.py`、`test_windows_camera.py`、`test_converter.py`）：**25 passed in 2.08s**。
- CLI smoke：
  - `convert --mode formal` 对 mock/合成相机 fixture 拒绝：退出码 2，原因 `formal_gate:synthetic_camera_in_meta`（`test_logs/phase3_converter_cli_formal_rejection.log`）；
  - `convert --mode test_only` 同 fixture：退出码 0，2 episodes accepted（1 train / 1 val，12 samples，norm digest `b976c542a3b0b032`），输出目录含 `TEST_ONLY_DO_NOT_TRAIN`（`docs/real_robot/test_logs/phase3_converter_cli_test_only_summary.json`；实际输出在会话 outputs/test_logs/phase3_converter_smoke_test_only/，不进入仓库正式数据目录）。

## 2. 相机质量测试（真实 Jetson wrist UVC）

### 2.1 ≥10 分钟连续采集（第二阶段部署代码 / `/tmp/nosd_long_capture`）

启动脚本 `/tmp/nosd_long_capture.sh` 于 2026-12-16 19:11:44 启动，19:21:48 结束；请求 600 s，实际 collection `duration_s=601.984`（含相机打开/初始化开销），真实流首末帧时间跨度 `599.967 s`。

| 指标 | 实测值 | 来源 |
|---|---|---|
| 写入帧数 | **9000**（frame_index 0–8999） | manifest + frames.jsonl |
| 平均帧率 | 流内 `9000 / 599.967 s = 15.000 fps`；manifest `actual_fps=14.9991`；集合口径 `14.9506 fps`（含启动） | manifest / 帧时间戳 |
| 帧间隔（用户态接收戳） | min 62.72 ms / P50 67.92 ms / P95 68.29 ms / max 69.47 ms / mean 66.67 ms | frames.jsonl 重算 |
| 丢帧/读失败 | `capture_dropped_sum=0`、`frames_queue_dropped=0`、`frames_invalid=0`、`read_failures=0`、时间戳非单调 0 | manifest/stats/frames |
| CPU | 单核占用（进程 interval）均值 65.72%，P95 70.2%，max 71.4%；整段 avg 65.65% | 5 s 监控日志（120 行） |
| 写盘吞吐 | writer bytes `3,882,737,484 B / 601.984 s = 6.45 MB/s (6.15 MiB/s)`；`du -sb` 目录 `3,886,979,779 B`（9002 文件）≈ 6.46 MB/s | manifest + monitor 末尾 du |
| 单帧 PNG 写盘耗时 | P50 33.74 ms / P95 38.99 ms / max 75.32 ms | frames.jsonl `write_duration_ms` |
| 单个 PNG 平均大小 | ≈ 431.4 KB（3.88 GB / 9000 帧） | 计算 |
| `/proc/<pid>/io write_bytes` | 监控记录一直为 0 | 本机内核统计未反映页缓存写入，**不采用它计算吞吐**；改用 writer 字节数与 `du` |

日志：`docs/real_robot/test_logs/phase3_jetson_camera_10min_manifest.json`、`phase3_jetson_camera_10min_monitor.log`。

**时间戳来源核实（重要）**：

- 该 10 分钟测试运行的是第二阶段部署在 Jetson `/tmp/nosd_real_robot_test` 的旧代码/旧帧记录，只有 `t_capture_mono_ns`/`t_capture_wall_ns`/`t_write_*`，没有新字段（所以该日志中 `timestamp_source` 缺省、`t_receive_mono_ns` 为 null）。其 `t_capture_mono_ns` 同样是在用户态 OpenCV `VideoCapture.read()` 返回后立即采样，**不是硬件曝光时间**。
- 已把第三阶段代码部署到 `/tmp/nosd_phase3_test` 并做 20 s 采集验证新字段：

| 20 s 验证采集 | 实测 |
|---|---|
| collection duration / 流跨度 | 22.020 s（含启动）/ 20.000 s |
| frames_written | 301，0 丢帧，0 错误 |
| bytes_written | 130,055,417 B（约 5.91 MB/s） |
| `timestamp_source` | `"user_space_receive"` |
| `t_receive_mono_ns` / `t_capture_mono_ns` | 同一采样值（`read()` 返回后立即取） |
| `t_device_ns` / `t_driver_ns` | null（当前 OpenCV/UVC 路径未向应用暴露设备/驱动时间戳） |
| `t_capture_wall_ns` | 用户态 wall clock 同刻采样，用于异常检测/日志可读性，不作为曝光时间 |

日志：`phase3_jetson_wrist_capture_20s_manifest.json`、`phase3_jetson_wrist_capture_20s_first_frame.json`。真实 wrist 预览图：`phase3_real_wrist_preview.jpg`（由真实 Jetson service `preview("wrist")` 返回的 JPEG 保存，640×480）。

结论：在当前无设备时间戳的驱动/OpenCV 接口下，所有相机时间戳均明确标注为**用户态接收时间**，不能当作硬件曝光时间；这限制真实图像采集延迟的精确标定，需要现场用共视闪光/运动标记评估（见第 5 节）。

### 2.2 第三阶段真实相机 10 分钟测试说明

第三阶段代码在真实 Jetson wrist 上完成了 20 s 连续验证（301 帧、0 丢帧）。10 分钟连续采集数据来自同一真实相机/同一采集实现（仅时间戳字段为旧版），**未宣称完成 Windows 双外部相机 10 分钟测试**；Windows 侧 ≥10 min 测试需现场执行（命令见 `distributed_architecture.md`，UI 状态中 FPS/丢帧/磁盘字节持续可见）。

## 3. TimeSync 实测（沙箱主机 ↔ 真实 Jetson service，局域网 192.168.124.36）

运行：`python -m real_robot timesync --host 192.168.124.36 --port 8766 --client-id sandbox-host --duration 24 --rounds 6 --interval 4 --samples-per-round 8 --sample-interval 0.01 --log ...`  
完整 48 次 exchange + 6 轮 calibration 日志：`docs/real_robot/test_logs/phase3_timesync_sandbox_to_jetson.jsonl`；摘要：`phase3_timesync_sandbox_to_jetson_summary.json`。

- 48 次 exchange 全部 ok；单次 RTT：min 4.82 ms / median 77.01 ms / P95 313.08 ms / max 465.13 ms（链路波动明显，存在百毫秒级尖峰；所有原始值保留在日志）。
- 各轮低 RTT 筛选后 RTT median：94.47、78.90、33.04、26.03、7.42、16.91 ms；每轮 8 样本保留 3–5 个；偏移估计（server−client）依次为 `56526581.20、56526567.16、56526554.91、56526551.25、56526540.12、56526539.33 ms`，各轮总跨度 41.87 ms（前几轮网络抖动；后两轮差约 0.8 ms）。
- 最后一轮：rtt_min 14.18 ms、rtt_median 16.91 ms、rtt_p95 19.04 ms，**half-RTT 不确定度 8.46 ms**；offset 边界 `[56526530.71 ms, 56526547.83 ms]`，边界宽 17.13 ms；残差 RMS 2.26 ms / max 3.92 ms；`samples_used=3/8`。
- 因单轮样本时间跨度仅约 0.12 s，`drift_estimated=false`、`drift_ppm=0`、`drift_span_ns=120356130`，`method=low_rtt_midpoint_offset_only`；这是刻意防止把短时噪声伪报为 ppm 漂移（此前单轮线性拟合曾得到 −1316 ppm 的不可信结果，已修复并加入测试）。
- 无异常事件触发（本轮阈值：offset 跳变 >100 ms、RTT 尖峰 >5×前轮且 >50 ms、wall jump >200 ms；阈值内的波动已通过 burst 过滤/不确定度体现）。
- 说明：该结果反映沙箱所在虚拟化主机到 Jetson 的 WiFi/局域网路径，**不等同于 Windows 现场主机实测**；现场 Windows 上应再次运行并观察 UI 中 latest calibration / anomalies，只有 `half-RTT` 小于 converter 门槛（默认 10 ms）且稳定的校准用于录制。

## 4. 真实 Jetson service + 分布式录制/合并集成测试（非运动）

配置：Jetson 使用真实 `configs/real_robot/jetson_wrist.yaml`（真实机械臂只读、真实手柄、真实 wrist 相机、`dry_run=True`、`write_enabled=False`、safety 未验证）；主机端由沙箱内 `WindowsHostRuntime` 代替（**external_a/external_b 为合成相机**，64×48，15 fps；不是 Windows 物理相机、不是真实多视角配对数据，仅验证跨主机协议/时间映射/合并/拉取/校验链路）。

结果（`docs/real_robot/test_logs/phase3_real_service_integration_summary.json`、`phase3_real_service_merge_report.json`；录制中状态快照 `phase3_unified_ui_state_mid_recording.json`）：

- 会话 `sess_20261216_201552_f500cc8a` / episode `ep_20261216_201552_pick_place_red_block_b23b23`；Jetson 真实状态 `error_code=2`，teleop 候选动作被安全层拒绝（`safety_profile_unverified`、`robot_error_code_nonzero:2`）。
- 拉取/合并：合并状态 `completed`、`success=true`（人工标记成功）、`manual_abort=false`、`abnormal_reasons=[]`、checks 全部通过（无 ID/完整性异常）；`valid_demonstration=false`（符合预期，见下）。
- 计数：state 27；action_requests 33、actions_dispatched **0**、actions_rejected **33**、safety_events 33；相机 external_a 50 / external_b 50 / wrist 49 帧（queue drops 0；external 合成流 starting 丢 1 帧）；合并后 wrist 真实帧 49 张、external 合成帧各 50 张、原始 `jetson_raw` 与 Windows raw 都保留；`pull_manifest.json` 含 SHA-256 校验结果。
- 时间映射验证：wrist 原始帧（Jetson monotonic）在合并目录中 `t_capture_host_mono_ns` 保留原值，`t_capture_mono_ns` 依据校准映射到 Windows 参考时钟；external_a/b 帧 `t_capture_mono_ns == t_capture_host_mono_ns`。
- 对齐质量（合并 `DatasetValidator`）：external_a__external_b 最近邻 skew median 0.46 ms / max 0.88 ms（同主机合成流）；external_a__wrist median 10.83 ms、P95 20.92 ms、max 144.01 ms；external_b__wrist median 10.36 ms、P95 20.47 ms、max 143.73 ms；action-state skew median 39.56 ms、P95 118.68 ms、max 124.70 ms（状态 8.1 fps，受真实只读查询延迟/错误影响）；state 采样 max gap 262.8 ms（验证配置下阈值 1500 ms）。
- 校验错误/警告（真实反映当前硬件状态，故不能进入正式数据）：错误 `robot_error_code_nonzero`（27 个状态样本 error_code=2 不在白名单 [0]）；警告 `dry_run_episode`；`demo_invalid_reasons=['dry_run_episode','validation_errors']`。
- 该测试同时验证了：read-only 运行下动作不会被下发（0 dispatched）；录制/预览/拉取/合并不依赖运动使能；真实服务在 `kill -TERM` 前保持响应；合并后数据被 formal 转换器拒绝（因未执行动作/错误码），不能用于正式训练。
- 限制：external_a/b 为合成流，**不可当作真实多视角配对数据**；Windows 物理双相机 + 真实共享视场延迟测试仍待现场。

## 5. 仍需现场完成的验证（不阻塞已完成的非运动软件交付）

1. 在真实 Windows PC 上执行 `camera-probe`，记录两台 USB 相机的实际型号/设备路径/CIM 信息/支持分辨率与像素格式，确认 GUID/预期名称/索引稳定绑定与方向设置；保存输出。
2. 真实 Windows 双相机连续采集 ≥10 min（UI 或采集命令），记录实际 fps、时间戳间隔、丢帧、CPU、磁盘吞吐/文件大小；确认 Windows OpenCV/UVC 路径下 `t_device_ns=null`/`timestamp_source=user_space_receive` 的实际表现。
3. 真实三相机（两个外部 + wrist）共同视场下做静态闪光/运动标记同步延迟测试：在统一时间轴记录标记事件，按时间戳计算三路相机相对延迟，评估用户态时间戳偏差和真实采集延迟（不要用本报告中的 10.8 ms 合成帧间 skew 替代真实光学延迟标定）。
4. 现场 Windows 网络下运行 TimeSync 至少数分钟并保留日志；确认 UI 显示最新 calibration、half-RTT、drift_estimated、anomalies。
5. 错误码 2 的厂商确认与清除（`error_code2_diagnostic_report.md`）；SafetyProfile/急停/限位/速度/停止行为现场签署（`onsite_checklist.md`）；之后才可讨论写入使能与 5 条 `pick_place_red_block` 真实示教试点（`pilot_pick_place_manual.md`）。

## 6. 本次日志与产物索引（均位于 `docs/real_robot/test_logs/`）

- `phase3_error_code2_readonly.json`：真实机械臂只读错误诊断原始 JSON；
- `phase3_jetson_camera_10min_manifest.json`、`phase3_jetson_camera_10min_monitor.log`：真实 wrist 10 分钟连续采集 manifest 与 5 s 监控；
- `phase3_jetson_wrist_capture_20s_manifest.json`、`phase3_jetson_wrist_capture_20s_first_frame.json`：第三阶段新时间戳字段真实采集验证；
- `phase3_real_wrist_preview.jpg`：真实 wrist 预览截图（service preview 返回的 JPEG）；
- `phase3_timesync_sandbox_to_jetson.jsonl`、`phase3_timesync_sandbox_to_jetson_summary.json`：真实 TimeSync 日志与摘要；
- `phase3_real_service_integration_summary.json`、`phase3_real_service_merge_report.json`、`phase3_unified_ui_state_mid_recording.json`：真实 Jetson service + 合成 external 的分布式集成证据；
- `phase3_camera_probe_sandbox.json`：沙箱无 Windows 相机时的诚实探测输出；
- `phase3_converter_cli_formal_rejection.log`、`phase3_converter_cli_test_only_summary.json`：转换器 CLI smoke；
- `phase3_pytest_sandbox.log`：最终全量 pytest 日志。
