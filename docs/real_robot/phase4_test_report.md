# Phase 4：本地部署与现场验收实测报告（JetCobot / NOSD 三相机架构）

日期：2026-12-16  
分支：`real-robot/jetcobot-nosd`（不改动 `aefd` 主线）  
离线 bundle（本轮输入）：`outputs/RIDE-VLA-real-robot-jetcobot-nosd.bundle`，导入前包含提交
`59bb5fec78461b6f652cd68de78f25f8a9c83752`（tree `c4d48d147c772dd1bb3faec03cfae7681b306706`）  
Phase 4 附加代码/日志/报告已作为后续本地提交记录在同一分支；本轮结束时该分支最新本地 commit
SHA 与 GitHub 推送状态见最终回复及 `docs/real_robot/test_logs/phase4_github_push_attempt.log`。

> **诚实边界（先写在最前面）**
>
> 本轮 Claude 的 shell 是可访问 Jetson SSH 的隔离 Linux x86_64 沙箱，**没有 Windows 主机 shell 执行入口，也没有
> Windows USB 相机 / 桌面浏览器的访问能力**。因此以下三项在沙箱内**不可能真实执行**，本报告不伪造其结果：
>
> 1. Windows 本机真实双外置 USB 相机的枚举、设备身份绑定、方向检查、双相机 ≥10 分钟连续采集；
> 2. Windows 上打开真实三相机统一界面并截取“三路真实图像”浏览器截图；
> 3. 三台真实相机共同观察视觉变化标记的光学同步验证（也需要现场人员配合）。
>
> 沙箱内实际完成的是：共用代码与脚本的测试、Jetson 端真实腕部相机 ≥10 分钟采集、真实腕部 + 真实只读机械臂
> 参与的非运动分布式 episode（**外部两路在沙箱集成测试中为 64×48 合成源，仅测试分布式协议/合并/校验，不得当作
> 真实多视角配对数据或正式示范**）、跨主机 TimeSync 长测、PNG/JPEG 编码实测、合并负例验证，以及明确标记
> `test_only` 的训练接口 CPU smoke test。Windows 本机的真实操作步骤已压缩为可执行的一键命令与现场最小清单。
>
> 真实机械臂当前错误码 2 未解决；本轮保持 `allow_hardware_writes: false`、`safety.verified: false`，未清除错误、
> 未改控制模式、未发送任何运动命令；真实 episode 中 `actions_dispatched=0`、`actions_rejected=36`。

---

## 1. 代码与环境部署

### 1.1 Git bundle 导入与完整性核对

- `git bundle verify`：bundle 完整、仅含引用 `refs/heads/real-robot/jetcobot-nosd`，指向
  `59bb5fec78461b6f652cd68de78f25f8a9c83752`。
- 新目录从 bundle 干净 clone 后：`HEAD=59bb5fec...`、`HEAD^{tree}=c4d48d147c772dd1bb3faec03cfae7681b306706`，
  与工作仓库 `59bb5fe^{tree}` 一致；未触碰 `aefd` 分支。
- 详见 `docs/real_robot/test_logs/phase4_bundle_import_verification.log`。

### 1.2 Jetson 服务部署与运行环境

- 设备：`jetson@192.168.124.36`；系统 Python 3.10.12，已有 `opencv 4.10.0`、`numpy 1.23.5`、
  `pymycobot 3.4.6`、`pytest 7.4.4`，未改动系统关键配置，未安装 OpenPI 训练大包。
- 通过 bundle 导入部署至 `/home/jetson/RIDE-VLA`（启动脚本可执行）；Phase 3 代码远端子集
  `test_timesync.py test_windows_camera.py test_converter.py` 25 passed。
- 启动方式（与仓库 `scripts/real_robot/jetson_start.sh` 一致，环境变量可覆盖）：

```bash
cd /home/jetson/RIDE-VLA
NOSD_JETSON_CONFIG=configs/real_robot/jetson_wrist.yaml \
  scripts/real_robot/jetson_start.sh
```

实际启动日志（`/tmp/phase4_service.log`，已存档 `docs/real_robot/test_logs/phase4_service_startup.log`）确认监听
`0.0.0.0:8766`，模式为 read-only / dry-run runtime，`writes_enabled=False`，无运动端点。启动后的
真实服务状态：`server_id=jetson`、`dry_run=true`、`write_enabled=false`、
`robot_backend=pymycobot-readonly`、`robot_error_code=2`；腕部相机预览
`640×480, frame_index=1007, timestamp_source=user_space_receive`。

Phase 4 提交 `2828de280244daeeaf430eba0067b0f9928dba59` 也已通过新 bundle 在 Jetson 上 fast-forward 部署
（`/home/jetson/RIDE-VLA`, tree `1d9cc567bef616f32b33ccaa30d9d14ae7128bb6`），远端全套
`real_robot/tests` 为 **79 passed**（`docs/real_robot/test_logs/phase4_jetson_pytest_79.log`）；随后停止旧进程、
用 `scripts/real_robot/jetson_start.sh` 重新启动更新后服务，确认监听 `0.0.0.0:8766` 并返回
read-only/dry-run 启动日志，短时 TimeSync 验证 RTT median 7.052 ms、半 RTT 3.526 ms、offset 56527362.436 ms
（`phase4_service_restart_timesync_verify.jsonl`），验证后已优雅停止该测试后台进程（避免遗留无人监督服务）。

### 1.3 Windows 运行时配置与一键启动（本机执行入口）

Windows 代码与 Phase 3 相比未重写；依赖与启动步骤在
`docs/real_robot/distributed_architecture.md`。Windows 仓库根目录执行：

```bat
:: 一次性环境（已有 .venv 可跳过；不需要在 Windows 安装 pymycobot/ROS/OpenPI）
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install opencv-python numpy pyyaml
:: 可选，用于改善 DirectShow 名称显示： .venv\Scripts\python -m pip install pygrabber

:: 1) 真实设备枚举（两台外置 USB 相机）并核对身份/分辨率/方向
.venv\Scripts\python -m real_robot camera-probe

:: 2) 一键启动统一界面（自动使用 .venv；默认连接 Jetson 192.168.124.36:8766）
scripts\real_robot\windows_start.bat
```

浏览器打开 `http://127.0.0.1:8765/`。Windows UI 没有运动端点，任何 `/api/motion*`、`/api/robot*` 或含 `move`
的路径均返回 403 `motion_disabled_on_windows`；实时安全停止由 Jetson 本地执行，不依赖 Windows 网络服务。
相机分配/本机身份写入 `runs/real_robot/windows/camera_assignments.local.json`，不入库。

**沙箱实际验证范围**：统一 UI 的 HTTP/状态/流端点与录制控制在沙箱内已完成测试（3 项 windows UI 测试），
Phase 4 集成时保存了 `ui_state_mid_recording.json`；沙箱没有 Windows USB 相机，无法实际枚举真实双外置相机，
也没有生成真实三相机浏览器截图。已保存的真实图像证据是 Jetson 腕部相机真实预览/采集帧
（如 `outputs/test_logs/phase4_non_motion_episode/real_wrist_preview.jpg`）。

### 1.4 GitHub 推送

沙箱内没有可用的 GitHub 登录凭据或凭据助手（`git push --dry-run` 报 `could not read Username for
'https://github.com': terminal prompts disabled`）；未绕过、未写入任何密钥。最终推送尝试输出存档为
`phase4_github_push_attempt.log`；若仍然失败，需在有本机已授权凭据的 Windows 环境执行
`git push origin real-robot/jetcobot-nosd:real-robot/jetcobot-nosd`（只推送独立分支，不改 `aefd`）。

---

## 2. 真实连续采集、编码开销与 TimeSync 长测

### 2.1 Jetson 真实腕部相机 10 分钟连续采集（PNG）

数据目录（Jetson 本地，未提交大文件）：`/home/jetson/RIDE-VLA/runs/real_robot/phase4_capture_10min_png`。  
日志：`docs/real_robot/test_logs/phase4_capture_10min_*.{json,jsonl,txt}`。

| 项目 | 实测值 |
|---|---|
| 时长 | 601.94 s（21:40:55–21:50:58 +08:00） |
| 相机 | 真实腕部 UVC `/dev/v4l/by-path/platform-3610000.usb-usb-0:2.2:1.0-video-index0` → `/dev/video0` |
| 请求/实际格式 | 640×480 YUYV 请求 15 fps，设备报告 15 fps，`opencv_v4l2` |
| 写入帧数 / 文件数 | 9,000 帧；9,002 个文件（含索引/元数据），总目录 3,895,655,191 B |
| manifest 统计 | 写入 3,889,652,825 B；`frames_queue_dropped=0`，`capture_dropped_sum=1`，写错误 `[]` |
| 帧流统计 | 帧流跨度 599.94 s，流 fps 14.9997；`frames_valid=9000`，`frames_invalid=0`，`read_failures=0` |
| 帧间隔 | min 33.66 ms / p50 67.92 ms / p95 68.28 ms / max 100.23 ms；非单调 0 |
| 帧写耗时 | p50 33.82 ms / p95 39.09 ms / max 91.84 ms / mean 33.87 ms |
| 写队列积压 | 最大深度 1，p95=0，非零样本 6/9000 |
| 时间戳来源 | 全部 `user_space_receive`；`t_device`、`t_driver` 非空数均为 0；`t_receive == t_capture` 全部成立；wall−mono 偏差范围仅 0.031 ms（非曝光时间保证） |
| 方向处理 | 全部 `orientation_applied=none`；像素格式 BGR |
| 平均帧大小 | 432,183.6 B/帧（PNG） |
| 进程 CPU | 区间 p50 66.47%，p95 70.83%，峰值 71.89%（单核百分比口径，final avg 66.51%） |
| 内存 | RSS 峰值 73,400 KB，最后 72,256 KB；系统 MemAvailable ~13.35 GB |
| 磁盘吞吐 | 以 `du -sb` 间隔计算 p50 6.50 MB/s，p95 6.58 MB/s，峰值 6.60 MB/s |

说明：`/proc/<pid>/io` 在该环境不可读（字段为空），因此吞吐采用目录字节差分与 manifest 写入字节互证。

### 2.2 PNG 存储/编码开销实测与高质量压缩选项

对 10 分钟采集中的 30 帧 640×480 图像做编码微基准（日志
`docs/real_robot/test_logs/phase4_encoding_benchmark.json`），并做了 32.04 s 真实 `save_format: jpg,
jpeg_quality: 95` 采集（日志 `phase4_jpg_30s_manifest.json`）：

| 编码 | 编码耗时 p50 / p95 / max (ms) | 平均 KB/帧 | 估算 10 min@15fps | 备注 |
|---|---:|---:|---:|---|
| PNG compression 0 | 14.84 / 15.64 / 15.76 | 901.98 | 8.313 GB | 无损、最大 |
| PNG compression 1 | 31.56 / 31.84 / 32.02 | 463.93 | 4.276 GB | 无损 |
| PNG compression 3 | 53.88 / 54.19 / 54.19 | 449.97 | 4.147 GB | 无损 |
| PNG compression 6 | 169.09 / 170.74 / 170.77 | 432.10 | 3.982 GB | 无损、慢 |
| PNG compression 9 | 286.50 / 295.92 / 299.11 | 430.31 | 3.966 GB | 无损、极慢 |
| JPEG q98 | 2.80 / 2.84 / 34.96 | 130.13 | 1.199 GB | 有损 |
| JPEG q95 | 2.42 / 2.45 / 2.46 | 74.59 | 0.687 GB | 有损，配置已支持 |
| JPEG q90 | 2.22 / 2.25 / 2.28 | 45.67 | 0.421 GB | 有损 |
| JPEG q85 | 2.15 / 2.17 / 2.18 | 33.23 | 0.306 GB | 有损 |

实际 30 s JPEG q95 测试：451 帧、0 丢帧、写法 34,364,926 B（约 76.2 KB/帧）、流实际 14.9996 fps，
折合 10 分钟约 0.64 GB。

结论与选项：PNG 是明确瓶颈（体积 ~3.90 GB/10min、编码/write 占用可观 CPU，单核 p50 66.5%），而仓库现有
`save_format: jpg`、`jpeg_quality: 95` 已原生支持，无需架构重构。建议正式采集前在 Windows/Jetson 配置中选用
`save_format: jpg`、`jpeg_quality: 95`（需要更高保真可用 98；若必须无损则保留 PNG，但接受磁盘/CPU 成本）。
该选择只影响存储与编码，不改变时间戳、配对、因果选择或校验逻辑；JPEG 有损压缩的视觉保真需现场在真实相机上
抽查确认（本轮沙箱未改默认配置，实际 PNG 采集日志均保留）。

### 2.3 跨主机 TimeSync 长测（Windows 参考沙箱 ↔ 真实 Jetson）

- 日志：`docs/real_robot/test_logs/phase4_timesync_long_sandbox_to_jetson.jsonl`（894 行：784 次 exchange、
  98 round、10 anomaly、session 起止），摘要 `..._summary.json`，聚合分析 `..._analysis.json`。
- 覆盖时间：首末 exchange `t4_client_mono` 跨度 390.50 s；成功 exchange 781，失败 3（seq 113–115
  Timeout）；异常 10 条（7 次 RTT spike + 3 次 exchange_failed）。
- 单次 exchange RTT（ms）：min 3.02 / median 67.35 / p95 369.30 / max 1003.59；单次半 RTT
  不确定度（ms）：min 0.76 / median 16.84 / p95 92.32 / max 250.90。
- 98 个 round 的 calibration：每轮 RTT median ms min 3.34 / median 22.14 / p95 91.43 / max 117.85；
  半 RTT 不确定度 min 1.67 / median 11.07 / p95 45.71 / max 58.92 ms；**51/98 轮的半 RTT 超过
  默认 10 ms 正式门限**。末轮 calibration：offset 56527073.866 ms、RTT median 37.75 ms、半 RTT 18.88 ms、
  `drift_estimated=false`、`method=low_rtt_midpoint_offset_only`（8 样本用 3）。
- 对全部 781 个成功 exchange 做聚合拟合：offset 56527050.725 ms，`drift_ppm=+151.02`、
  `drift_estimated=true`、span 369.40 s、低 RTT 选出 26 个样本，残差 RMS 0.694 ms / max 1.636 ms。
  **重要限制**：该斜率与网络排队/非对称延迟强混杂（RTT 3 ms–1 s 波动、3 次超时），不能直接当作 Jetson
  硬件晶振漂移；需要现场安静网络下重测漂移。逐轮日志均保留原始四个时间戳，不把主机接收时间声称为曝光时间。
- 同架构在真实服务集成 episode 中的短时校准：offset 56527127.325 ms、RTT median 4.441 ms、
  半 RTT 2.221 ms、`drift_estimated=false`，通过 converter 10 ms 半 RTT 门限（但 episode 因其他正式门禁无效）。

### 2.4 真实光学同步验证（尚未完成，需现场人员）

本轮无法执行真实三相机共同观察的视觉变化标记测试，**未编造任何光学同步数据**。现场人员操作提示见
`phase4_onsite_checklist.md` 第 3 节：让所有三路相机同时看到同一 LED/闪光/遮挡变化标记，录制含至少若干次
突变事件的短片，导出各相机发生突变的帧序号与 `t_capture_mono_ns`，比较三路相邻帧在时间轴上的偏移，确认
曝光/传输延迟是否在选定容差内；重复不同亮度/曝光设置后，才把 `optical_sync_validated` 视为通过。

### 2.5 基于实测的对齐容差与有效样本保留策略建议

当前所有相机时间戳是**用户态接收时间**（`t_receive == t_capture`，`t_device/t_driver` 空），这是已知限制；
在光学同步验证前，不应把跨主机对齐误差说成硬件曝光同步精度。

1. **时间同步门限**：保留四时间戳与低 RTT 选样；正式录制前在安静链路跑多轮校准，采用默认
   `max_clock_uncertainty_ms=10`（半 RTT）与 `max_clock_drift_ppm=100`；只对校准失败或半 RTT 超限的 session
   允许重试校准，不放松门限来“洗白”数据。长测中 >50% 轮次超 10 ms 说明当前链路负载下需重测/重试，而不是接受
   18–59 ms 误差。每次录制保存所用 calibration 原文与原始 exchange 日志。
2. **帧选择与年龄**：沿用 converter 的因果规则：每个样本在决策截止 `min(t_request_mono_ns,
   t_dispatch_mono_ns)` 之前选最近邻帧，绝不使用截止后帧；建议同时记录并限制所选帧年龄（cutoff −
   t_capture）与同一样本三路帧间最大偏斜。基于 15 fps（帧周期 66.7 ms）及实测 p95 帧间隔 68.3 ms，
   正式试点建议把单路所选帧最大年龄限制在 200 ms（≈3 帧间隔，超出记为缺帧/丢样）作为硬约束，episode 级
   `max_camera_gap_ms` 从 500 ms 收紧到约 200–250 ms（先用现场日志确认抖动，再定死）；三路帧间最大偏斜
   先维持配置的 50 ms 门限，光学同步通过后再按实测曝光偏移收紧/补偿。当前合成集成的 external↔wrist
   最大偏斜出现过 127 ms，说明仅靠当前标定不足以保证严格对视，不能作为正式配对样本。
3. **有效样本保留**：不使用插值/补帧来填补缺帧或跨截止帧；对每个动作时刻，只要任一相机无截止前帧或所选帧
   年龄/偏斜/解码不合格，就丢弃该样本（`rejected_samples.jsonl` 记录原因），不把该样本送入训练。以 episode
   为单位按完整 episode 划分 train/val（不跨集泄漏）；训练数据仅保留 `valid_sample_ratio >= 0.8` 的
   正式 episode（现有 converter 默认门限），且 episode 必须 completed/success、非 dry-run、已写入授权、
   safety verified、真实相机源、所有动作已执行、validator `valid_demonstration=true`。不完整、断连、缺帧、
   时间同步异常或时钟质量不足的 episode 保留为隔离/错误记录，不能进入 formal。
4. **状态/动作与存储**：状态 10 Hz 名义间隔但沙箱集成 p95 约 262 ms（负载导致），正式试点的
   `max_state_gap_ms` 建议先从 500 ms 收紧到 300 ms 并观察现场实际抖动；`action_state_skew_ms` 实测 p95
   127.8 ms，配置 150 ms 可保留，若现场更高再现场评审。长期采集优先 JPEG q95 降低磁盘与写入占用，减少
   队列积压和掉帧风险。

---

## 3. 分布式录制与合并验收

### 3.1 真实服务非运动 episode（真实腕部 + 只读状态；外部相机为沙箱合成）

脚本用 Phase 3 的真实 `DistributedJetsonClient`/`DistributedSessionRecorder` 连接真实 Jetson 服务
`jetson@192.168.124.36:8766`，由 Windows 端（沙箱角色）创建 session/episode，启动 `external_a`/
`external_b`（**受沙箱无 USB 相机限制，配置为 `source=synthetic` 64×48 15 fps，仅测试分布式协议，不声称
真实多视角**）与 Jetson 真实腕部相机（640×480 YUYV 15 fps）和真实机械臂只读状态；整个 episode 约 3.5 s，
未发送运动命令。完整合并结果与报告已复制到
`outputs/test_logs/phase4_non_motion_episode/`，日志摘要在
`docs/real_robot/test_logs/phase4_negative_checks_summary.json` 对应基础用例之外另见
`phase4_non_motion_episode/integration_summary.json` 与 `merge_report.json`。

- 会话/集编号两端一致：`sess_20261216_215717_33d45069` /
  `ep_20261216_215717_pick_place_red_block_6ad5b4`。
- 握手确认全部成功：`record_prepare_ack.ok=true`、`record_start_ack.ok=true`、
  `record_confirm_start_ack.ok=true`、`record_stop_ack.ok=true`、`record_confirm_stop_ack.ok=true`；
  Windows 端 session 状态 `stopped`、`aborted=false`、`error=null`、`success_marked=true`。
- 原始日志拉取：60 个文件、22,918,533 B；`pull_manifest.json` 逐文件含 `size` 与 `sha256`（客户端按
  SHA-256 校验通过后才完成拉取与合并），两端 raw 数据在各自目录保留；合并结果保留 `*_host_mono_ns`
  并在 Windows 参考单调时钟上生成统一时间戳（`clock_domain=windows_reference_monotonic`）。
- 合并报告：`status=completed`、`success=true`、`manual_abort=false`、`abnormal_reasons=[]`；
  `DatasetValidator`：`valid_demonstration=false`，错误 `robot_error_code_nonzero`（29 个状态样本
  error_code 不为 0）与 `dropped_frames_detected`（external_a/b 各 4 次缺帧，来自合成外部源启动瞬间），
  警告 `dry_run_episode`；`actions_dispatched=0`、`actions_rejected=36`、状态 29 条、事件 42 条、
  相机帧 external_a/b 各 52、wrist 53。可见真实安全边界（错误码 2、dry-run、未授权）使**正式有效示范保持
  false**，没有任何运动下发。
- 正式隔离：对上述合并集运行 `mode=formal` converter 被拒绝（`formal_gate:episode_not_completed:error` 等
  多项，见负例汇总）；`test_only` converter 输出才带 `TEST_ONLY_DO_NOT_TRAIN` 标记且被训练 smoke 接受。
  真实服务集成时启动的 Jetson 服务是 `dry_run`/`write_enabled=false`，没有运动端点，所有保护仍在 Jetson 本地。

### 3.2 断连、不完整、缺帧、时间同步异常负例（不会误标为正式有效）

对上述真实服务 episode 的原始副本逐项注入异常并重新合并/校验/尝试 formal converter（结果
`docs/real_robot/test_logs/phase4_negative_checks_summary.json`，逐例 merge report 在
`outputs/test_logs/phase4_negatives/`）：

| 注入异常 | 合并结果 | 关键失败检查 / Validator / 正式 converter | 是否误标 formal valid |
|---|---|---|---|
| Windows 端 LinkError 断连（Jetson 侧仍完成） | `status=error`, `success=null`, `valid=false` | `windows_session_error_free`、`aborted_sides_consistent`、`jetson_aborted_status`；validator `episode_not_completed`；formal 拒绝 | 否 |
| Jetson 原始缺少 `COMPLETE`（不完整录制） | `status=error`, `success=null`, `valid=false` | `jetson_complete_marker_present:COMPLETE`；validator `episode_not_completed`；formal 拒绝 | 否 |
| 删除一个已声明的 external_a 帧文件 | `status=completed`, `success=true`（仅为操作者标记），`valid=false` | validator `camera_frame_file_missing`、`invalid_camera_frame`；formal 拒绝 | 否（`valid_demonstration=false`，protocol success 不等于有效示范） |
| 删除整个 `camera_external_b` 流 | `status=error`, `success=null`, `valid=false` | `required_camera_external_b`；formal 含 `missing_camera_external_b` | 否 |
| 删除 Windows 会话中的 TimeSync 校准 | 修复后 `status=error`, `success=null`, `valid=false` | `timesync_calibration_present`、`camera_wrist_mapped`；未映射字段标 `clock_mapped=false/clock_domain=jetson_host_raw_unmapped`；formal 拒绝 | 否 |
| 注入时间同步质量异常（RTT median 250 ms → 半 RTT 125 ms >10 ms；drift 151 ppm >100 ppm） | `status=completed`, `success=true`（操作者标记），`valid=false` | formal converter 明确记录 `formal_gate:clock_sync_quality_exceeds:uncertainty=125.00ms,drift=151.00ppm` 并拒绝；本轮 episode 另有既有 dry-run/error2 原因 | 否 |

负例过程中发现并修复了一个真实缺陷：当 Windows 会话缺少 TimeSync 校准时，`_map_camera_frame_record`
原先对 Jetson 帧直接 `assert cal is not None` 导致合并进程崩溃；现改为不伪造统一时钟时间、保留
`*_host_mono_ns` 并标记 `clock_mapped=false`，合并正常返回 `status=error`。`real_robot/tests/test_distributed.py`
新增回归测试覆盖缺校准与缺帧文件两个场景（该文件 6 passed）。

---

## 4. 真机模型训练接口最小 smoke test

脚本：`real_robot/training_smoke.py`（明确拒绝非 `test_only` 数据；测试数据 3 个合成 episode →
test_only converter 输出 18 样本，train 12 / val 6，均带 `TEST_ONLY_DO_NOT_TRAIN`）。测试入口：

```bash
python -m real_robot.training_smoke \
  --dataset <converter test_only 输出目录> \
  --out <smoke_result.json>
```

本轮实测结果：`docs/real_robot/test_logs/phase4_training_interface_smoke.json`（`status=passed`,
`test_only=true`, `formal_training_performed=false`）。**环境披露**：沙箱只有 CPU PyTorch
2.7.1+cpu + safetensors，无 JAX/OpenPI/Transformers 完整运行时及 π0.5 预训练权重/GPU；smoke 在无法
import 时注入最小内存 stub 仅满足 `ecsd` import，真正执行的是训练仓库现有
`ecsd.model.Inputs`、`ecsd.objective.direct_step/flow_terms/demo_row_loss/sd_row_loss`、
`ecsd.ema.ModelEMA`、`ecsd.checkpoint.save_student/save_ema` 源码，而网络用极小可微 torch 网代替
PI0Pytorch，仅验证张量形状、条件/mask、归一化和反向传播，不产生任何有意义的策略动作或正式训练结果。

实际检查与结果：

| 检查项 | 实测 |
|---|---|
| 真实动作/状态维度 | 原始状态 7-D、动作 7-D；OpenPI 动作宽度 32；模型输入 padding 7→32，后 25 通道全 0 |
| 动作 chunk 与 mask | test_only 样本 H=3；尾部 padded 样本 `valid_mask=[True,True,False]`、`pad_length=1`、indices `[4,5,5]`；`actions_raw` 与 samples 顺序、`action_valid_mask`、converter `openpi_actions_norm32` 一致 |
| 相机槽与 mask | `base_0_rgb`（场景）与 `left_wrist_0_rgb`（腕部）mask=True；`right_wrist_0_rgb` mask=False 且像素全 0；学生场景=external_b，教师场景=external_a；**共享腕部槽两视图逐像素一致**（变体显示教师只替换场景槽） |
| 语言条件 | 样本/批次共用同一 instruction（`Pick up the red block and place it in the tray.`）；教师/学生 token 与 mask 完全一致；`same_view` 参考观测与学生观测为同一对象 |
| 归一化与 padding | converter `norm_stats.json` 可被 OpenPI `NormStats` deserializer 解析；state/action `q01/q99` 离线归一化与 converter `openpi_state_norm32` / `openpi_actions_norm32` 在容差 1e-5 内一致；0 padding 在归一化之后 |
| 图像预处理 | smoke 明确使用 BGR→RGB、等比缩放加黑边到 224、**不做 LIBERO 的 180° 旋转** |
| 三训练路径与反向传播 | `augfm`：FM loss 0.78555745，SD loss 0，`reference_forward=false`；`ecsd`（NOSD）：FM 同值，SD loss 8.03e-11，`reference_forward=true`，grad norm ≈1.171956；`same_view`：FM 同值，SD loss 0.0，`reference_forward=true`，grad norm ≈1.171958；三条路径均对 student 产生非零梯度，teacher 参数无梯度且处于 inference mode |
| EMA | `ModelEMA` 更新后逐参数满足 `shadow = decay*shadow_prev + (1-decay)*param`（decay=0.999），`copy_into(reference)` 后参考网权重与 shadow 同步；`ema_updates=1` |
| checkpoint | 真实 `save_student`/`save_ema` 写出 `model.safetensors`、`aefd.json`（EMA 标 `"weights":"ema"`）、`assets/physical-intelligence/libero/norm_stats.json`；`safetensors.torch.load_file` 严格重载成功，student/EMA 哈希不同；smoke 产物仅存 `outputs/test_logs/phase4_training_interface_smoke_checkpoints/`，不进入正式训练 |
| 推理输出接口 | 对重载 student 网做 4 步 Euler flow 循环（噪声形状 [2,3,32] → 速度 [2,3,32] → 解码 `from_openpi_actions` → [2,3,7]），输出全 finite；声明为极小替身网络的接口验证，**不是 π0.5 真权重推理结果** |

接口集成发现（未修改 `aefd`/训练主线，供真机训练接入时处理）：

1. `ecsd.data.space.DatasetSpace` 按 LIBERO 8-D `STATE_LAYOUT` 校验，不能直接喂真机 7-D 数据；
   `ecsd.model.Inputs` 与 OpenPI `NormStats` 反序列化则兼容真机 7-D 状态/动作与 converter 统计。
2. `reference_observation(arm="ecsd")` 无条件把两个相机槽都换成 `batch["images_clean"]`；真机适配器必须把
   `images_clean[1]` 设为与学生腕部相同的像素（本 smoke 已这样做）。当 `online_aug_prob>0` 时，现有
   student 在线增强也会对腕部槽做颜色/光度变换，而 clean 参考仍是增强前腕部像素，导致两视图共享腕部不再逐像素
   一致（smoke 实测 `online_aug_prob=1.0` 时 `shared_wrist_exact=false`，`prob=0` 时为 true）。真机 NOSD
   训练需设置 `online_aug_prob=0` 或由训练侧修改为“参考视图复用增强后的学生腕部槽”。
3. 现有 `demo_row_loss`/`sd_row_loss` 没有 `action_valid_mask` 参数；虽然 converter 为 chunk 尾部重复最后
   有效动作并保存 mask，训练 loss 目前会把 padding 位置也计入。真机训练接入需在 loss/采样侧 mask 掉无效
   chunk 步骤或仅使用完整有效 chunk（本 smoke 只验证了 mask 元数据与 padding 相干性，未改训练 loss）。
4. 真机图像预处理必须绕过 LIBERO `PairedDataset.preprocess_frame` 的 180° 旋转；smoke 的
   `preprocess_real_frame` 给出不旋转基线。

---

## 5. 安全边界与现场最小操作

- 真实机械臂错误码 2 仍未解决，本轮未尝试清除错误/解锁/改控制模式/发送运动；Jetson 配置保持
  `allow_hardware_writes: false`、`safety.verified: false`，真实 episode 的 `actions_dispatched=0`。
- 厂商诊断所需信息见 `docs/real_robot/error_code2_diagnostic_report.md`；现场需按
  `docs/real_robot/phase4_onsite_checklist.md` 完成错误码确认、独立急停与安全控制验证，再讨论任何真机运动。
- 本轮没有把 mock/合成数据称为真机安全验证，也没有把主机接收时间称为硬件曝光时间；三相机模型视图保持
  Student/AugFM=external_b+wrist、NOSD 教师=external_a+同一 wrist、Same-view 复用 Student 的原约束。

---

## 6. 交付物索引

| 交付物 | 位置 |
|---|---|
| 三相机统一界面代码与一键启动 | `scripts/real_robot/windows_start.bat`、`real_robot/windows_app.py`、`docs/real_robot/distributed_architecture.md`；Windows 实机打开截图需现场执行后在浏览器查看（沙箱无法生成真实截图） |
| Jetson 一键启动 | `scripts/real_robot/jetson_start.sh`；已部署 `/home/jetson/RIDE-VLA` |
| 真实腕部预览与采集证据 | `outputs/test_logs/phase4_non_motion_episode/real_wrist_preview.jpg`；10 分钟采集日志 `docs/real_robot/test_logs/phase4_capture_10min_*`；Jetson 原始帧目录 `runs/real_robot/phase4_capture_10min_png` |
| 连续采集与同步测试报告 | 本报告 §2；TimeSync 原始/分析日志 `phase4_timesync_long_*` |
| 非运动 episode 与质量报告 | `outputs/test_logs/phase4_non_motion_episode/`（含完整合并 episode、merge_report、integration_summary、raw_evidence）；负例见 `outputs/test_logs/phase4_negatives/` |
| 训练接口 smoke | `real_robot/training_smoke.py`、`docs/real_robot/test_logs/phase4_training_interface_smoke.json`、`outputs/test_logs/phase4_training_smoke_test_only/` 与 `phase4_training_interface_smoke_checkpoints/` |
| 现场最小清单 | `docs/real_robot/phase4_onsite_checklist.md` |
| 日志与测试 | `docs/real_robot/test_logs/phase4_*`，全套真实机器人测试 79 passed（`phase4_pytest_sandbox.log`） |
| 离线 bundle | 原始 `outputs/RIDE-VLA-real-robot-jetcobot-nosd.bundle`；Phase 4 更新包 `outputs/RIDE-VLA-real-robot-jetcobot-nosd-phase4.bundle`（包含 Phase 4 最终提交） |
| GitHub 远端分支/commit | `real-robot/jetcobot-nosd`；推送受沙箱无 GitHub 凭据阻塞，见 `phase4_github_push_attempt.log`，最终 SHA 见回复 |
