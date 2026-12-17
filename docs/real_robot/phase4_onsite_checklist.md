# Phase 4 现场最小剩余操作清单（Windows 真实三相机与机械臂安全确认）

> **历史清单更新说明（Phase 6，2026-12-17）**：错误码 2 已通过一次现场授权 `clear_error_information()` 恢复为 0 并完成 120 s 只读监测稳定（非运动授权）。真实控制后端、手柄遥操作与现场安全/控制验收要求已更新为 [`phase6_onsite_control_checklist.md`](phase6_onsite_control_checklist.md)，操作见 [`teleop_guide.md`](teleop_guide.md)；本文件中“错误码 2 未解决/禁止清除/真实写入禁用”等旧状态已被取代。**其中 Windows 物理环境下的真实三相机统一界面验收、设备身份/方向绑定、连续采集与 TimeSync、三路光学同步标记验证仍有效且当前沙箱无法替代，需现场在 Windows 物理环境完成；任何真实运动仍需单独现场授权。**

本清单只列**沙箱无法代替现场人员完成、且进入真实试点前必须完成的最小动作**。沙箱已完成并验证的
项目（Jetson 部署、真实腕部 ≥10 min 采集、TimeSync 长测、PNG/JPEG 实测、非运动分布式合并/负例、
`test_only` 训练接口 smoke、79 项测试）见 `phase4_test_report.md`，无需重复。

> 所有真实机械臂写入保持禁用。错误码 2 未解决、独立急停与安全控制未现场验证、未获现场明确授权前，
> 不执行任何运动/夹爪动作，不自行清除错误、不修改保护或控制模式。不要把 Windows 网络服务当作实时安全停止。

## 1. 先在 Windows 上打开真实三相机统一界面（得到真实预览截图与设备身份）

在 Windows 的仓库根目录执行（PowerShell / cmd）：

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install opencv-python numpy pyyaml
:: 可选： .venv\Scripts\python -m pip install pygrabber

mkdir runs\real_robot\phase4_onsite 2>nul
.venv\Scripts\python -m real_robot camera-probe --backend dshow > runs\real_robot\phase4_onsite\windows_camera_probe.json
scripts\real_robot\windows_start.bat
```

- [ ] 确认 Jetson 端已按 `scripts/real_robot/jetson_start.sh` 启动并监听 `8766`（见第 2 节）。
- [ ] 浏览器打开 `http://127.0.0.1:8765/`，在界面把两台真实外置 USB 相机分别绑定为
  `external_a`（nominal_scene）与 `external_b`（perturbed_scene），腕部相机显示 Jetson 真实画面。
  本机绑定写入 `runs/real_robot/windows/camera_assignments.local.json`，**不要提交到 Git**。
- [ ] 核对三路真实画面同时可见、方向正确（无 180° 旋转；如现场安装需要旋转，在本地配置中显式配置并记录）、
  机械臂只读状态含 `error_code=2`、手柄状态可显示、同步质量/最新校准可显示。
- [ ] **保存真实三相机统一界面截图**（本轮沙箱无 Windows 相机/浏览器，未生成该截图）；保存
  `camera-probe` 输出与界面状态（`/state` 或界面导出的 JSON）到 `runs\real_robot\phase4_onsite\`。

## 2. 真实 Windows 双外置相机 + Jetson 腕部 ≥10 分钟连续采集与 TimeSync 长测

1. Jetson 上启动只读服务（如已运行可跳过）：

```bash
cd /home/jetson/RIDE-VLA
scripts/real_robot/jetson_start.sh
```

2. Windows 上启动统一界面后，**不要进入机械臂运动**：在界面启动一次非运动录制并保持 ≥10 分钟，或使用
   现有 `windows-app`/UI 提供的连续预览录制功能；同时另开一个 Windows 终端跑跨主机长测：

```bat
.venv\Scripts\python -m real_robot timesync --host 192.168.124.36 --port 8766 ^
  --client-id windows --duration 600 --interval 5 --samples-per-round 8 ^
  --sample-interval 0.01 --log runs\real_robot\phase4_onsite\timesync_600s.jsonl
```

- [ ] 保留 Windows 会话原始目录 `runs/real_robot/windows/sessions/<session_id>/<episode_id>/`
  与 `runs/real_robot/windows/timesync.jsonl`，以及 Jetson `runs/real_robot/jetson/` 下对应原始数据与日志。
- [ ] 记录双外置相机 ≥10 分钟实际 fps、时间戳来源、掉帧、队列深度、CPU、磁盘写入量/吞吐；用
  `camera-diagnose` 对 Windows 帧索引做间隔/丢帧统计，用 `timesync` JSONL 计算 offset、RTT、半 RTT
  不确定度与漂移（按 `phase4_test_report.md` §2.5 的门限判断是否可用于 formal，不合格就重测，不放宽门限
  或把接收时间当曝光时间）。
- [ ] 如磁盘/CPU 吃紧，在**本地** Windows 配置中将 `save_format` 改为 `jpg`、`jpeg_quality: 95` 后重测
  并记录对比（不改仓库默认示例配置；不提交机器特定配置）。

## 3. 三路真实相机的光学同步标记验证（现场人员配合）

1. 让三台真实相机同时看到同一视觉变化标记：例如在共同视场内放置 LED 亮灭、手机闪光灯、遮挡/移开高对比
   色卡等，做至少 5–10 次清晰、间隔 ≥0.5 s 的“变/灭”事件；可用统一界面录制一段非运动短片，或保存三路
   原始帧及索引（不要进入运动）。
2. 从三路 `frames.jsonl`/图像中定位每个事件首次变化的帧 `frame_index` 与 `t_capture_mono_ns`，计算三路
   相邻帧相对时间差；重复不同亮度/曝光设置。
3. 记录结果（三路最大/中位偏差 ms、帧率、分辨率、曝光设置、是否通过选定容差，如 ≤1 帧/≤50 ms；未通过则
   调整相机/曝光后重测）。把结论写入 `runs\real_robot\phase4_onsite\optical_sync_result.json` 并附截图；
   在通过前，正式试验数据只能视为时间戳最近邻对齐，不能宣称已达到硬件曝光同步。

## 4. 机械臂错误码 2、独立急停与安全控制确认（现场安全前置条件）

- [ ] 使用只读命令记录当前机械臂身份/状态（不写硬件、不清错）：

```bash
# Jetson 上只读
cd /home/jetson/RIDE-VLA
python3 -m real_robot robot-state --config configs/real_robot/jetcobot.yaml --samples 6 --interval 0.1
```

- [ ] 把 `docs/real_robot/error_code2_diagnostic_report.md` 中的厂商诊断信息（设备型号/序列号/固件版本、
  错误码 2 出现条件、只读原始返回、照片/指示灯等）提交 Yahboom/厂商并取得书面确认：错误码含义、是否允许
  正常操作、推荐处理方式。**不要自行清除错误**。
- [ ] 由现场安全负责人确认独立硬件急停（不被 Windows 或 Jetson 软件依赖）、工作空间/速度限制、停止
  行为/断连失效安全行为，并在**未授权运动前**完成独立验证记录；确认前继续只做非运动验收。
- [ ] 只有上述安全条件全部满足且现场人员明确授权后，才讨论修改 `verified`/写入配置、执行真实运动或
  正式采集；本轮不包含、也不授权任何真实运动。

## 5. 交付前最后的代码与凭据动作（Windows 有权限环境执行）

- [ ] 若 GitHub 远端仍无 Phase 4 提交，在已配置本地授权 GitHub 凭据的 Windows 仓库执行
  `git push origin real-robot/jetcobot-nosd:real-robot/jetcobot-nosd`（只推独立分支，不改 `aefd`；
  不要把 SSH/GitHub 密码或 token 写进代码、配置、日志、命令历史文件或报告）。
- [ ] 把 Windows 上真实三相机截图、camera-probe、双相机 ≥10 min 统计、光学同步结果、现场安全确认记录
  归档到本地/交付目录，**原始大规模采集数据和机器特定配置不要提交 GitHub**；正式训练数据只接受
  formal 模式 converter 输出，test_only 数据继续隔离并保留 `TEST_ONLY_DO_NOT_TRAIN` 标记。

## 最小完成判据

1. 浏览器中三路真实图像 + 只读机械臂状态（错误码 2 可见）+ 手柄 + 同步质量均可打开并留有截图；
2. Windows 双外置与 Jetson 腕部均完成 ≥10 分钟连续采集统计，TimeSync 长测有 offset/RTT/不确定度/漂移
   与原始日志；
3. 三路光学同步标记结果有记录且达到约定容差（否则正式配对中明确标记未通过）；
4. 真实设备身份/方向绑定保存在本地未入库；一例真实三相机非运动 episode 可拉取、SHA-256 校验、合并、
   校验报告且不会因错误码 2/缺帧/断连/时间异常被误标 formal 有效；
5. 厂商错误码 2 确认、独立急停与安全验证记录齐备（或明确保持只读/不进入真实运动）。
