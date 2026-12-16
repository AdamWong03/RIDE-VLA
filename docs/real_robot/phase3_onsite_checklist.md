# 第三阶段交付后：下一阶段现场最小操作清单

本清单只列进入真机试点前**必须由现场人员完成**的最小操作；不重复第二阶段硬件调查。完整安全门禁见 `onsite_checklist.md`。在下列项目完成并明确授权前，保持 `allow_hardware_writes=false`、`safety.verified=false`、不做真实运动/夹爪写入/清错/模式修改。

## 0. 立即可以做（非运动，不依赖授权）

- [ ] 拉取/部署分支 `real-robot/jetcobot-nosd`；Jetson 启动 `scripts/real_robot/jetson_start.sh`，确认日志 `writes_enabled=False`、服务监听 8766；Windows 启动前先执行 `.venv\Scripts\python -m real_robot camera-probe > camera_probe.json`；
- [ ] 把 Windows `camera_probe.json`（CIM 名称、设备路径、OpenCV index、GUID/名称、支持分辨率/像素格式）与两台相机实际外观/位置对应记录；
- [ ] Windows 打开 `http://127.0.0.1:8765/`，选择 `external_a`=Nominal 场景相机、`external_b`=Perturbed 场景相机（优先 GUID；只有 index 时用预期名称辅助）与方向（旋转/翻转），确认三路预览与 Jetson 状态/错误码、手柄、候选动作、每相机 FPS/丢帧、同步质量显示正常；
- [ ] 确认录制/预览不依赖运动使能；不点击任何不存在的“运动”功能（UI 无运动端点）。
- [ ] 在 Windows 运行同步测量（例如 30–60 s）并把完整 `timesync.jsonl` 日志留在本地；记录现场 RTT/偏移/bound/异常；确认 UI 中最新校准 half-RTT 是否满足 ≤10 ms 及稳定性。

## 1. 相机与同步现场验证（非运动）

- [ ] **Windows 双外部相机 ≥10 分钟连续采集**：用已绑定真实设备身份的本地配置（不要提交本地机器配置）执行 `camera-collect` 或经 UI 录制并保持 `aborted`/不标成功（不产生有效训练 demo）：
  - 命令示例（在 Windows 仓库根，先按实际设备生成忽略于 Git 的 `configs/real_robot/windows_host.local.yaml`）：  
    `.venv\Scripts\python -m real_robot camera-collect --config configs\real_robot\windows_host.local.yaml --out runs\real_robot\windows_capture_10min --seconds 600`
  - 记录：两路实际 fps、帧间隔 P50/P95/max、丢帧/队列丢帧、CPU/内存、磁盘吞吐与文件大小、每帧 `timestamp_source`/`t_device_ns`/`t_receive_mono_ns`；确认未把用户态接收时间写成曝光时间；
  - 若 Windows 驱动/后端能提供设备时间戳，记录来源并在 `timestamp_source` 中区分；若仍为 `user_space_receive`，保持标注不变。
- [ ] **真实三相机（external_a + external_b + wrist）共视闪光/运动标记**：
  1. 将两外部相机与 wrist 摆到能同时看到同一标记区域/棋盘/闪光 LED 的位置，任务布局/相机安装最终位置可在此步固定并记录；
  2. 在 Windows UI 录制（或三路采集）期间，让标记在共视区域做一次明显移动/闪光（或多次），停止并合并该段（可标失败，仅用于同步诊断）；
  3. 从合并后的 `camera_external_a`、`camera_external_b`、`camera_wrist` 原始帧中分别找出标记事件首次出现的帧（人工/离线脚本），读取统一时间轴 `t_capture_mono_ns`，计算三路相对延迟（事件帧时间差、最大值、P50/P95 若多次重复）；与 TimeSync half-RTT/offset 误差对照记录；
  4. 不要用单相机重复帧或合成图伪称多视角配对；不要用网络到达时间对齐训练样本。
- [ ] 检查真实三相机连续采集 ≥10 分钟（若 Windows 10 min 完成，确认三路均无异常掉线/超阈值丢帧；Jetson wrist 已有 10 min 数据，可复用/补测）。
- [ ] 检查录制原始数据/本地配置不入库：`git status` 不应出现 `*.local.yaml/json`、`runs/`、原始视频/图像数据。

## 2. 错误码 2 与安全前置（阻塞真实运动）

- [ ] 将 `error_code2_diagnostic_report.md` + `test_logs/phase3_error_code2_readonly.json` 发给厂商/查阅官方文档，确认：`error_information=2` 在固件 6.5/robot_version 101 的官方含义、是否锁存、断电/复位是否清除、JetCobot 上 `read_next_error` 语义、推荐的只读确认与清错/复位步骤、MoveIt/URDF 与固件限位/J6 偏置关系；保存厂商回复。
- [ ] 由现场人员在厂商允许范围内执行清错/复位（本项目代码不自动执行），随后只读复查并记录 `error_information=0`；如仍非 0，不得进入运动测试。
- [ ] 完成 `onsite_checklist.md` 中 A2–A6：物理急停/断电、工作空间、关节硬件限位、最大速度/步长、夹爪范围/方向、通信超时与失效安全停止行为；现场签署 `SafetyProfile`（仅本机配置）。
- [ ] 确认现场明确授权范围、监督人、首次仅低速/小范围真机动作验证方案；完成 `test_control_backend` 之后的真实 transport 代码评审与离线/空载验证（当前真实写入仍禁用）。
- [ ] 现场核对真实手柄映射与候选动作方向（在无写入 dry-run 下逐一拨动摇杆/按键确认，不实际运动）；确认急停可达。

## 3. 真实 5 条试点示教（仅在上述全部通过并授权后）

- [ ] 按 `pilot_pick_place_manual.md` 执行：任务 ID `pick_place_red_block`、Instruction `Pick up the red block and place it in the tray.`；每条开始前复位并确认 `error_code=0`、三路预览/同步正常；
- [ ] 完成 5 条合格真实示教（失败/中止保留记录并重做）；每条 UI 显示合并 completed、valid_demonstration=true、无错误/丢帧超限、时钟质量通过；
- [ ] 运行正式转换器生成 `pick_place_red_block_pilot`（formal），检查 `episodes_accepted=5`、无 TEST_ONLY 标记、三路视图/同一 wrist/因果性/整 episode 划分/train-only norm stats/OpenPI 32D 正确；保留质量报告与现场记录表。

## 4. 现场最小记录与交付

- [ ] 保存：Windows `camera_probe.json`、Windows 双相机 10 min manifest/监控、现场 TimeSync 日志、三相机共视闪光/运动标记延迟记录、厂商错误码回复、SafetyProfile 签署记录、5 条 pilot 的 `merge_report`/quality report/转换摘要；
- [ ] 将非机器特定、无凭据、无大规模原始数据的日志摘要归档到仓库文档；原始图像/数据保留本地并按现场数据管理要求备份。

## 5. 明确禁止事项提醒

- 未获厂商确认/现场授权前：不得真实运动、夹爪写入、自动初始化、清错、改模式、解除保护、改限位；
- 不得依赖 Windows 网络服务做实时安全停止；安全保护必须留在 Jetson 本地；
- 不得把 mock/dry-run/未执行/对齐失败/mock 相机数据用于正式训练；不得提交 SSH 密码、密钥、机器私有配置或大规模原始数据到 Git。
