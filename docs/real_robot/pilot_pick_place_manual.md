# 第一阶段试点：`pick_place_red_block` 5 条真实专家示教采集手册

- **Task ID**: `pick_place_red_block`
- **Instruction**: `Pick up the red block and place it in the tray.`
- **目标**：在获得现场授权并解除门禁后，按本流程完成 5 条清晰、可复核的真实专家示教（先做小规模试点，不进行大规模采集）。
- **当前状态（2026-12-17，Phase 6）**：错误码 2 已通过一次现场授权清错恢复 0 并完成 120 s 只读监测稳定（见 `error_code2_focused_investigation_20261217.md`；该授权不是运动授权）。真实 `PymycobotTransport`/`PymycobotControlBackend` 已实现并接入 `RobotInterface.from_config`（默认配置仍 dry-run/只读）；现场真实控制验收与 5 条示范**尚未执行**，原因是尚无单独现场运动授权，且当前环境无 Windows 物理相机访问权限、无法验收真实三相机部署。现场步骤见 `phase6_onsite_control_checklist.md` 与 `teleop_guide.md`。**在真机控制、安全保护与三相机同步均验收通过并获授权前，不得开始真实示教。**

## 1. 开始前必须全部通过的门禁（缺一不可）

1. **错误码**：已完成一次授权清错与 120 s 稳定监测（`error_code=0`）。每条示教/每次上电后仍须只读复查 `error_code == 0`、`power_on/controller_connected == 1`；禁止自动清错，若 2 或其他错误码重新出现则停止并保留证据排查，不得加入白名单。
2. **现场安全签署**：按 `phase6_onsite_control_checklist.md` 完成物理急停/断电验证、工作空间与限位、低速/步长、夹爪有效范围与方向、停止/手柄失联/通信异常保护实测；签署真机 `SafetyProfile`（仅 git-ignored 本地配置，不入库机器特定文件）。
3. **控制后端授权**：真实控制后端已实现（默认 dry-run；需完整本地 verified profile + `robot.allow_hardware_writes: true` 才启用，启动前只读检查固件关节限位）。现场低速空载验证、停止行为验证、现场代码/配置评审与**单独现场运动授权**全部完成前不得启用写入；任何写入只走 `RobotInterface.request_action()`，不得绕过安全层。
4. **相机与数据**：Windows 上完成 `camera-probe` 并绑定两个外部相机的稳定身份/方向；三路预览画面共同视场满足任务需要（红块/托盘可见）；真实三相机 ≥10 min 连续采集与静态闪光/运动标记延迟验证通过并记录。
5. **时间同步**：Windows ↔ Jetson TimeSync 在现场网络下稳定，UI 显示有效校准且 `half-RTT/2` 满足转换器门槛（默认 ≤10 ms），异常监测无未处理告警；完整同步日志路径已记录。
6. **数据目录**：现场原始/合并目录与正式输出目录在本地磁盘且空间充足（10 分钟测试约 3.9 GB/路相机；PNG 约 0.43 MB/帧；建议预留 ≥20 GB 并按实际调整）；不要提交原始数据到 Git。

## 2. 现场准备与任务复位（每条示教前）

1. **上电与只读检查**：由现场人员按安全 SOP 上电/确认急停可用；确认机械臂处于安全姿态、周围无干涉。启动 Jetson 服务后，在 Windows UI 检查：
   - Jetson 连接正常；机器人反馈 `error_code=0`、电源/控制器连接正常；
   - 手柄连接，摇杆/按键候选动作预览与现场物理映射一致（`onsite_checklist.md` 已确认）；
   - 三路预览正常、FPS/掉帧正常；时间同步质量正常。
2. **任务布局复位**：在桌面/托盘的固定起始标记位置放置红色方块，托盘位置固定并确保位于已验证工作空间内；确认红块/托盘未被遮挡，摄像头上无遮挡物；清理无关物体。
3. **人员就位**：操作者持手柄站在可随时触及物理急停的位置；辅助人员确认录像/记录开始与结束；禁止无关人员进入机械臂运动范围。
4. **复位后确认**：在 UI 中重新确认机器人错误码仍为 0、画面与布局正确；若任何异常，不开始录制。

## 3. 单条示教录制步骤（统一 Windows UI）

1. 打开 `http://127.0.0.1:8765/`（或现场确认的本地地址）；任务/指令字段确认为：
   - Task ID: `pick_place_red_block`
   - Instruction: `Pick up the red block and place it in the tray.`
2. 点击 **开始录制**（`POST /api/session/start`）。确认 Windows 侧出现 `recording` 状态且 Jetson `record_start` ack 已返回（`session.json` 中 `state=recording`，`jetson_start_ack` 存在）；Windows 侧 external_a/b 与 Jetson wrist 均在录制计数增长。
3. 操作者通过已验证的真实手柄遥操作（真机写入路径必须走 `RobotInterface.request_action()` 经安全校验与执行记录）完成：
   - 移动到红块上方 → 下探/对准 → 夹爪闭合抓取 → 抬起红块 → 移至托盘上方 → 放下并松开夹爪 → 撤回到安全位置；
   - 动作平稳、无碰撞、无超限/无安全事件；若中途闯入、滑落、碰撞风险、急停触发等，按第 4 节处理。
4. **人工成功标记**：确认红块稳定在托盘内后，在 UI 点击 **标记成功**（`POST /api/session/mark_success value=true`）；若已明确失败则点击失败（`value=false`）。
5. 点击 **停止录制**（`POST /api/session/stop`，`aborted=false`）。等待自动拉取 Jetson 原始文件（大小/SHA-256 校验）与合并完成；UI 显示 `merge_status`、`valid_demonstration` 及错误/原因。
6. 检查合并结果（见第 5 节）；通过后记为 1 条合格示教，填写现场记录表。

## 4. 失败/异常处理（任一条均不得伪造成成功）

- **物体滑落/未抓起/放偏/任务未完成**：点击 **标记失败**（`value=false`）→ 停止录制。该 episode 保留原始文件与合并记录，但 `success=false`、`valid_demonstration=false`，不得用于正式训练；复位后重新采集。
- **安全相关事件（碰撞风险、异常声音、急停、超限、错误码非 0、设备掉线）**：
  1. 立即通过物理急停/断电保证安全（软件停止不能替代物理急停）；
  2. UI 点击 **中止**（`POST /api/session/abort`）或让服务安全停止；Jetson 侧会 finalize 并标记 `aborted`/`manual_abort`、`success=null`；
  3. 记录事件时间、现象、设备状态与处理；排查后按安全流程复位；该 episode 仅作故障分析，不可用于训练。
- **录制/网络异常**：若停止 ack 失败或拉取/合并失败，原始数据仍保留；修复网络/服务后使用 UI **重试拉取与合并**（`/api/session/retry_merge`）。若原始数据不完整、缺 `COMPLETE`、session/episode ID 不匹配、设备异常等，合并会标为 `error/abnormal`，不得用于训练。
- **误标记**：当前流程不支持事后把失败/中止改为成功；如标记错误，放弃该条重录并保留原始记录审计。
- **禁止**：删除/篡改原始日志、用重复帧掩盖丢帧、把 dry-run/未执行动作数据用于正式训练、绕过 Jetson 安全层从 Windows 发送运动指令。

## 5. 每条示教的质量验收

自动检查（合并 `merge_report.json`、`DatasetValidator`）：

- `merge_report.status == "completed"`、`success == true`、`manual_abort == false`、`abnormal_reasons == []`、`valid_demonstration == true`；
- 三路相机 `external_a`/`external_b`/`wrist` 均有有效帧；无错误事件（`safety_stop`/`camera_error`/`state_read_error` 等为 0），丢帧在阈值内；
- 时钟同步：`meta.distributed.timesync_calibration` 存在，`uncertainty_half_rtt_ms <= 10 ms`，漂移检查通过（`drift_estimated=true` 时 `|drift_ppm| <= 100`）；
- 动作：`actions_dispatched > 0`，无未执行/拒绝动作（formal 要求每个记录动作均 `accepted && dispatched && !dry_run`），动作-状态偏差、状态/相机 gap 满足配置；
- 原始 Windows raw（`runs/real_robot/windows/sessions/<sid>/<eid>` 含 `jetson_raw/pull_manifest.json`）与 Jetson raw（`runs/real_robot/jetson/sessions/<sid>/<eid>`）都保留，不删除。

人工复核（每条）：

- 三路预览/录像对应同一物理过程，wrist 与 scene 内容吻合；无遮挡、无明显时间错位；
- 动作平滑且为专家期望轨迹，成功标记与画面一致；记录备注（异常/遮挡/重试原因）。

## 6. 5 条试点汇总与转换

1. 完成 5 条合格（`valid_demonstration=true`）的真实示教；如出现失败/中止，保留其记录并另补做，直至累计 5 条合格。
2. 在 Windows 仓库根目录执行正式转换（输出目录必须不存在；不要与 test_only 混用）：

```powershell
.venv\Scripts\python -m real_robot convert ^
  --episodes runs\real_robot\windows\episodes ^
  --out runs\real_robot\datasets\pick_place_red_block_pilot ^
  --mode formal ^
  --converter-config configs\real_robot\converter_pick_place.yaml
```

3. 检查退出码 0 与输出摘要；确认：
   - `manifest.json`: `mode="formal"`、`formal=true`、`test_only=false`、`task_id="pick_place_red_block"`、`instruction` 完全一致、`episodes_accepted=5`、无 `TEST_ONLY_DO_NOT_TRAIN`；
   - `splits.json`: 按整 episode 划分（5 条默认 `val_ratio=0.2` 会产生 1 条 val、4 条 train；train/val episode 不重叠，`leakage_check="passed"`）；
   - `norm_stats.json`: `metadata.statistics_source="train_split_only"`，仅 train 统计；
   - `samples.jsonl`: 每个样本 `views.student`=external_b+wrist，`views.teacher_nominal`=external_a+同一 wrist，`same_view_teacher="student"`，`instruction_shared=true`，`camera_valid_mask` 三路全 true；无任何样本使用动作执行后的图像作为决策输入；
   - `quality_report.md`: 样本数、skew P50/P95/max、丢帧率、时钟质量满足配置；`rejected_samples.jsonl` 中拒绝原因可接受或有记录。
4. 保存转换摘要、`quality_report.md`、`splits.json`、`manifest.json` 副本到现场交付目录（不要将原始图像/大规模数据提交 Git）。

## 7. 现场记录表模板（每条示教一行）

| # | 日期/时间 | 操作者 | Session/Episode ID | 启动同步 offset/half-RTT | 成功? | 中止? | 合并状态 / valid_demo | 失败/重试原因 | 原始数据路径确认 | 备注 |
|---:|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | | | |
| 2 | | | | | | | | | | |
| 3 | | | | | | | | | | |
| 4 | | | | | | | | | | |
| 5 | | | | | | | | | | |

## 8. 当前阻塞项（必须在真机试点前解决）

- 现场真实控制验收与单独运动授权（`phase6_onsite_control_checklist.md` 尚未现场执行/签署；当前默认仍 dry-run/只读）；
- Windows 物理环境下的真实三相机部署、设备绑定、三路预览、TimeSync、连续采集与光学同步标记验证（当前环境无 Windows 物理相机/GUI 访问权限，不能以合成测试替代验收）；
- 真实三相机验收通过后，现场采集 `pick_place_red_block` 5 条真实专家示范，并完成自动合并、质量检查、正式转换与回放；当前尚未采集，故无真实数据质量报告；
- 现场网络下 TimeSync 稳定性确认与日志留存；本地配置/原始数据均不入库。
