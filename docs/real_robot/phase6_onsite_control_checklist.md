# Phase 6 现场安全与真实控制验收清单（JetCobot）

**当前状态**：JetCobot 错误码 2 已于 2026-12-17 通过一次现场授权的 `clear_error_information()` 恢复为 0，并完成 120 s 只读监测稳定（证据见 [`test_logs/phase6_error2_clear_authorized_20261217.json`](test_logs/phase6_error2_clear_authorized_20261217.json) 与 [`error_code2_focused_investigation_20261217.md`](error_code2_focused_investigation_20261217.md)）。**清错授权仅限当时操作，不是机械臂运动授权。**

本清单中的真实运动验证**尚未执行**：当前没有单独、明确的现场运动授权。默认配置 `configs/real_robot/jetcobot.yaml` 仍是 dry-run/只读（`allow_hardware_writes: false`、`safety.verified: false`）。只有现场人员完成本清单并单独授权后，才可启用真实控制；现场人员按本文逐项操作、记录、签字。**不要猜测安全参数，不要把厂商名义极限直接当作安全工作范围。**

> 禁止事项（全程）：不自动清错；不绕过安全层/错误码检查；不改变控制模式或限位；不重新标定零位（夹爪开合范围测量除外，按本清单受控记录）；不自动归位/自动初始化（无启动运动、无自动 home 代码）；不通过网页发送运动指令；不把 Windows 网络服务当作实时安全停止；任何异常立即停止测试，不自动恢复运动。

## 0. 现场授权与安全前提（运动前逐项确认）

- [ ] **独立运动授权**：现场负责人明确授权本轮真实运动测试的范围、速度/幅度上限、操作者、监督者、起止时间和停止流程，并记录在下方签署表。**此前清错授权不算运动授权。**
- [ ] **独立硬件急停**：确认物理急停/断电方式独立于 Jetson 与 Windows，操作者随时可触及；按厂商安全 SOP 在安全姿态下实际验证急停能切断机械臂驱动/运动，记录结果；急停触发后若出现错误码，不自动清错，按厂商流程人工处理。
- [ ] **安全空间与人员**：机械臂运动范围内清空无关人员/物品，红块/托盘等任务物体在后续验证前保持在运动范围外；操作者与监督者就位；工作台/机械臂固定稳固，确认当前姿态无干涉、无悬垂负载、无夹手风险。
- [ ] **现场资料**：备齐 JetCobot 厂商手册/限位与速度说明、独立急停说明、现场安全工作空间测量值、夹爪可用范围测量工具与记录表；不引用本仓库默认示例数值作为安全限值。
- [ ] **串口独占**：确认没有其他控制/诊断进程占用 `/dev/mycobot`（只读查询前可用 `lsof /dev/mycobot` 或检查进程；不要启动厂商 `app_jetcobot.py`/厂商 `joystick.py` 等启动即自动运动的代码）；程序使用单实例文件锁 `/tmp/nosd_real_robot/robot_serial.lock`，锁冲突会拒绝启动。
- [ ] **错误码只读确认**：`robot-state` 只读检查 `error_code == 0`、`read_next_error` 无异常（如查询）、`power_on == 1`、`controller_connected == 1`、`is_moving == false`、`is_paused == false`；当前初始关节角/编码器/夹爪值记录在案。

```bash
cd /home/jetson/RIDE-VLA   # 或你的仓库目录
export PYTHONPATH=.
python3 -m real_robot robot-state --config configs/real_robot/jetcobot.yaml --samples 3 --interval 0.2
```

## 1. 本地验证配置准备（不入库）

1. 复制默认配置为 git-ignored 本地文件：`cp configs/real_robot/jetcobot.yaml configs/real_robot/jetcobot.local.yaml`（`configs/real_robot/.gitignore` 已忽略 `*.local.yaml`；**不得提交机器特定配置或 SSH/GitHub 凭据**）。
2. 由现场安全负责人依据**厂商资料 + 现场实测**填写，不得留空、不得使用 `unverified*`/`mock*` 的 `profile_id`：
   - `safety.profile_id`：本次现场验收唯一标识；`verified: true`；`verified_by`、`verified_at` 必填非空（完成本清单并签署后填写）。
   - `safety.joint_min_deg` / `joint_max_deg`：6 关节现场验证的窄安全工作范围（不是固件名义极限；必须位于只读固件限位 getter 返回范围内，否则控制后端启动会拒绝并关闭串口）。
   - `safety.workspace_min_mm` / `workspace_max_mm`：现场实测安全工作空间（6 值均必填；可选 orientation 范围若填写需成对且 min ≤ max）。
   - `safety.max_joint_step_deg` / `max_gripper_step`：根据现场低速小步进验证结果填正值；`gripper_min`/`gripper_max` 满足 `0 <= min < max <= 100`，由夹爪标定实测确定；`allowed_error_codes` 必须仅 `[0]`（禁止把 2 加入白名单）；`require_power_on: true`、`require_controller_connected: true`；`max_state_age_s`、`max_command_rate_hz` 根据实测周期/延迟确定。
   - `robot.speed`、`robot.gripper_speed`（1–100，命令速度，不是安全范围证明）：按厂商资料/现场低速验证选择并记录；`robot.allow_hardware_writes: true` 仅在本 git-ignored 本地配置、且本清单签署并获单独授权后设置。
   - `teleop.gripper_open_value`、`gripper_close_value`、`gripper_step`、步长范围与 `joystick.*` 映射：按现场标定/物理按键确认结果填写；本地配置应留存副本与 SHA-256/`config_version` 记录（原始数据/本地配置不入库）。
3. **默认配置保留 dry-run**：未获授权前只使用仓库默认 `jetcobot.yaml`；`load_config` 会拒绝不完整/危险 verified profile（缺 verified_by/at、缺限位/工作空间、白名单非 `[0]`、禁用电源/连接检查等）。

## 2. 运动前 dry-run 与物理映射确认（不写硬件）

- [ ] `joystick-probe --config ... --seconds 3 --print-events` 确认手柄设备存在、轴/按键初始状态正常；逐项由现场人员操作并核对物理输入 → 原始轴/按键编号。
- [ ] 使用默认配置（或未开启写入的本地配置）启动 `teleop`，保持 **物理急停可触及、无人进入运动范围**：
  - [ ] 启动后机械臂**不自动运动**；按 SELECT 只重置候选预览，**不产生自动归位/初始化运动**（查看终端状态候选动作与日志，无硬件写入）。
  - [ ] 分别按住 L2（deadman）并小幅推左摇杆、十字键、右摇杆、按 B/X：确认候选动作只改变对应关节且方向符合配置符号（`configs/real_robot/jetcobot.yaml` 默认映射见 `teleop_guide.md`）；松开 L2 后候选预览回到当前实测状态且无新动作请求。
  - [ ] 确认 A/Y 增量夹爪、R1/R2 预置、L1/左摇杆按下步长边沿调节、START 录制切换（独立 teleop 模式）行为；若无线/按键不符，先记录并修改本地配置/映射，不要在真实运动中盲试。
  - [ ] 确认 `teleop` 输出模式为 `Dry-run teleop started (writes disabled)`（或本地未授权时 `dry_run=True`、`allow_write=False`）。
- [ ] 记录串口无其他控制进程；记录 `joystick-probe` 与 dry-run 日志到本地 `runs/real_robot/phase6_onsite/`（**不入库原始数据**）。

## 3. 现场真实控制验证（须有第 0 节单独授权并签署）

**通用停止判据**：任何非预期运动、方向错误、幅度/速度超预期、异响/碰撞风险、物体滑落/夹伤风险、错误码非 0、电源/控制器异常、状态陈旧/读取失败、下发失败/部分下发、手柄断连、软件停止行为与预期不符、物理急停失效 → 立即使用独立物理急停/断电，停止本项及后续测试；不自动清错、不自动恢复、不绕过保护；保留日志并重新评估。每项开始前确认前一项通过且有监督者在场。

本阶段建议先完成以下验证项并逐项记录结果；**所有真实动作必须使用本地 verified+allow_hardware_writes 配置并走 `teleop` + `RobotInterface`/安全层，不允许任何绕过脚本直接调用 SDK**。

### 3.1 低速、小幅度关节控制验证

- [ ] 在本地配置把 `robot.speed`、`teleop.step_default_deg`/范围设为现场安全负责人确认的低速小步进值；确认 `safety.max_joint_step_deg` 与预览/实际一致；从当前安全姿态开始，保持物理急停可触及。
- [ ] 操作者按住 L2 + 单个摇杆/按键做一次最小单关节步进（每次只发一个小目标，松开 L2 即停新请求）；观察机械臂只做小幅、平稳、单一动作，无自动 home/初始位姿运动。
- [ ] 记录动作前后只读关节角、夹爪值、错误码、`dispatched_action`/`feedback_state`/`dispatch_trace`；确认动作请求/下发/反馈完整写入 episode 日志。
- [ ] 停止：松开 L2 确认后续无新动作请求（机械臂完成最后小步进后停止）；按 `x`（或经确认的软件安全停止流程）验证停止已锁存、后续动作请求被拒、无自动恢复；记录后端 `stop` trace 与时间。**软件停止不能替代物理急停。**

### 3.2 关节方向与真实反馈验证（J1–J6 逐项）

- [ ] 对每个关节 J1..J6，在低速度、小步长下单独给出一个安全方向的小目标，记录：配置映射/符号、控制台候选方向、`dispatched_action`、动作前后真实 `get_angles()` 变化方向与幅度、是否与指令一致；逐项填写下表：
  
| 关节 | 控制输入（轴/键/方向） | 配置 sign/方向 | 实测角度前→后（°） | 方向一致? | 误差/备注 |
|---|---|---|---|---|---|
| J1 | | | | | |
| J2 | | | | | |
| J3 | | | | | |
| J4 | | | | | |
| J5 | | | | | |
| J6 | | | | | |

- [ ] 若任一关节方向/反馈与配置不符，立即停止并保持只读，修正本地映射/配置后重新 dry-run 确认；不得在真实运动中用猜测符号继续。

### 3.3 夹爪开合方向及可用范围标定

- [ ] 夹爪运动前确认夹爪周围无人手/物体阻挡，先做最小 `gripper_step` 增量开/合；记录 A/Y（或 R1/R2 预置）指令值、`set_gripper_value` 下发整数目标、`get_gripper_value()` 反馈与肉眼开/合方向；确认打开/闭合方向与配置一致。
- [ ] 在安全范围内缓慢确认夹爪可达到的**实际可用最小/最大指令值**（不碰撞、不硬顶机械限位、不夹伤）；记录实测值，现场负责人据此填写本地配置 `safety.gripper_min`/`gripper_max`、`teleop.gripper_open_value`/`gripper_close_value`/`gripper_step`、`safety.max_gripper_step`（不得直接照搬 0/100 名义值）。
- [ ] 验证夹爪预置 R1/R2 不超出标定范围、单步增量拒绝越界/超步长（在安全条件下可测试越界请求被 `SafetyValidator` 拒绝且未下发；否则记日志离线核对）。记录结果。

### 3.4 实际控制周期与通信延迟测量

- [ ] 在受控低速小幅度/安全姿态下录制一段最短真实 teleop episode（任务字段可暂用验证任务，但记录用途为 timing；不要把它当正式示范），保存 episode 目录；确认无 `safety_stop`/`state_read_error` 等异常事件。
- [ ] 运行只读离线汇总脚本并保存 JSON 到本地验收记录：

```bash
python3 scripts/real_robot/summarize_control_timing.py data/real_robot/episodes/<episode_id> \
  --json-out runs/real_robot/phase6_onsite/control_timing.json
```

- [ ] 记录并填写实际测量（不要填写猜测值）：状态读取延迟（median/p95/max ms）、实际状态/动作循环 Hz、`send_angles` 与 `set_gripper_value` 调用耗时、请求→下发完成、下发→反馈状态延迟、所有停止事件后端 stop 调用耗时。
- [ ] 根据实测结果确认/调整本地配置 `safety.max_command_rate_hz`（不高于可稳定达到的控制频率）、`safety.max_state_age_s`（覆盖实测状态延迟与调度抖动）、`robot.status_cache_ttl_s`（明确其只影响状态缓存字段，角度/夹爪/错误码每次读取）；重跑一次短验证确认无误拒/无通信超时。明确：这些是主机/SDK 调用返回时序，**不是硬件曝光时间或执行器到位时间**。

### 3.5 停止、手柄失联及通信异常保护验证

- [ ] **软件安全停止**：在低速小步进或静止安全姿态下按 `x`（或可选本地绑定 `abort_button`），确认：锁存 `fault_latched`；真实写入模式调用 `MyCobot.stop()` 并在 `safety_stop`/`events.jsonl` 记录 trace；后续动作与新的录制被拒；不会自动恢复运动；若正在录制该 episode 自动 `aborted` 且不能标记成功；记录实际停止现象（减速/停止时间仅记实测，不假设为急停）。
- [ ] **物理急停**：按第 0 节验证并记录独立硬件急停有效；若急停后出现非零错误码，按厂商流程人工处理并记录，不自动清错。
- [ ] **手柄失联**：在监督者确认的低速小幅度或安全姿态下实际操作手柄断开（如拔下 USB 手柄；Linux 输入设备读取错误会被判定断连）或按现场等效安全失联演练：确认 runtime 在本地锁存 `joystick_disconnected`、调用后端 stop、自动中止录制、后续无新动作、重启/重插不会自动恢复；记录事件与时间。如实际无法安全触发失联，明确记录未验证项并**不得进入正式示范采集**。
- [ ] **通信异常保护**：在监督者确认的安全姿态/条件（优先静止安全姿态或低速小幅度，物理急停就绪）下按现场 SOP 断开或干扰 Jetson 与机械臂通信链路（如安全可行）；确认状态读取失败/下发失败会被本地检测并锁存停止、记录 `state_read_error`/`dispatch_failed`/`safety_stop`、中止录制、无自动清错/重试恢复。**不要为测试故意制造夹伤/碰撞风险**；如现场条件无法安全执行真实串口异常注入，记录“现场通信异常未验证”，并用现有离线故障测试（`state_read_error`、部分下发、反馈失败、disconnect）作为开发证据，但不得宣称真机保护已验证；在补齐前不进入真实示范采集。
- [ ] 任何一项失败：停止测试，记录原始日志与现象，保留本地配置/改动审计；修复后重新从 dry-run/相关项目开始验证。

## 4. 现场验收签署（示例模板；未签署前真实写入保持关闭）

| 项目 | 记录 |
|---|---|
| 日期/时间（含时区） | |
| 地点 / 设备（JetCobot / 固件版本 / 串口路径） | |
| 现场负责人 / 操作者 / 监督者 | |
| 本轮单独运动授权范围（关节/速度/幅度/时间）与授权记录 | |
| 此前清错记录引用（非运动授权） | |
| 独立物理急停验证结果（方法/时间/触发后错误码处理） | |
| 本地配置路径与 SHA-256 / `config_version`（不入库） | |
| 已验证安全参数（关节限位、工作空间、步长/速度、夹爪范围、`max_state_age_s`、`max_command_rate_hz`、`status_cache_ttl_s`） | |
| 3.1 低速小幅度结果 / 3.2 六关节方向反馈表 / 3.3 夹爪方向与范围标定 | |
| 3.4 实测时序摘要位置（`control_timing.json` 路径与关键值） | |
| 3.5 软件停止 / 物理急停 / 手柄失联 / 通信异常结果（逐项） | |
| 是否通过真实控制验收（通过 / 不通过 / 仅部分） | |
| 未解决项与后续限制 | |
| 现场负责人签字 / 操作者签字 / 日期 | |

## 5. 通过后的下一步（仍需分别满足）

1. 完成 Windows 物理设备环境下的真实三相机部署与验收：外部两台 USB 相机身份绑定、三路真实画面预览、TimeSync、连续采集、光学同步标记验证与统一 UI 检查（本仓库当前环境无 Windows 物理相机/GUI，**该项无法在此替代验收**）。
2. 仅在真实控制验收、三相机部署与同步验收均通过后，按 `pilot_pick_place_manual.md` 完成 `pick_place_red_block` / `Pick up the red block and place it in the tray.` 的 5 条真实专家示范采集；自动合并、质量检查、正式转换与回放；原始大规模数据与本地配置不入库。
3. 所有异常 episode 仅作故障分析，不可用于正式训练。
