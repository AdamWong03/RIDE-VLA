# JetCobot 错误状态 `error_information = 2` 只读诊断报告

> **2026-12-17 专项排查及授权清错更新**：本文件保留为 2026-12-16 早期只读快照与当时待确认问题记录；官方 SDK 已确认 `2` 为第二关节限位异常、`clear_error_information()` 为官方清错接口，历史日志、当前只读状态（含编码器/固件限位/三轮复读）、pymycobot 3.4.6 实现核对及最小化现场清错复查流程见 `error_code2_focused_investigation_20261217.md`。旧文中“厂商未确认”“有符号 int8”等表述以新报告为准。2026-12-17 13:20 现场人工确认安全前置条件并明确授权后，已执行恰好一次官方 `clear_error_information()` 并完成 120.166 s 只读监测：`error_information` 由 `2` 变为 `0` 并全程保持稳定，未执行任何运动指令；清错授权仅限本次，不构成运动授权。

日期：2026-12-16（Asia/Shanghai）  
范围：仅使用 pymycobot 只读 getter、已有厂商/工程文件与历史运行日志进行诊断。**未清除错误、未修改限位/保护/模式、未发送任何运动或夹爪写入指令。**  
原始只读读数：`docs/real_robot/test_logs/phase3_error_code2_readonly.json`（由 `/tmp/errdiag_readonly.py` 在 Jetson 上直接读取 `/dev/mycobot`，1000000 baud 生成）。

## 1. 结论摘要（给现场人员/厂商支持）

- **已确认**：多轮只读查询（第二阶段约 18:40–19:xx，第三阶段 20:15 服务状态查询与 20:18 直接 getter 查询）均返回 `error_information = 2`，为**持续存在的当前报错状态**；同时 `read_next_error = [0,0,0,0,0,0,0]`、`power_on = 1`、`controller_connected = 1`、`fresh_mode = 1`、`all_servo_enable = 1`、`is_moving = 0`、`is_paused = 0`。当前姿态下 J2 读数约 `12.21°`，`error_information` 仍为 2，因此**不能仅凭“当前角度未超限”判断该错误不存在或可忽略**。
- **已确认（软件文档层面）**：pymycobot 3.4.6 源码把 `GET_ERROR_INFO (0x07)` 响应按单个 int8 解码；`generate.py` 中 `get_error_information` 文档列出：`0` 无错误，`1~6` 对应关节超出限位位置，`16~19` 碰撞保护，`32` IK 无解，`33~34` 线性运动无相邻解；项目 `docs/README` 仅列出 `0、1~6、32、33~34`。这**不是 JetCobot 固件 6.5 / robot_version 101 的官方错误码表**，不能直接当作厂商确认。
- **尚未确认（必须由厂商支持/现场确认）**：`2` 究竟是“Joint 2 超限”还是“关节限位类故障锁存/通用码”；是位掩码还是逐关节码；错误何时、由哪条历史指令触发；是否跨断电保持；厂商认可的清除/复位步骤；当前物理状态是否安全；`read_next_error` 在 JetCobot 上的具体含义。
- **当前处置**：保持真实机械臂写入禁用（`allow_hardware_writes=false`、`safety.verified=false`、dry-run/只读），**在厂商确认错误含义与清除步骤、现场完成安全核验并明确授权前，不进行任何真实运动**。详见 `onsite_checklist.md`。

## 2. 只读读数（可发给厂商）

来源：`phase3_error_code2_readonly.json`（2026-12-16 20:18 +08:00 左右，Jetson，`/dev/mycobot`）。

| 项目 | 读数 | 说明 |
|---|---|---|
| `robot_version` | `101` | `get_robot_version()` |
| `system_version` | `6.5` | `get_system_version()` |
| `robot_id` | `0` | `get_robot_id()` |
| `power_on` | `1` | `is_power_on()` |
| `controller_connected` | `1` | `is_controller_connected()` |
| `fresh_mode` | `1` | `get_fresh_mode()`；当前处于刷新/插补模式 1 |
| `paused` / `moving` | `0` / `0` | `is_paused()` / `is_moving()` |
| **`error_information`** | **`2`** | `get_error_information()`；多次查询和 Phase 2 读数一致 |
| `read_next_error` | `[0, 0, 0, 0, 0, 0, 0]` | 7 个 0；与 `error_information=2` 关系需厂商解释 |
| `all_servo_enable` | `1` | 伺服使能状态 |
| `angles_coords` | `[0.96, 12.21, -104.5, -13.88, 18.1, 40.86, 130.7, -47.3, 170.5, 156.02, 2.49, -133.02]` | 前 6 为关节角度（°），后 6 为坐标/姿态，按 pymycobot 返回原样记录 |
| `gripper_value` | `98` | 夹爪读数 |
| `servo_status` | `[0, 0, 0]` | 仅 3 个值；pymycobot 文档注明相关方法面向 myCobot 320，**不确认适用于 JetCobot** |
| `servo_temps` | `[8486, 10025, 11809]` | 数值非合理温度量纲，**不采信、不用于任何安全结论** |
| 每次只读查询耗时 | 约 28–37 ms | 单次读取，仅作通信质量参考，不等于运动控制时延 |

设备/连接事实：USB 串口为 `/dev/mycobot -> ttyUSB1`（CH340），波特率 1000000；pymycobot 3.4.6；读数时另一进程（分布式 service）已停止，串口未与其他程序并发占用。

## 3. 源码与厂商材料核查记录

### 3.1 pymycobot 3.4.6（Jetson 本地安装）

路径：`/usr/local/lib/python3.10/dist-packages/pymycobot-3.4.6-py3.10.egg/pymycobot/`

- `generate.py` 的 `get_error_information` 文档：`0` 正常；`1~6` 对应关节超限位；`16~19` 碰撞保护；`32` IK 无解；`33~34` 线性运动无相邻解。
- `protocol.py`（或常量所在文件）定义 `GET_ERROR_INFO = 0x07`。
- `common.py` 对 `ProtocolCode.GET_ERROR_INFO` 的解码为 `[self._decode_int8(valid_data[1:])]`，即单个有符号 8 位整数；**单凭一个 int8 无法区分“值 2 = 2 号关节”还是“位掩码/锁存类别”**。
- `read_next_error` 文档：返回 7 个值，`0` 无异常，`1` 通信断开，`2` 通信不稳定，`3` 伺服异常（仅供参考；JetCobot 固件是否一致未知）。
- 未找到 JetCobot 专用错误码枚举或 `error_information=2` 的官方解释文档。

### 3.2 厂商/既有工程文件（仅只读检查，不修改）

- `/home/jetson/app_jetcobot/app_jetcobot.py`：启动代码中存在 `set_fresh_mode(1)` 与 `send_angles([0, 0, 0, 0, 0, -45], 50)` 一类初始化/回位调用（说明厂商示例会在启动时主动发送目标；**本次诊断未执行该程序、未发送该指令**）。
- `/home/jetson/jetcobot_colcon_ws/src/jetcobot_driver/jetcobot_driver/sync_plan.py`：将 `/joint_states` 通过 `send_radians(data_list, 80)` 转发到真实机械臂，代码中可见最高约 8.3 Hz 的发送节拍、关节顺序重排和 J6 偏置；其默认串口 `/dev/ttyUSB0` 当前不存在。该驱动会用 MoveIt/URDF 侧目标驱动真机，**URDF/MoveIt 限位与固件限位是否一致需要厂商确认**。
- 历史 MoveIt 日志：`/home/jetson/.ros/log/move_group_*.log`（2025 年 5 月等）中可见规划失败、joint constraints、`Execution completed: ABORTED`、controller 报错等记录；这些日志未直接打印 `get_error_information`，因此**只能证明曾出现过规划/执行异常，不能证明当前 `error_information=2` 的触发原因**。

## 4. 已确认事实 vs 假设（不得混淆）

### 已确认

1. 当前 `error_information = 2` 在多次独立只读查询中一致存在；设备已上电、控制器连接、伺服使能，当前未处于 moving/paused 状态。
2. `read_next_error` 当前全 0；`get_error_information` 为单个 int8；pymycobot 3.4.6 文档对 1~6 的描述是“关节超限位”，但未给出 JetCobot 固件 6.5 / robot_version 101 的专用码表。
3. 当前读取角度在常见名义行程内（J2≈12.21°），但错误仍为 2。
4. 厂商示例/驱动存在向真机发送目标角度的路径；历史 ROS MoveIt 日志存在执行失败记录；无证据表明这些路径当前仍在运行或一定触发了本错误。
5. 现场尚未提供厂商对 `error_information=2` 的书面确认、清除步骤或安全放行签字。

### 假设（需厂商/现场验证，禁止据此运动）

1. **H1**：按 pymycobot 1~6 语义，`2` 可能表示“2 号关节超出限位位置”的锁存记录，而非当前角度越界；也可能表示通用“关节限位类故障”。
2. **H2**：错误可能是历史上位姿超限/厂商示例初始化/ROS 转发目标/手动移动/回零等任一时刻触发后锁存；现有日志不足以定位具体触发时刻和指令。
3. **H3**：错误是否在断电重启后保持、是否阻塞后续运动、是否需要厂商工具/特定序列清除，均未知。
4. **H4**：`fresh_mode=1`、`all_servo_enable=1` 在当前错误下是否代表可安全运动，未知；不能把“能读状态”当作“可安全运动”。
5. **H5**：`read_next_error` 全 0 与 `error_information=2` 并存，可能说明 `read_next_error` 不是 JetCobot 的有效错误接口，或表示另一层通信/伺服诊断，需厂商确认。
6. **H6**：若错误已被厂商清除，仍需确认当前物理姿态、零点、J2 限位和急停后再做低速小范围现场验证。

## 5. 需要厂商支持确认的最小问题清单

建议将本报告第 2 节读数与原始 JSON 一并提交厂商支持：

1. 固件 `system_version=6.5 / robot_version=101` 下，`get_error_information()` 返回值 `2` 的**官方定义**是什么？是 Joint 2 超限位、通用关节限位锁存，还是位掩码/其他故障？
2. 该错误为何在 `angles_coords[1]≈12.21°` 且 `read_next_error` 全 0 时仍存在？是否锁存？断电重启是否清除？
3. 厂商认可的**只读确认 + 安全清除/复位步骤**是什么？是否需要厂商上位机、固件命令或人工把机械臂移回安全零点？在清除前后是否允许上电/使能伺服？
4. `read_next_error()` 7 个返回值的官方定义在 JetCobot 上是否适用？
5. 当前姿态/错误状态下，能否安全执行“清除错误后仅做小角度低速真机验证”？需要哪些前置检查（物理急停、限位、电源、负载）？
6. MoveIt/URDF 关节限位、J6 偏置、`sync_plan.py` 的 `send_radians(..., 80)` 转发与固件限位是否一致？是否可能触发该错误？
7. 请提供适用于该批 JetCobot 的错误码表、推荐复位流程与保修/安全注意事项。

## 6. 现场下一步（不阻塞其余非运动开发）

- 由现场人员联系厂商/查阅随机文档，确认上述问题并记录回复；在此之前继续禁止真实运动/夹爪写入/自动初始化/清错。
- 若现场授权断电重启或使用厂商工具清错，只做厂商明确允许的步骤，并重新运行本报告第 2 节只读读数；只有 `error_information=0` 且现场确认无其他故障后，才进入 `onsite_checklist.md` 的后续门禁。
- 保持 `/tmp/nosd_real_robot_test`、`/tmp/nosd_phase3_test` 等服务不并发占用 `/dev/mycobot`；任何只读诊断前先确认没有其他进程打开串口。
