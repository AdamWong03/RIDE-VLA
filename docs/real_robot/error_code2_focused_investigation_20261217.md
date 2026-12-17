# JetCobot `error_information = 2` 专项排查报告

时间：2026-12-17 01:18–01:27（Asia/Shanghai）  
设备：Jetson `yahboom`，Yahboom JetCobot，`/dev/mycobot -> /dev/ttyUSB1`（CH340，`1a86:7523`，1,000,000 baud），本机 `pymycobot 3.4.6`，固件 `system_version=6.5 / robot_version=101`。  
范围：**只读排查**。本轮未执行 `clear_error_information()`，未发送任何运动/夹爪/配置/限位/零点指令，未修改控制模式或保护，未开始其他模块开发。

关联证据（均已保存到本仓库）：

- 只读快照原始 JSON：`docs/real_robot/test_logs/phase6_error2_readonly_snapshot_20261217.json`
- 历史驱动日志统计：`docs/real_robot/test_logs/phase6_error2_historical_driver_log_analysis_20261217.txt`
- 进程/串口占用检查：`docs/real_robot/test_logs/phase6_error2_serial_process_check_20261217.txt`
- 可复用的只读快照脚本（仅 getter、严格白名单、无清错/运动代码）：`scripts/real_robot/error_code2_readonly_snapshot.py`

## 0. 结论摘要（按 6 项任务）

1. **历史 MoveIt/驱动日志存在 J2 超限目标记录，且与关节重排有关。** 在 52 个重排后 `Received joints: [...]` 日志、359,798 条记录中，硬件 J2 目标范围为 `-127.780° ~ +106.984°`；其中 **224 条大于厂商 JetCobot 摇杆程序的 J2 上限 `+90°`**，集中在 `2025-04-25 15:25:32.434–15:25:34.664` 的 `python3_60186_1745565909249.log`，最大 `+106.984°`（对应原始 `1.867229 rad`）。同一条日志的前一行原始数组与后一行重排后数组直接证明关节顺序被置换；`set_scene.cpp` 的 `target_joints1` 含 `+1.867204 rad = +106.9829°`（MoveIt 向量第 4 个元素）。另在 36 个更早期 `array('d', ...)` 格式日志（无法区分打印的是原始还是发送数组）中，J2 元素也有 2,063 条 `>90°`、最大 `92.105°`，仅作旁证。角度单位换算本身未发现错误：日志和 `MyCobot.send_radians()` 都是 rad→deg 正确换算，没有把角度值当弧度导致 57 倍异常的迹象。
2. **当前没有其他控制进程占用串口。** 2026-12-17 01:27:26 检查时仅残留 5 个 `static_transform_publisher` 进程（PID `3946235 / 3952147 / 3954442 / 3964534 / 3989682`，均不打开串口）；无 `move_group`、`ros2_control_node`、`rviz2`、`sync_plan`、`mycobot_receiver`、`app_jetcobot`、`joystick`、ROS 控制节点或 `real_robot jetson-service`；8766 端口未监听；扫描 `/proc/*/fd` 未发现 `/dev/mycobot` 或 `/dev/ttyUSB1` 的其他持有者。只读快照前后串口持有者均为空。
3. **当前只读状态：错误码 2 持续存在，但机械臂静止、姿态和编码器稳定、J2 角度在报告限位内。** 01:18 三轮查询均为 `error_information=2`、`read_next_error=[0,0,0,0,0,0,0]`、`is_moving=0`、`is_paused=0`、`fresh_mode=1`、六关节伺服使能均为 `1`；角度三轮均为 `[0.96, 12.21, -104.5, -13.88, 18.1, 40.86]°`，编码器三轮均为 `[2037, 1909, 859, 2206, 1842, 1583]`。只读固件限位 getter 返回 J1 `±168°`、**J2 `±135°`**、J3 `±150°`、J4 `±145°`、J5 `±165°`、J6 `±180°`。注意：这与厂商 `joystick.py` 对 J2 的 `-135° ~ +90°` 限制不一致，需与厂商确认哪个是实际机械/固件执行上限。
4. **本机 `pymycobot 3.4.6` 的 `clear_error_information()` 实际实现已核对。** 它继承自 `CommandGenerator`，仅发送 `ProtocolCode.CLEAR_ERROR_INFO (0x08)` 并等待回复；帧为 `fe fe 02 08 fa`，`has_reply=True`，主机侧没有夹带任何运动、夹爪、配置、限位或零点指令。`get_error_information()` 发送 `fe fe 02 07 fa`；源码 docstring 明确 `1~6` 为对应关节超出限位位置（故 `2` 对应第 2 关节限位异常），与用户提供的官方 SDK 文档结论一致。用户提供的官方 SDK 文档确认 `clear_error_information()` 为官方清错接口；本次未能联网打开厂商文档页面，故以已安装的 3.4.6 源码逐行核对为准，二者语义一致。清错返回值不是可靠的“成功布尔值”：通用回复解析返回列表或 `None`，必须紧接着用 `get_error_information()` 独立确认。
5. **证据支持“历史错误残留”作为首要排查假设，但尚不足以证明就是历史事件导致当前错误。** 支持点：历史日志确有 >`+90°` 的 J2 指令（且与 J2 限位异常码一致），当前机械臂静止且 J2 处于限位内，错误却持续为 2，符合“历史锁存后未清除”的可能。保留点：当前固件只读限位返回 J2 上界 `+135°`，而历史最大值 `+106.984° < +135°`；2026-12-16 当天的 MoveIt 驱动日志中 J2 指令均在 `-88.185° ~ +66.025°` 内；历史日志没有记录错误码读数，无法证明具体触发时刻或错误已锁存多久。因此可**仅在现场完成安全确认并明确授权后，做一次最小化的官方清错诊断**；清错后必须持续只读观察，若错误立即重现，则按持续性故障继续分析，不加入白名单、不重复盲清、不修改限位。
6. **清错及复查流程已写入第 6 节；2026-12-17 13:20（+08:00）现场人工确认前置条件并明确授权后，已执行恰好一次官方清错并完成 120 秒只读监测，结果见第 8 节：`error_information` 由 2 变为 0 并持续稳定 120.166 s，未重现。** 清错成功不代表获得运动授权，真实机械臂写入继续保持禁用。

## 1. 历史 MoveIt 与驱动日志排查（J2 超限、关节重排、单位换算）

### 1.1 扫描范围与数据格式

扫描 `/home/jetson/.ros/log` 下 2,670 个 `.log` 文件（其中 `move_group_*.log` 269 个，覆盖 2025-04-21 至 2026-12-16）。MoveIt `move_group` 日志本身不打印每个目标关节的数值，因此将 MoveIt 规划/执行日志与同时段的 `mycobot_receiver` 驱动日志按时间戳对齐检查。驱动日志中 `Received joints` 是传给 `MyCobot.send_radians(data_list, 80)` 的 `data_list`（现有脚本先发送后记录，记录值即发送数组）。

历史日志存在两种打印格式：

| 格式 | 文件数 | 有效记录数 | 时间范围 | 说明 |
|---|---:|---:|---|---|
| 重排后 `Received joints: [...]` | 52 | 359,798 | 2025-04-25 11:47:32 至 2026-12-16 16:05:00 | 代码先构造 `data_list` 再打印，能直接确认实际传给 `send_radians` 的 6 元数组 |
| 更早期 `Received joints: array('d', [...])` | 36 | 192,185 | 2025-04-22 20:48:01 至 2025-04-25 15:19:48 | 早期格式；缺少旧版源码，无法确认打印的是原始 `msg.position` 还是已重排数组，仅作旁证 |

### 1.2 直接确认的 J2 超限/超厂商上限记录

重排后 52 个日志文件中，按 `Received joints` 数组下标 `[1]`（发送给 `SEND_ANGLES` 的第 2 个关节，即硬件 J2）统计：

| 硬件关节（数组下标） | 全历史最小 ° | 全历史最大 ° | > 厂商 `joystick.py` 上限的条数 | < 厂商下限的条数 |
|---|---:|---:|---:|---:|
| J1 `[0]` | -164.439 | 164.439 | 0（上限 168） | 0（下限 -168） |
| **J2 `[1]`** | **-127.780** | **+106.984** | **224（上限 +90）** | **0（下限 -135）** |
| J3 `[2]` | -127.389 | +106.984 | 0（上限 150） | 0（下限 -150） |
| J4 `[3]` | -127.395 | +117.091 | 0（上限 145） | 0（下限 -145） |
| J5 `[4]` | -164.439 | +164.439 | 0（上限 165） | 0（下限 -165） |
| J6 `[5]` | -98.725 | +93.858 | 0（上限 180） | 0（下限 -180） |

（上表“厂商上下限”取自 `/home/jetson/app_jetcobot/joystick.py` `ANGLE_MIN/ANGLE_MAX`；其 J2 下限 -135°、上限 +90°。此处先按厂商应用限位统计，不代表固件 getter 返回值。）

**直接证据（2025-04-25 15:25）**：

- 日志：`/home/jetson/.ros/log/python3_60186_1745565909249.log`，首行 `Connected to MyCobot at /dev/ttyUSB0, baud: 1000000`。
- 第 4746–4750 行（时间戳 `1745565933.472–.491`，即 `2025-04-25 15:25:33.472–.491 +08:00`）：
  - 原始数组行：`******: array('d', [0.4427386720562528, 0.35698156320113567, 1.8672287358111774, -2.223353506699604, -0.4403103945126729, -0.0013100195030175674])`
  - 紧接着的重排后发送行：`Received joints: [0.4427386720562528, 1.8672287358111774, -2.223353506699604, 0.35698156320113567, -0.4403103945126729, -0.7867081829004658]`
- 第 4747 行即全历史 J2 最大发送值：`1.8672287358111774 rad = +106.9843259475°`（约 `+106.984°`）。
- 224 条 `J2 > 90°` 记录全部在该文件，时间范围 `2025-04-25 15:25:32.434–15:25:34.664`。
- 该次运行的目标来自 `/home/jetson/jetcobot_colcon_ws/src/jetcobot_moveit/src/set_scene.cpp` 第 55 行的 `target_joints1`：
  `{0.4426930220547772, -2.223432135882768, 0.3570042240467469, 1.8672042535085769, -0.4403060538701685, -0.0013658273509663124}` rad
  `= {25.364°, -127.393°, 20.455°, +106.983°, -25.228°, -0.078°}`；第 86–91 行对其调用 `setJointValueTarget`、`plan`、`execute`。同目录 `set_scene_60320_1745565926443.log` 记录了 `move_group_interface` 规划/执行成功。`target_joints1` 的 `+1.867204 rad` 与驱动日志最大原始值 `1.867229 rad` / 发送值 `+106.984°` 对应（差值来自轨迹插值）。
- 同一原始数组的前 4 个元素相对 `set_scene` 向量已发生顺序置换；驱动的 `sync_plan.py` 又对 `data_list[1..3]` 做置换并写入日志前打印。旧日志显示：`原始[2]=+1.8672 rad` 被放到发送数组下标 `[1]`（硬件 J2），`原始[3]=-2.2234 rad` 被放到发送数组下标 `[2]`（硬件 J3），`原始[1]=+0.3570 rad` 被放到下标 `[3]`（硬件 J4）。因此**本次 J2 越界不是单位换算错误，而是“目标本身超出 URDF/厂商 J2 限位 + 驱动关节顺序重排”共同把约 +107° 送给了硬件 J2**。
- 对照 URDF：`/home/jetson/jetcobot_colcon_ws/src/jetcobot_description/urdf/jetcobot.urdf` 中 `2_Joint`、`3_Joint`、`4_Joint` 的 `<limit>` 均为 `lower=-1.57, upper=1.57 rad`（±89.95°）。`target_joints1` 第 2 个元素 `-2.2234 rad` 与第 4 个元素 `+1.8672 rad` 都超出该 URDF 限位，但 MoveIt/驱动最终仍发出去了。
- MoveIt 日志自身也有边界警告记录：`move_group_10034_1746528855795.log` 第 288–291 行有 `Joint 2_Joint is constrained to be below the minimum bounds. Assuming minimum bounds instead.` 和 `Joint 4_Joint is constrained to be above the maximum bounds. Assuming maximum bounds instead.`（对应 2025-05-06 19:06–19:07 时段）；全日志中 J2 约束警告共 1 个文件 2 行，J4 也是 1 个文件 2 行。该次 2025-05-06 驱动实际发送值未再超过 ±90°（被裁剪/规划器限制），但说明历史上确实存在推给规划器的越界目标。

### 1.3 早期 `array('d', ...)` 格式日志（旁证，不单独定论）

- 36 个早期文件、192,185 条记录中，第 2 元素（若按原始 6 元数组理解）最大 `92.1048°`、最小 `-107.7394°`；其中 2,063 条 `>90°`，位于 `python3_8533_1745403646767.log`，时间 `2025-04-23 18:21:47.198–18:22:07.818`，峰值记录原始数组 `[0.9713, 1.6075, -1.9033, 0.5830, 2.6511, 1.1614]`（第 2 元素 `1.607531 rad = 92.105°`）。
- 由于该早期格式无法判断打印的是 `msg.position` 还是发送前的重排数组，且旧版源码缺失，**这 2,063 条不计入“已确认发送”的 224 条**，只作为“早期开发阶段也存在第 2 元素超过 90° 目标”的旁证。

### 1.4 关节重排与版本变化

- 当前源码 `/home/jetson/jetcobot_colcon_ws/src/jetcobot_driver/jetcobot_driver/sync_plan.py` 第 25–35、48–49 行：读取 `msg.position` 后，把 `data_list[3]` 放入下标 1、`data_list[1]` 放入下标 2、`data_list[2]` 放入下标 3，再对 `data_list[5]` 减去 `0.3490658503988659 rad`（20°，J6 偏置），最后 `send_radians(data_list, 80)`。
- 2025-05-06 17:51 的构建副本 `build/jetcobot_driver/.../sync_plan.py` 也是同样的重排，但 J6 偏置为 `-0.7853981633974483 rad`（45°）。2026-12-16 15:43 的当前源文件又加入了 0.12 s/0.003 rad 节流补丁并改为 20° 偏置；日志中 2025-04-25 原始数组置换方式也与当前源码不完全相同。**结论：历史驱动代码多次改动，重排和偏置存在版本差异；但 2025-04-25 日志中“实际传给 `send_radians` 的数组下标 `[1]` = +1.8672 rad”是日志直接证据，不依赖当前源码版本。**
- 单位换算核对：`/home/jetson/.../pymycobot/mycobot.py` 的 `send_radians()` 逐个执行 `radian * 180 / math.pi`，再经 `_angle2int()` 转协议需要的百分之一度（`int(angle*100)`），算法正确；历史日志值量级在约 `±2.9 rad` 内，未出现度数直接乘 180/π 的 57 倍异常，也未出现把弧度数当度数发送的异常。`sync_plan_nx.py` 虽然也是 `math.degrees()` 后 `send_angles()`，但本次扫描日志中未见其节点 `control_sync_plan` 的运行记录。
- 当前驱动的重排仍把多个关节映射到不同硬件下标；未来任何运动授权前必须先确认厂商关节顺序定义与驱动重排一致，不能把当前 `sync_plan.py` 当作已验证的真机安全映射。

### 1.5 2026-12-16 当天的两次 MoveIt 运行（与当前错误的关系）

- 两个驱动日志均连接 `/dev/mycobot`：
  - `python3_3966726_1797406540309.log`：14,666 条 `Received joints`，`2026-12-16 15:35:43.035–15:38:09.683`；各硬件关节范围：J1 `[0°, +140.517°]`、J2 `[0°, +66.025°]`、J3 `[-75.885°, 0°]`、J4 `[0°, +9.986°]`、J5 `[-140.487°, 0°]`、J6 `[-45.185°, -45°]`。
  - `python3_3989933_1797407058013.log`：1,094 条 `Received joints`（节流后），`2026-12-16 15:44:19.008–16:05:00.608`；各关节范围：J1 `[-22.937°, +111.173°]`、J2 `[-88.185°, +54.100°]`、J3 `[-89.953°, +89.536°]`、J4 `[-86.886°, +77.624°]`、J5 `[-109.052°, +61.610°]`、J6 `[-40.335°, +69.779°]`。
- 两次日志共 15,760 条记录，**所有 6 个硬件关节指令均在厂商 `joystick.py` 的 `ANGLE_MIN/ANGLE_MAX` 内**（J2 合计范围 `-88.185° ~ +66.025°`，未超过 ±90°/±135°）。因此 2026-12-16 当天日志本身没有显示新的 J2 超限指令。
- 两次运行的 `ros2_control_node` 日志（如 `ros2_control_node_3989690_1797407055120.log` 第 2–9 行）显示加载的是 `FakeSystem`（URDF xacro 配置 `mock_components/GenericSystem` 模拟硬件），不是真机位置反馈。MoveIt/控制器报告的 `Goal reached, success!` 和 `SUCCEEDED` 只能说明模拟轨迹执行完成；真机位置是否跟随、当时是否已有错误码，日志中无记录。`move_group_3989686_1797407055178.log` 最后一次轨迹执行结束于 `16:05:00.6` 左右，`16:30:27` 收到 SIGINT 退出；驱动最后一条 `Received joints` 同样是 `16:05:00.608`。
- 2025-05-06 的 `ros2_control_node_53168_1745562827726.log` 同样显示 `FakeSystem`，说明历史 MoveIt 执行也依赖驱动转发状态，而非读取真机角度反馈；因此 MoveIt 的成功日志不能证明真机实际达到目标姿态。

## 2. 串口与其他控制进程占用检查

检查时间：`2026-12-17 01:27:26 +08:00`（`phase6_error2_serial_process_check_20261217.txt`），以及 01:18 只读快照前后：

- 设备：`/dev/mycobot -> /dev/ttyUSB1`；udev `ID_VENDOR_ID=1a86`、`ID_MODEL_ID=7523`（CH340），`ID_PATH=platform-3610000.usb-usb-0:2.1:1.0`。
- 进程列表仅有 5 个孤儿/残留 TF 发布节点：
  - PID 3946235（Dec 16 15:28:21 启动）
  - PID 3952147（15:30:26）
  - PID 3954442（15:31:13）
  - PID 3964534（15:34:54）
  - PID 3989682（15:44:14）
  均为 `/opt/ros/humble/lib/tf2_ros/static_transform_publisher --frame-id world --child-frame-id base_link ...`，不带串口文件描述符，不属于运动控制/串口读写。
- 按控制进程名检查无结果：无 `move_group`、`ros2_control_node`、`rviz2`、`sync_plan`、`mycobot_receiver`、`app_jetcobot`、`joystick`、`real_robot jetson-service`；8766 端口无监听。
- 遍历可读的 `/proc/[0-9]*/fd/*` 链接，未发现任何进程持有 `/dev/ttyUSB1` 或 `/dev/mycobot`；只读快照开始前后 `serial_holders_before=[]`、`serial_holders_after=[]`。
- 只读快照在 01:18:05.106–01:18:12.271 独占打开 `/dev/mycobot`，结束后已关闭串口；脚本发送的 65 帧中出现的命令字节集合与允许的查询命令完全一致，`non_query_cmd_bytes=[]`，`clear_error_information_called=false`、`motion_or_config_setter_called=false`。
- 本轮未停止、重启或修改上述任何残留 TF 进程，也未启动 Jetson 分布式服务或 Windows 服务。

## 3. 当前只读硬件状态（3 轮连续采样）

来源：`phase6_error2_readonly_snapshot_20261217.json`，Jetson 本地 `pymycobot 3.4.6`，`/dev/mycobot`，1,000,000 baud，串口超时 0.5 s。三轮采样时间分别为 `01:18:07.436`、`01:18:09.716`、`01:18:11.994 +08:00`，间隔约 2.3 s；三轮结果完全一致。

### 3.1 设备与状态

| 查询 | 结果 | 说明 |
|---|---|---|
| `get_robot_version()` | `101` | robot_version |
| `get_system_version()` | `6.5` | 固件/系统版本 |
| `get_basic_version()` | `None` | 未取得有效回复（不影响本次判断，未解释为成功/失败） |
| `get_robot_id()` | `0` | |
| `is_power_on()` | `1` | 已上电通信 |
| `is_controller_connected()` | `1` | 控制器连接 |
| `get_fresh_mode()` | `1` | 插补/刷新模式 |
| `is_moving()` | `0` | 三轮均 0 |
| `is_paused()` | `0` | 三轮均 0 |
| `get_error_information()` | **`2`** | 三轮均 2；发送帧 `fe fe 02 07 fa` |
| `read_next_error()` | `[0, 0, 0, 0, 0, 0, 0]` | 三轮均全 0；其 JetCobot 适用性仍按 pymycobot 文档保留 |
| `get_gripper_value()` | `98` | 夹爪读数，未写夹爪 |
| `get_angles_coords()` | `[0.96, 12.21, -104.5, -13.88, 18.1, 40.86, 130.7, -47.3, 170.5, 156.02, 2.49, -133.02]` | 前 6 为关节角 °，后 6 为 pymycobot 返回的坐标/姿态原值 |

### 3.2 关节角度、编码器、限位与伺服使能

| 关节 | 角度 °（3 轮均相同） | 编码器 `get_encoders` / 单关节 `get_encoder`（3 轮均相同） | 固件 `get_joint_min_angle` ~ `get_joint_max_angle` ° | `is_servo_enable` | 厂商 `joystick.py` 限位 ° |
|---|---:|---:|---:|---:|---:|
| J1 | 0.96 | 2037 | -168 ~ +168 | 1 | -168 ~ +168 |
| **J2** | **12.21** | **1909** | **-135 ~ +135** | **1** | **-135 ~ +90** |
| J3 | -104.5 | 859 | -150 ~ +150 | 1 | -150 ~ +150 |
| J4 | -13.88 | 2206 | -145 ~ +145 | 1 | -145 ~ +145 |
| J5 | 18.1 | 1842 | -165 ~ +165 | 1 | -165 ~ +165 |
| J6 | 40.86 | 1583 | -180 ~ +180 | 1 | -180 ~ +180 |
| 全部 | — | — | — | `is_all_servo_enable=1` | — |

- 当前 J2 角度 `+12.21°`、编码器 `1909`、三轮无变化，`is_moving=0`，不在当前固件 getter 报告的限位边界上，但 `error_information` 仍持续为 2。
- **J2 限位不一致必须保留为未决事实**：固件只读 getter 返回 `±135°`，pymycobot 自带的 `robot_limit.json`（`MyCobot` 条目）也是 `angles_min/max = [-135, +135]`；但 JetCobot 厂商 `app_jetcobot/joystick.py` 第 44–45 行将 J2 限制为 `-135° ~ +90°`，URDF 又把 `2_Joint/3_Joint/4_Joint` 都写为 `±1.57 rad`。三者不一致，且 `joystick.py` 的 +90° 上限与 J2 历史超限记录（+106.98°）恰好吻合，提示实际可允许上限可能不是 getter 报的 +135°；但没有厂商书面确认前不能擅自采信或修改限位。
- 4 项“伺服状态”扩展查询的原始值（未用于安全结论）：
  - `get_servo_status()` = `[0, 0, 0]`（只有 3 个值；pymycobot 文档注明该方法仅面向 myCobot 320，不适用于 6 关节 JetCobot 的逐关节状态判定）
  - `get_servo_temps()` = `[9000, 10540, 12324]`（数值非合理温度量纲，不采信）
  - `get_servo_voltages()` = `[3135.3, 3105.2, 1902.1]`（仅 3 值，pymycobot 该类方法同样标注仅适用于 mycobot 320，不据此做电气判断）
  - `get_servo_currents()` = `None`
  - 因而本轮能确认的 JetCobot 伺服状态是：`is_all_servo_enable=1` 且 `is_servo_enable(1..6)` 全部为 1；其余厂商未确认字段不做解释。

## 4. `pymycobot 3.4.6` 中 `clear_error_information()` 与官方文档核对

### 4.1 本机实现

安装路径：`/usr/local/lib/python3.10/dist-packages/pymycobot-3.4.6-py3.10.egg/pymycobot/`  
包元数据：`Name: pymycobot`，`Version: 3.4.6`，`Home-page: https://github.com/elephantrobotics/pymycobot`。

- `common.py`：`ProtocolCode.GET_ERROR_INFO = 0x07`，`ProtocolCode.CLEAR_ERROR_INFO = 0x08`。
- `generate.py` `get_error_information()`（第 1069–1079 行）文档：`0` 无错误；**`1 ~ 6`：对应关节超出限位位置**；`16 ~ 19`：碰撞保护；`32`：运动学逆解无解；`33 ~ 34`：线性运动无相邻解。`2` 对应第 2 关节限位异常，与用户提供的官方 SDK 确认一致。
- `generate.py` `clear_error_information()`（第 1081–1083 行）完整实现只有：
  ```python
  def clear_error_information(self):
      """Clear robot error message"""
      return self._mesg(ProtocolCode.CLEAR_ERROR_INFO, has_reply=True)
  ```
- 帧构造（`common.py` `DataProcessor._mesg`）：无参数命令 `command_data=[]`，`LEN = len([]) + 2 = 2`，生成 `[0xFE, 0xFE, 0x02, 0x08, 0xFA]`，即 **`fe fe 02 08 fa`**；`has_reply=True`。
- 主机侧行为（`mycobot.py` `_mesg/_res`、`common.py` `write/read`）：`write` 先 `reset_input_buffer()`，写入帧并 `flush()`；`read(genre)` 在最长 0.1 s 的等待窗口内按帧头 `0xFE 0xFE` + 命令字节 `0x08` 解析回复。`CLEAR_ERROR_INFO` 没有出现在 `MyCobot._res` 的单值特殊分支中，因此按通用分支返回解析后的列表（无有效回复/超时返回 `None`）；**不要以 `clear_error_information()` 返回非 `None` 作为“已清除”依据，必须随后调用 `get_error_information()` 验证是否变为 0。**
- 主机侧没有夹带运动、夹爪、配置、使能/释放、归零、限位修改或持续轮询指令；它只发送这一个清错帧并读取一次回复。固件侧具体清除哪些锁存标志、是否要求上电/静止，主机源码不提供保证，故现场必须在安全条件下执行并立即复读验证。
- 更正旧报告的一处细节：`common.py` 的 `_decode_int8` 使用 `struct.unpack("B", ...)`（无符号 0–255），不是有符号 int8；当前值 `2` 仍是无符号单字节 2。`get_error_information()` 的响应长度解析与 `read_next_error` 的 7 字节解析见 `common.py` `_process_received`。

### 4.2 官方文档核对结论

- 用户提供的官方 SDK 文档已确认：`get_error_information()` 返回 `2` 代表“第二关节限位异常”；官方提供 `clear_error_information()` 清除错误信息。
- 本次在本机 `pymycobot 3.4.6` 源码中核对到同名方法、命令码 `0x08`、无参数帧与 docstring 的 `1~6` 关节超限语义，和上述官方结论一致。由于本会话的在线搜索工具不可用，未能额外打开厂商网页存档；因此对外引用官方文档时使用用户提供的 SDK 文档结论，不虚构网页内容。

## 5. 证据评估：是否支持“历史错误残留”

### 5.1 支持点

1. 历史重排后发送日志中存在足量的 J2 超上限目标：**224 条 `> +90°`，最大 `+106.984°`**；产生原因是 `set_scene.cpp` 的越界目标（`target_joints1`）与 `sync_plan.py` 关节重排共同把 `+1.8672 rad` 放到硬件 J2，而不是单位换算错误。
2. 当前只读状态显示 J2 在当前固件 getter 限位内（`+12.21° ∈ [-135°, +135°]`）、编码器三轮不变、`is_moving=0`、`is_paused=0`，但 `error_information` 连续三轮（且与 2026-12-16 20:18 旧快照角度相同）均为 `2`。这符合“历史上触发过 J2 限位错误并保持锁存”的表现。
3. 当前没有其他控制进程或串口占用者，错误不是当前并发控制指令正在持续下发的可见现象。

### 5.2 保留与不确定点（不能把假设写成已证实）

1. **限位数值矛盾**：固件 `get_joint_max_angle(2)` 当前返回 `+135°`，而历史发送峰值 `+106.984° < +135°`；只有在实际机械/J2 固件执行上限为厂商 `joystick.py` 的 `+90°`（或 `get_joint_max_angle` 返回的是非执行上限/默认值）时，这条历史记录才能直接解释 J2 限位异常。需厂商确认 `+90°` 与 `+135°` 的差异。
2. 36 个更早期 `array('d', ...)` 日志中第 2 元素也有 2,063 条 `>90°`（最大 `92.105°`），但不能确认其打印的是发送数组，不能计入已确认发送值。
3. 2025-04-25 的历史运行和 2026-12-16 当天 15:35–16:05 的运行均未记录 `get_error_information()`；没有“错误最初出现时刻”的历史错误码日志，所以无法证明错误是在 2025-04-25 那次触发，也无法证明中途没有被清除过后再次触发。
4. 2026-12-16 当天两次 MoveIt 驱动日志的 J2 指令范围只有 `-88.185° ~ +66.025°`，均在厂商限位内；如果错误在当天 15:35 前已锁存，驱动日志不会显示它；如果错误是当天新产生的，则当天日志中没有 J2 超限证据（MoveIt 使用 `FakeSystem`，也不能证明真机实际位置）。
5. 清错后若错误立即重新出现，说明不是单纯历史残留，必须继续排查 J2 伺服/编码器/机械限位/固件限位配置或线路问题；**不能将 2 加入白名单、不能改限位、不能反复盲清或绕过安全层。**

### 5.3 当前判断

证据足以支持将“历史错误锁存”列为**首要可检验假设**，值得在现场授权下做一次官方清错诊断；但不构成“已确诊历史残留”。因此本节仅提供清错流程，当前不自动执行清错，也不恢复任何运动授权。

## 6. 最小化现场清错与复查流程（仅在现场确认并明确授权后执行）

> 当前状态：**未执行清错，等待现场确认与明确授权**。下面的第 2 步是唯一会产生状态变化的命令；第 1、3 步均为只读查询。执行前后都必须保持真实机械臂运动写入禁用（`allow_hardware_writes=false`、`safety.verified=false`，不绕过现有安全层）；清错成功不等于获得运动授权。

### 6.1 现场安全前置确认（必须逐项由现场负责人确认）

- [ ] 现场负责人确认机械臂物理上静止、支撑可靠、不会因释放/重力移动；工作区内无人员或障碍物，安全距离足够。
- [ ] 独立物理急停可随时按下，操作人员站在可安全操作急停的位置；已知当前供电和伺服状态（当前只读为 `power_on=1`、`all_servo_enable=1`、`is_moving=0`、`is_paused=0`）。
- [ ] 确认无待执行运动指令：所有 MoveIt/ROS 控制、厂商 `app_jetcobot`/摇杆、遥操作、分布式 `real_robot` 服务、Windows 侧客户端及其他脚本均未运行或已停止；不要与其他串口程序并发。
- [ ] 确认仅执行“官方 `clear_error_information()` + 只读复读观察”，不发送任何 `send_angles/send_radians/send_coord*/set_*/release_servo/focus_servo/set_fresh_mode/zero/calibration` 等命令，不修改关节限位、不重新标定零位、不改变控制模式。
- [ ] 现场负责人**明确授权**本轮清错（记录授权人、时间、授权范围仅限清错和只读复查）；若未获得明确授权，停止在本节之前，不做第 2 步。
- [ ] 确认 `/dev/mycobot -> /dev/ttyUSB1` 当前无其他进程占用：可用 `python3 - <<'PY'` 只读扫描 `/proc/*/fd`，或运行仓库只读脚本 `scripts/real_robot/error_code2_readonly_snapshot.py --polls 3 --interval 2 --out /tmp/error2_pre_clear.json`；确认输出 `serial_holders_before=[]`、`error_information=2`、`is_moving=0`、`is_paused=0`、`non_query_cmd_bytes=[]`（脚本本身不发清错帧）。

### 6.2 第 1 步：清错前只读快照

在 Jetson 上单进程执行（可复制仓库脚本或直接使用只读 getter）：

```bash
python3 scripts/real_robot/error_code2_readonly_snapshot.py \
  --polls 3 --interval 2 --out /tmp/error2_pre_clear.json
```

确认并记录：`error_information=2`、`is_moving=0`、`is_paused=0`、`is_all_servo_enable=1`、当前角度/编码器与现场姿态一致、无串口其他持有者。

### 6.3 第 2 步：仅在现场明确授权后执行官方清错（仅此一步写状态）

以下脚本只调用官方 `clear_error_information()`（帧 `fe fe 02 08 fa`），并在发送前做只读前置检查；**不要**把其他命令加入本段：

```bash
python3 - <<'PY'
from pymycobot.mycobot import MyCobot

mc = MyCobot('/dev/mycobot', 1000000, timeout=0.5)
try:
    pre_err = mc.get_error_information()
    pre_angles = mc.get_angles()
    pre_moving = mc.is_moving()
    pre_paused = mc.is_paused()
    print('pre:', pre_err, pre_angles, 'moving=', pre_moving, 'paused=', pre_paused)
    if pre_err != 2 or pre_moving != 0 or pre_paused != 0:
        raise SystemExit('ABORT: 前置检查未满足，不发送清错命令')
    # 仅在现场负责人明确授权后运行到此行
    print('clear_return:', mc.clear_error_information())
    print('post_immediate_error:', mc.get_error_information())
finally:
    mc._serial_port.close()
PY
```

- 如果清错返回 `None`、超时，或紧接的 `post_immediate_error` 仍为 `2`：**停止，不重复盲清**，保存上面输出并继续按第 5 节的持续故障路径分析/联系厂商。
- 如果 `post_immediate_error` 变为 `0`：立即进入第 3 步连续只读观察；仍然禁止发送运动指令。

### 6.4 第 3 步：清错后持续只读读取错误码和关节状态

在第 2 步单进程退出并释放串口后，运行只读轮询（不包含任何写命令；建议至少连续 60–120 秒，机械臂保持静止）：

```bash
python3 - <<'PY'
import json, time
from datetime import datetime, timezone
from pymycobot.mycobot import MyCobot

mc = MyCobot('/dev/mycobot', 1000000, timeout=0.5)
t_end = time.time() + 120  # 至少 60-120 s；可延长
try:
    while time.time() < t_end:
        sample = {
            't': datetime.now(timezone.utc).astimezone().isoformat(timespec='milliseconds'),
            'error': mc.get_error_information(),
            'next_error': mc.read_next_error(),
            'angles_deg': mc.get_angles(),
            'encoders': mc.get_encoders(),
            'is_moving': mc.is_moving(),
            'is_paused': mc.is_paused(),
            'all_servo_enable': mc.is_all_servo_enable(),
        }
        print(json.dumps(sample, ensure_ascii=False), flush=True)
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    mc._serial_port.close()
PY
```

判定规则：

| 观察结果（机械臂始终静止、无运动命令） | 处理 |
|---|---|
| `error` 连续保持 `0`，角度/编码器稳定无变化，`is_moving=0` | 记录为“历史上锁存的错误码 2 已通过官方接口清除”；保存轮询日志并更新报告。**仍不自动恢复真实运动**，后续需另行完成急停/安全包络验证和明确运动授权。 |
| `error` 先变 `0` 后立即或短时间内再次变为 `2`（即使没有运动命令） | 判定为**重新出现/持续性故障**，停止清错尝试，不重复盲清；保留轮询日志并检查 J2 伺服/编码器/机械限位/固件限位配置/接线，联系厂商，禁止把 2 加入白名单。 |
| `error` 一直为 `2`（清错未生效） | 判定清错失败或固件重新置位；停止，保存日志，继续根因分析/厂商支持，不修改限位、不重新标定、不发送运动。 |
| 角度、编码器、`moving`、`paused` 发生非预期变化 | 立即按现场急停流程处理，停止轮询，保存日志；本轮清错流程只应产生错误码变化，不应产生运动。 |

### 6.5 完成后

- 将清错前后 JSON/轮询日志保存到 `docs/real_robot/test_logs/`（本仓库）并报告实际读数；不要只凭单次返回值下结论。
- 继续保持现有安全门禁：`allow_hardware_writes=false`、`safety.verified=false`；在现场完成独立急停、工作空间、速度限制和停止行为验证并取得明确运动授权之前，不发送任何真实运动指令。清错操作本身不得被当作运动授权或安全验证。

## 7. 本轮实际执行/未执行事项

- 已执行：只读 SSH 检查历史 `/home/jetson/.ros/log`、源码/配置/厂商脚本；当前进程与 `/proc` 串口占用检查；`pymycobot 3.4.6` 单进程三轮只读采样（65 个查询帧全部审计为纯查询命令）；保存证据文件。
- **未执行**（本报告第 0–7 节对应的只读排查阶段）：`clear_error_information()`、任何运动/夹爪/配置/使能/释放/清零/限位修改/零位标定/模式修改、启动或停止既有控制服务、继续其他模块开发。等待现场负责人明确授权后才可按第 6 节执行官方清错与连续只读复查。
- **2026-12-17 13:20 授权执行阶段**：用户转达现场安全前置条件已人工确认并授权执行一次官方 `clear_error_information()`；已完成清错和 120 秒只读监测，结果见第 8 节。

## 8. 2026-12-17 授权清错执行结果（已完成）

授权来源：用户在 2026-12-17 明确表示“现场安全前置条件经人工确认后，授权执行一次 JetCobot 官方 `clear_error_information()` 操作”，并要求清错后持续 120 秒只读监测；授权仅限本次操作，不构成后续运动授权。

### 8.1 执行前复核

- 外部复核（13:18:01/13:18:33 +08:00）：`/dev/mycobot -> /dev/ttyUSB1`；`/proc/*/fd` 无串口持有者；无 `move_group`、`ros2_control_node`、`sync_plan`、`mycobot_receiver`、`app_jetcobot`、`joystick`、`rviz2`、`real_robot jetson-service` 等控制进程；8766 端口未监听；仅有不打开串口的残留 `static_transform_publisher`。
- 只读清错前快照（`phase6_error2_pre_clear_20261217.json`，13:18:12.423–13:18:16.310）：两轮采样均为 `error_information=2`、`is_moving=0`、`is_paused=0`、`is_all_servo_enable=1`，角度 `[0.96, 12.21, -104.5, -13.88, 18.1, 40.86]°`，编码器 `[2037, 1909, 859, 2206, 1842, 1583]`，`robot_version=101 / system_version=6.5`；57 个发送帧全部是只读查询命令，无清错帧。
- 清错脚本内再次门禁检查（13:20:04.989 启动；13:20:05–13:20:06.640 两次完整只读复核）：`error=2/2`、`moving=0/0`、`paused=0/0`、`power_on=1`、`controller_connected=1`、两轮角度和编码器完全一致、外部串口持有者和控制进程均为空；门禁通过后才发送清错命令。

### 8.2 清错调用

- 时间：`2026-12-17 13:20:06.641` 发起，`13:20:07.143` 完成（+08:00）。
- 只发送 1 个清除帧：`fe fe 02 08 fa`（`cmd_byte=0x08`，`CLEAR_ERROR_INFO`）；`clear_error_information()` 返回 `None`（通用回复解析未得到有效单值，属于源码允许的无返回值情形；是否成功由随后独立 getter 复读判定）。
- 未发送任何其他 `0x08` 帧（全程 `clear_frames_count=1`）。

### 8.3 清错前后状态与 120 秒时间序列

- **清错前**：`error_information=2`；角度 `[0.96, 12.21, -104.5, -13.88, 18.1, 40.86]°`；编码器 `[2037, 1909, 859, 2206, 1842, 1583]`；`is_moving=0`、`is_paused=0`。
- **清错后首个采样（`elapsed=0.0005 s`，13:20:07.143）**：`error_information=0`；角度、编码器与清错前完全一致；`is_moving=0`、`is_paused=0`。
- **连续只读监测**：`13:20:07.143 – 13:22:07.478`，实际覆盖 `120.166 s`，共 **122 个采样点**（目标间隔 1 s；相邻时间戳最大间隔 `1.0007 s`；单次 5 项查询耗时 `0.164–0.170 s`）。
- 监测字段完整时间序列见 `docs/real_robot/test_logs/phase6_error2_clear_authorized_20261217.jsonl`（逐行 JSONL）和 `...json`（含每次查询的帧级审计）。
  - `get_error_information()`：**122/122 全部为 `0`**；清错后从未出现 `2`；`unique_error_values=[0]`，`first_reappear_2_after_zero=null`。
  - `get_angles()`：全程唯一值 `[0.96, 12.21, -104.5, -13.88, 18.1, 40.86]°`（无变化）。
  - `get_encoders()`：全程唯一值 `[2037, 1909, 859, 2206, 1842, 1583]`（无变化）。
  - `is_moving()`：全程 `0`。
  - `is_paused()`：全程 `0`。
  - 查询错误数：`0`（无超时/解析异常）。

### 8.4 写入审计与结束状态

- 全程共发送 **637 帧**；除恰好 **1 帧**清错帧 `fe fe 02 08 fa` 外，其余全部为白名单只读查询命令（`0x01,0x02,0x03,0x07,0x12,0x14,0x15,0x17,0x20,0x27,0x2b,0x3d,0x51`）；`unexpected_cmd_bytes=[]`。未发送任何运动、夹爪、限位、配置、使能/释放、模式或标定命令。
- 结束时串口持有者 `[]`、其他控制进程 `[]`；监测进程已退出；串口已关闭。
- **判定**：按用户给定标准，错误码已恢复为 `0` 并连续稳定 120.166 秒，测试结束；不重复清错。该结果与“错误码 2 是可通过官方接口清除的锁存状态、且清除时机械臂无需运动”的表现一致；历史触发来源仍以第 1–5 节证据与限制为准，不能据此声称已完全证明 2025-04-25 是唯一历史触发时刻。
- **授权边界**：清错授权仅限本次操作。**不构成后续机械臂运动授权**；真实机械臂写入继续禁用（`allow_hardware_writes=false`、`safety.verified=false`），后续任何运动测试仍需另行现场安全核验与明确授权。

### 8.5 证据文件

- 清错前只读快照：`docs/real_robot/test_logs/phase6_error2_pre_clear_20261217.json`
- 清错及 120 秒监测完整结果：`docs/real_robot/test_logs/phase6_error2_clear_authorized_20261217.json`
- 完整逐采样 JSONL 时间序列/事件流：`docs/real_robot/test_logs/phase6_error2_clear_authorized_20261217.jsonl`
- 执行摘要标准输出：`docs/real_robot/test_logs/phase6_error2_clear_authorized_20261217.log`
