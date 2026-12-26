# 04 · 真机接入与 SDK 预案（RoboMaster S1）

> 本文是 WS6 的交付文档：把"仿真里训好的策略"安全地搬到真机的完整路线、SDK 预案对比、
> 真机参数表、逐步接入教学与回退方案。配套代码在仓库 `deploy/s1_hal/`（英文注释），
> 自检结果在 `train_runs/hal_selftest.json`。
>
> **诚实声明（先读这条）**：截至本文撰写，大疆**没有为 RoboMaster S1 公开发布外部 SDK**。
> 官方 Python SDK / 明文 SDK 面向 **EP / EP Core**（以及 Tello Edu 等），**不支持 S1 直连**。
> 因此本项目的真机路径分两层：
> - **已实现、今天就能跑**：`SimHAL`（真物理仿真）、`MockRealHAL`（无硬件回环/录播）、安全层。
> - **预案/占位、尚不能驱动真机**：`RealHAL` 骨架（串口/网络传输是占位，会抛 `NotImplementedError`）。
>
> 本文不会假装 S1 可以官方直连。所有"真机数值"都标注了来源与可信度（官方 / CAD 仿真 / 估计）。

---

## 1. 现状调研结论（带来源）

### 1.1 S1 与 EP 的 SDK 差异

| 维度 | RoboMaster S1 | RoboMaster EP / EP Core |
|---|---|---|
| 外部 SDK | **未公开开放**（无官方 Python/明文 SDK 直连） | **官方开放**：Python SDK + 明文 SDK |
| 编程入口 | RoboMaster App 内 Scratch / Python（沙箱，跑在机器人上，非外部直连） | App 内 Python + **外部 PC 经 SDK 直连** |
| 第三方平台通信 | 受限 | 支持 USB / Wi-Fi / UART 多接入 |
| 扩展接口 | 少 | 传感器转接模块、UART、机械臂/机械爪、舵机、红外深度 |
| 适用 SDK 文档 | 不适用 EP 文档 | RoboMaster Developer Guide |

来源：
- RoboMaster Developer Guide《开篇介绍》明确"EP 教育拓展套装在 S1 基础上延展……升级后的机器人能够通过传感器转接模块接入第三方传感器"，SDK"目前适用于 RoboMaster EP 和 Tello Edu 等系列产品"。
  <https://robomaster-dev.readthedocs.io/zh-cn/latest/introduction.html>
- 官方 SDK 仓库 `dji-sdk/RoboMaster-SDK`（Python SDK + 明文 SDK + 示例）。
  <https://github.com/dji-sdk/RoboMaster-SDK>
- 《明文 SDK 介绍》：EP 支持 USB/WIFI/UART 接入，直连模式默认 IP `192.168.2.1`、控制端口 `40923`，
  进入 SDK 模式发 `command;`，退出发 `quit;`。
  <https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/intro.html>

**结论**：要用官方 SDK 直连，硬件应是 **EP / EP Core**，不是 S1。若手上只有 S1，只能走 App 内
编程、或社区逆向、或加装外部控制器桥接（见 §2）。

### 1.2 官方 EP SDK 的关键事实（用于真机适配）

- **连接方式**：Wi-Fi 直连（AP，`192.168.2.1`）/ 路由器组网（STA）/ USB RNDIS（`192.168.42.2`）/ 串口。
  <https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/connection.html>
- **明文协议端口**：控制 `40923/TCP`、视频 `40921/TCP`、音频 `40922/TCP`、推送 `40924/UDP`、事件 `40925/TCP`。
  <https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/protocol_api.html>
- **推送频率**可选 `{1,5,10,20,30,50}` Hz；本项目控制环取 **20 Hz**（与仿真一致）。
- **云台**：`gimbal.moveto(pitch, yaw, ...)` 与 `gimbal.drive_speed(pitch_speed, yaw_speed)`；
  `sub_angle(freq=...)` 订阅角度。**DJI 俯仰以"向上为正"**，与仿真"向下为正"相反 → 必须标定符号。
  <https://github.com/dji-sdk/RoboMaster-SDK/blob/master/src/robomaster/gimbal.py>
- **底盘**：`chassis.drive_speed(x, y, z)`，x/y 单位 m/s、z 单位 deg/s。
- **视频**：`camera.start_video_stream()` + `read_cv2_image()`，图传 720p@30。

---

## 2. SDK 预案对比表（可行路线）

> 可行性 / 风险 / 所需硬件三栏评估。**A 是唯一官方支持路线，但需要 EP 硬件**；S1 只能选 B/C/D。

| 路线 | 描述 | 可行性 | 主要风险 | 所需硬件 | 官方支持 |
|---|---|---|---|---|---|
| **A. 官方 EP SDK** | PC 经 Python SDK / 明文 SDK（Wi-Fi/USB/UART）直连 EP | **高（仅 EP）** | 需 EP 而非 S1；符号/单位需标定；Wi-Fi 延时抖动 | EP/EP Core + PC（Wi-Fi 或 USB） | ✅ 官方 |
| **B. 串口/UART 桥接** | 外接 MCU（如 ESP32）经 UART 转接，MCU 再说机器人总线 | 中 | 需自行实现总线协议；电气接线；无官方 S1 协议文档 | S1/EP + ESP32 + USB-TTL + 杜邦线/转接板 | ⚠️ 部分（EP UART 官方，S1 总线非官方） |
| **C. 社区逆向 S1 Wi-Fi 协议** | 复用社区抓包/逆向的 S1 控制协议 | 低–中 | 固件版本敏感、易失效、无保修、可能违反条款 | S1 + PC（Wi-Fi） | ❌ 非官方 |
| **D. App 内 Python（沙箱）** | 在 RoboMaster App 实验室写 Python，跑在机器人上 | 中（功能受限） | 非外部实时控制环；难跑 20 Hz 策略闭环；算力/接口受限 | S1/EP + 手机/PC App | ✅ 官方（但非直连） |
| **E. 视觉/网络桥接** | 外部相机+视觉伺服，经网络下发高层指令 | 低（本项目不推荐为主路） | 延时大、闭环慢、标定复杂 | 外部相机 + PC + 网络 | ❌ 自建 |

社区路线参考（**非官方，需自行验证，固件相关**）：
- `proroklab/robomaster_sdk_can`（CAN 总线方向）<https://github.com/proroklab/robomaster_sdk_can>
- `jukindle/robomaster_ros`（ROS 桥接）<https://github.com/jukindle/robomaster_ros>
- `tatsuyai713/RoboMaster-S1-WiFi-SDK`（S1 Wi-Fi 逆向）<https://github.com/tatsuyai713/RoboMaster-S1-WiFi-SDK>
- `0x4nur4g/robomaster-s1`（S1 Python 社区）<https://github.com/0x4nur4g/robomaster-s1>

**推荐决策**：
- 有 **EP/EP Core** → 走 **A**（官方、最稳），`RealHAL` 的 `EpSdkReference` 已记录调用形状。
- 只有 **S1** 且要外部实时控制 → 优先 **B**（加装 ESP32 桥接，可控、可隔离急停），其次 **C**（接受失效风险）。
- 只做演示/教学、不需外部高频闭环 → **D**（App 内 Python）。

---

## 3. 真机参数表（官方实测 / CAD 仿真 / 估计）

> 来源标记：`official`=大疆规格页/SDK 文档；`cad_sim`=本项目 CAD 推导的仿真几何；`estimated`=估计（非官方）。
> 代码同步在 `deploy/s1_hal/params.py::real_param_table()`，HAL 默认限位取自此表。
> 主来源：DJI RoboMaster EP 规格页 <https://www.dji.com/cn/robomaster-ep/specs>、
> RoboMaster Developer Guide <https://robomaster-dev.readthedocs.io/zh-cn/latest/>、
> `dji-sdk/RoboMaster-SDK` <https://github.com/dji-sdk/RoboMaster-SDK>。

### 3.1 整机 / 几何

| 参数 | 数值 | 单位 | 可信度 | 说明 |
|---|---|---|---|---|
| 整机重量（EP 步兵） | 3.4 | kg | official | EP 规格页 |
| 整机重量（S1） | ~3.3 | kg | **estimated** | S1 略轻，官方未单列 → 估计 |
| 尺寸（EP 步兵） | 320×240×270 | mm | official | 长×宽×高 |
| 轮半径 | 0.05754 | m | cad_sim | CAD `meshes_v5/wheel_geometry.json`，轮径≈115 mm |
| 轴距 wheelbase | 0.220 | m | cad_sim | 前后轮心距 |
| 轮距 track | 0.18784 | m | cad_sim | 左右轮心距 |
| 麦轮滚子角 | 45 | deg | cad_sim | X 构型，滚子与轮轴夹角 |

### 3.2 电机 / 底盘

| 参数 | 数值 | 单位 | 可信度 | 说明 |
|---|---|---|---|---|
| 电机型号 | M3508I | — | official | 直流无刷减速电机 |
| 电机最大转速 | 1000 | rpm | official | 输出轴 |
| 电机最大扭矩 | 0.25 | N·m | official | |
| 电机最大功率 | 19 | W | official | |
| 轮侧速度上限（仿真） | 18 | rad/s | cad_sim | `MecanumParams.max_wheel_rad_s` |
| 底盘前进速度 | 0–3.5 | m/s | official | EP 规格 |
| 底盘后退速度 | 0–2.5 | m/s | official | |
| 底盘横移速度 | 0–2.8 | m/s | official | 麦轮全向 |
| 底盘最大旋转 | 600 | deg/s | official | ≈10.47 rad/s |

> **仿真 vs 真机包络差异（重要）**：仿真训练包络远小于真机极限
> （仿真 `vx∈[-0.36,0.50]`、`|vy|≤0.40` m/s、`|wz|≤1.50` rad/s）。
> 真机首传必须用**更保守**的限位（见 §5），不能直接套用真机极限。

### 3.3 云台

| 参数 | 数值 | 单位 | 可信度 | 说明 |
|---|---|---|---|---|
| 航向可控范围 | ±250 | deg | official | |
| 俯仰可控范围（DJI 上正） | −20 ~ +35 | deg | official | **DJI 向上为正** |
| 最大旋转速度 | 540 | deg/s | official | |
| 抖动控制精度 | ±0.02 | deg | official | |
| SDK `moveto` 俯仰软件限 | −25 ~ +30 | deg | official | SDK 文档软件限位 |

> **符号约定**：仿真/策略 **俯仰向下为正**；DJI **向上为正**。
> `RealHAL.SignCalibration.gimbal_pitch` 默认 `−1` 做桥接，**必须上支架实测确认**，不可假设。
> 仿真俯仰范围 `[-20°,+35°]`（下正）对应 DJI `[-35°,+20°]`（上正）；首传真机进一步收窄到 `[-20°,+20°]`。

### 3.4 相机 / 图传

| 参数 | 数值 | 单位 | 可信度 | 说明 |
|---|---|---|---|---|
| 相机 FOV | 120 | deg | official | |
| 照片最大分辨率 | 2560×1440 | px | official | |
| 录像分辨率 | 1920×1080@30 / 1280×720@30 | px@fps | official | |
| 图传实时分辨率 | 1280×720@30 | px@fps | official | SDK 视频流 |
| 图传延时（直连） | 80–100 | ms | official | 视觉闭环需计入 |

> 仿真相机为 `128×72`、FOV 60°（`CameraSpec` sim）；真机 FOV 120°、720p。
> **sim2real 视觉差异**：FOV/分辨率/延时都不同，策略若依赖视觉需做域随机化或重标定。

### 3.5 电池 / 续航 / 控制频率 / 端口

| 参数 | 数值 | 单位 | 可信度 | 说明 |
|---|---|---|---|---|
| 电池容量 | 2400 | mAh | official | |
| 电池能量 | 25.92 | Wh | official | 10.8 V |
| 续航 | 35 | min | official | 典型工况 |
| 控制/推送频率 | {1,5,10,20,30,50} | Hz | official | 本项目取 20 Hz |
| 控制端口（明文 SDK） | 40923 | TCP | official | |
| 视频端口 | 40921 | TCP | official | |
| 音频端口 | 40922 | TCP | official | |
| 推送端口 | 40924 | UDP | official | |
| 事件端口 | 40925 | TCP | official | |
| USB RNDIS IP | 192.168.42.2 | — | official | |
| UART 波特率 | 115200 8N1 | — | official | 传感器转接模块 UART |
| **S1 外部 SDK 开放** | **未开放** | — | official | 见 §1 |

---

## 4. 硬件抽象层（HAL）设计

### 4.1 统一契约

一个控制契约，三个后端，策略/遥操作环只面向 HAL 写一次：

```
S1HAL
├── Motor    : set_wheel_speeds / read_wheel_speeds / limits
├── Gimbal   : move_to / drive_rate / read_angles / read_rates / stop / limits
├── Camera   : start_stream / stop_stream / read_rgb / spec
├── IMU      : read_gyro / read_accel / read_attitude / spec
├── Chassis  : drive_velocity / read_velocity / read_pose / stop / limits
└── connect / disconnect / step(cmd)->HALState / read_state
    arm / disarm / estop / clear_estop / safety_status / capabilities / control_hz
```

- **单位/坐标系**：底盘体坐标 `vx` 前+、`vy` 左+、`wz` 逆时针+（m/s, m/s, rad/s）；
  云台 `yaw` 逆时针+、`pitch` **下正**（rad）；IMU 体坐标陀螺/加速度 + 世界 z-up 姿态；相机 RGB `uint8(H,W,3)`。
- **频率**：`CONTROL_DT=0.05 s` → 20 Hz。
- **限位**：集中在 `types.py`/`params.py`，首传保守、仿真包络、真机极限三档。

### 4.2 三个后端（诚实区分）

| 后端 | 状态 | 说明 |
|---|---|---|
| `SimHAL` | **已实现** | 包装真物理 MuJoCo 车道 `SinglePhysLane`；`step()` 反解 `_scale_action` 把物理指令转成 5 维归一化动作；读真物理状态 |
| `MockRealHAL` | **已实现（mock）** | 无硬件回环（运动学/伺服模型+可注入延时/丢帧）或录播；用于无硬件验证策略环与安全层 |
| `RealHAL` | **预案/占位** | 安全层已实现；串口/网络传输是占位（抛 `NotImplementedError`）；`connect()` 双重门控（`allow_real_hardware` + `sign.verified_on_stand`） |

### 4.3 安全层语义（所有后端一致）

1. 新建即**未解锁（disarmed）**，须显式 `arm()` 才动。
2. 急停锁定时 `arm()` 被拒。
3. `estop()` **锁存**：底盘归零 + 云台保持，拒绝指令。
4. `clear_estop()` 清锁但**仍未解锁** → 必须重新 `arm()`。
5. **心跳看门狗**：相邻 `step()` 间隔 > 0.25 s → 锁存急停（`loop_stalled`），防止控制环卡死仍驱动。
6. **遥测超时**：age > 0.50 s 或无效 → 锁存急停（需要遥测的后端）。非有限数值指令 → 锁存。
7. 指令限幅；云台绝对目标按每拍步长限速。
8. **全包无任何发射/ blaster 指令**。

---

## 5. 从仿真策略到真机：完整步骤

### 阶段 0 · 仿真导出与验证（已实现）
1. 训练策略（见 `docs/TUTORIAL.md` / `train` skill），得到 checkpoint。
2. 导出策略（`scripts/export.py`），在 `SimHAL` 上回放验证：
   ```python
   from deploy.s1_hal import make_hal, HALCommand, ChassisCommand
   hal = make_hal("sim", scene_id=1, render_camera=True)
   hal.connect(); hal.arm()
   for _ in range(200):
       obs = hal.read_state()
       action = policy(obs)              # 你的策略
       hal.step(HALCommand(chassis=ChassisCommand(*action[:3])))
   hal.estop("done"); hal.disconnect()
   ```
3. 记录仿真指标（轨迹跟踪误差、速度包络、急停响应）。

### 阶段 1 · 无硬件闭环验证（已实现）
4. 换 `MockRealHAL(mode="loopback")` 跑同一策略环，验证：
   - 指令→遥测因果正确；安全层在心跳超时/遥测超时/急停下正确锁存。
   - 用 `inject_stale_telemetry()` 故意注入丢帧，确认会触发急停。
5. 跑自检：`.venv-sim\Scripts\python.exe deploy\s1_hal\selftest.py`，
   确认 `train_runs/hal_selftest.json` 全绿（当前 17/17）。

### 阶段 2 · 选定真机路线（预案）
6. 按 §2 决策树选 A/B/C/D。**只有 S1 时不要假装能官方直连**。
7. 若选 A（EP）：实现 `RealHAL` 的网络传输，参照 `EpSdkReference` 的调用形状；
   若选 B：实现 `SerialTransport`，定义 MCU 桥接协议与急停硬线。

### 阶段 3 · 符号与单位标定（必须，上支架）
8. **支架悬空**（轮子离地）：
   - 发小 `vx>0`，确认轮子转向 = 前进方向；否则 `SignCalibration.chassis_vx=-1`。
   - 发小 `wz>0`，确认逆时针；否则 `chassis_wz=-1`。
   - 发云台 `pitch>0`（HAL 下正），确认镜头**向下**；DJI 上正需 `gimbal_pitch=-1`。
   - 逐项确认后把 `sign.verified_on_stand=True`。
9. 核对单位：底盘 z 是 **deg/s**（HAL 是 rad/s，需 `×RAD2DEG`）；云台角度 deg↔rad。

### 阶段 4 · 分级地面测试（保守限位）
10. **首传限位**（`default_chassis_limits("first")`）：`vx≤0.20`、`vy≤0.15`、`wz≤0.60`，
    云台速率 `180°/s`、俯仰 `[-20°,+20°]`。
11. 架空离地 → 低速小场地 → 正式小场地，逐级放大限位（`conservative` 档）。
12. 每级都先验证急停、心跳看门狗、遥测超时三条保护真实生效。

### 阶段 5 · 正式运行与监控
13. 20 Hz 控制环；监控遥测 age、电池、电机温度。
14. 任何异常 → `estop()`；恢复须 `clear_estop()` + 重新 `arm()`。

---

## 6. 安全检查清单（每次上电前过一遍）

- [ ] 路线已选定，硬件匹配（A 需 EP；S1 不官方直连）。
- [ ] `allow_real_hardware` 仅在完成支架标定后置 True。
- [ ] `SignCalibration.verified_on_stand=True`，六轴符号逐项实测。
- [ ] 首传用保守限位（`first` 档），不直接套真机极限。
- [ ] 急停按钮/硬线可用，`estop()` 实测能锁存并归零。
- [ ] 心跳看门狗生效：故意停发 >0.25 s 应触发急停。
- [ ] 遥测超时生效：故意丢帧 >0.50 s 应触发急停。
- [ ] 场地空旷、人员撤离、轮子离地先测转向。
- [ ] 电池电量充足、电机温度正常。
- [ ] 无发射/ blaster 指令（本包已禁用）。
- [ ] 回退方案就绪（见 §7）。

---

## 7. 逐步接入教学与回退方案

### 7.1 最小接入（以 EP 官方 SDK 为例，路线 A）
```python
from deploy.s1_hal import RealHAL, RealConfig, SignCalibration

cfg = RealConfig(
    allow_real_hardware=False,          # 先 False，标定后再 True
    route="A", transport="network",
    host="192.168.2.1", port=40923,
    sign=SignCalibration(gimbal_pitch=-1.0, verified_on_stand=False),
)
hal = RealHAL(cfg)
hal.connect()                           # 当前会抛 HardwareDisabled（门控）——这是预期
```
> 现状：`RealHAL.connect()` 在 `allow_real_hardware=False` 时抛 `HardwareDisabled`；
> 即使置 True，占位传输仍抛 `TransportNotImplemented`。**这是诚实的占位，不是 bug**。
> 真正接入需先实现传输层（参照 `EpSdkReference` / `ep_chassis_speed()` / `ep_gimbal_moveto()`）。

### 7.2 回退方案（任何一级失败都能退）
| 失败点 | 回退动作 |
|---|---|
| 真机连接失败 | 退回 `MockRealHAL` 继续验证策略环；检查 Wi-Fi/IP/端口 |
| 符号标定不一致 | 退回支架悬空，逐项重标；未确认前 `verified_on_stand=False` |
| 地面测试异常 | 立即 `estop()`；退回上一级限位档；必要时退回仿真 |
| 心跳/遥测频繁超时 | 降低控制频率或查网络；退回 `SimHAL` 排查策略 |
| 路线 C 协议失效 | 放弃 C，转 B（加装 MCU）或 D（App 内）；接受 S1 无官方直连的事实 |
| 策略 sim2real 落差大 | 回仿真做域随机化/重标定，再分级上传 |

**核心原则**：真机任何一步失败，都能无损退回仿真或 mock，因为策略环只面向 HAL 契约，
后端可热插拔（`make_hal("sim"|"mock"|"real")`）。

---

## 8. 局限与诚实边界

- **S1 无官方外部 SDK**：`RealHAL` 不能驱动真 S1；本文不假装可以。
- **真机参数**：S1 专属且大疆未公布的值标 `estimated`（如 S1 重量），不冒充官方。
- **sim2real 落差**：仿真包络/相机 FOV/分辨率/延时与真机不同；视觉策略需域随机化或重标定。
- **符号约定**：俯仰下正（仿真）vs 上正（DJI）必须实测，默认 `−1` 只是起点。
- **社区路线**：非官方、固件敏感、可能失效/违反条款，需自行验证与承担风险。
- **占位传输**：`RealHAL` 串口/网络 I/O 未实现，抛 `NotImplementedError`，属预案。
- **已实现 vs 占位**：`SimHAL`/`MockRealHAL`/安全层=已实现并通过 17 项自检；
  `RealHAL` 传输=占位。`train_runs/hal_selftest.json` 为证。

---

## 附：来源汇总
- DJI RoboMaster EP 规格页：<https://www.dji.com/cn/robomaster-ep/specs>
- RoboMaster Developer Guide：<https://robomaster-dev.readthedocs.io/zh-cn/latest/>
  - 开篇介绍：<https://robomaster-dev.readthedocs.io/zh-cn/latest/introduction.html>
  - 明文 SDK 介绍：<https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/intro.html>
  - 接入方式：<https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/connection.html>
  - 明文协议：<https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/protocol_api.html>
- 官方 SDK 仓库：<https://github.com/dji-sdk/RoboMaster-SDK>
  - 云台模块：<https://github.com/dji-sdk/RoboMaster-SDK/blob/master/src/robomaster/gimbal.py>
- EP 编程模块手册：<https://dl.djicdn.com/downloads/ROBOMASTER_EP/RoboMaster_EP_Programming_Manual_CHS.pdf>
- 社区（非官方）：<https://github.com/proroklab/robomaster_sdk_can>、
  <https://github.com/jukindle/robomaster_ros>、
  <https://github.com/tatsuyai713/RoboMaster-S1-WiFi-SDK>、
  <https://github.com/0x4nur4g/robomaster-s1>
