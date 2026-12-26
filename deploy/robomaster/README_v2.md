# RoboMaster S1 电脑外置大脑：真机部署与一键入口 v2

> **当前状态（2026-12-21）**：电脑端控制链路（路线 A 明文 SDK 主路线 + 路线 B SBus+ESP32 备用）已经实现并通过离线测试（29 项，`.venv-sim` 与 `.venv-s1` 双环境均 29/29）；**真车尚未连接、SDK 尚未开通、标定尚未执行、固件尚未烧录**——所有真机接口与参数仍需上机逐项验证，详见 `D:\robomaster project\exports\robomaster_sim2real_v3\REAL_ROBOT_READINESS_AUDIT.md`。
>
> **环境隔离**：仿真/离线自检用 `.venv-sim`；真机 SDK 用独立的 `.venv-s1`（已建：Python 3.8.20 + 官方 `robomaster==0.1.1.68` + numpy 1.23.5/opencv-python 4.10/onnxruntime 1.19.2/onnx 1.16.2/pyserial 3.5/Pillow 10.4；官方 wheel 只支持 cp36–cp38，故用 3.8），不要把官方 SDK 装进 `.venv-sim`。
>
> **已按官方 0.1.1.68 源码修正的真机坑**：`initialize(conn_type="sta")` 必须传 SDK 的 `conn.CONNECTION_WIFI_STA` 常量对象（SDK 用 `is` 比较，普通 str 不命中会连不上）；`moveto` 是 Action 队列、未完成时再次提交会抛异常，已改为真机默认 `gimbal_command_mode="position_closed_loop"`（`sub_angle` 遥测 + `drive_speed` 20Hz 位置闭环，并对 `position` 兼容模式加在途保护）；`read_cv2_image(timeout=0.1, strategy="newest")` 不阻塞 20Hz 主循环。

## 1. 能做什么（全部走统一入口 `run_s1.py`）

| 模式 | 需要的真机能力 | 路线 A | 路线 B（备用） | 说明 |
|---|---|---|---|---|
| `teleop` 键盘遥操作 | 底盘 + 云台（绝对目标需编码器回传） | ✅ 全功能 | ⚠️ 仅前进/后退/横移/云台，**无转向通道/wz** | WASD 移动、Q/E 转向、I/K 抬头/低头、J/L 云台左右 |
| `vision_onnx` 4b 视觉避障 | 相机 | ✅ | ⚠️ 需配置外接 USB 摄像头 | 相机 RGB → 3 轴底盘速度；受保守限速保护 |
| `gimbal_onnx` 云台跟踪 | 相机 + 云台编码器回传 + 绝对云台目标 | ✅ | ❌ 无回传不支持 | 学生模型 20 场评估 5.302°（未达 ≤4° 目标，仅可受控测试） |
| `lowdim_onnx` 4a 低维避障 | 外部 27 维观测 JSON 文件 | ✅（需外部观测源） | ✅（需外部观测源） | 真机无特权量，必须由定位/感知模块写观测文件，过期拒动 |
| `live-check` 只读体检 | 连接/取流/遥测 | ✅ | 仅能查串口/链路，无遥测 | 不 ARM、不发运动，结束零速断开 |
| `doctor` 上线前体检 | 无（只读） | ✅ | ✅ | 依赖/配置/模型/固件结构/串口/可选端口探测 |

统一入口：`deploy\robomaster\run_s1.py`。所有正式控制都经过 `SafetyGuard`：默认失能、必须显式 ARM、250 ms 循环卡死/急停锁存、清急停后需重新 ARM、限速限位、云台步长/速率限制、遥测/相机在 ARM 状态下失效立即锁存急停、**全程不发送任何开火/发射指令**。

**不会敲命令？** 双击 `deploy\robomaster\s1_menu.bat` 打开中文编号菜单：1 体检 / 2 离线测试 / 3–5 三条策略干跑 / 6 真机只读 live-check / 7–9 真机遥操作与策略（真机项自动使用 `.venv-s1`；`.venv-s1` 已建好，若缺失会明确提示且不会误用 `.venv-sim`）。

## 2. 离线自检（不碰真机；今天已跑通）

在仓库根目录 `D:\robomaster project\jumper-main\jumper-main` 用 `.venv-sim\Scripts\python.exe`：

```powershell
# 1) 环境/配置/四个 ONNX/固件结构体检
& ".venv-sim\Scripts\python.exe" deploy\robomaster\run_s1.py doctor `
  --out "D:\robomaster project\exports\robomaster_sim2real_v3\doctor_report.json"

# 2) 完整离线测试（29 项：安全层/键盘/策略/假 SDK 全链路/ONNX/子进程干跑/真实 SDK 常量与闭环）
& ".venv-sim\Scripts\python.exe" tools\robomaster\test_real_robot_offline.py `
  --out "D:\robomaster project\exports\robomaster_sim2real_v3\offline_tests.json"

# 3) 三条策略链路端到端干跑（不打开串口/网络/SDK）
& ".venv-sim\Scripts\python.exe" deploy\robomaster\run_s1.py drive --dry-run --steps 60 --auto-arm --mode teleop
& ".venv-sim\Scripts\python.exe" deploy\robomaster\run_s1.py drive --dry-run --steps 60 --auto-arm --mode vision_onnx
& ".venv-sim\Scripts\python.exe" deploy\robomaster\run_s1.py drive --dry-run --steps 40 --auto-arm --mode gimbal_onnx
& ".venv-sim\Scripts\python.exe" deploy\robomaster\run_s1.py live-check --seconds 2

# 4) 上线前完整审计（会重跑体检+离线测试并生成 JSON 就绪报告）
& ".venv-sim\Scripts\python.exe" tools\robomaster\validate_real_robot_ready.py
```

## 3. 真机流程（路线 A 主路线）

> 未完成 `CALIBRATION.md` 的支架/符号/急停标定前，禁止地面自主运行。所有真机命令都必须 `--real`，配置默认关闭门控（`allow_real_hardware=false`、`route_a.enabled=false`）。

```powershell
# ① 真机隔离环境已建好（.venv-s1：Python 3.8.20 + robomaster==0.1.1.68 + 运行依赖；无需再安装）
# ② 按 CALIBRATION.md 显式打开 config_v2.json 的 allow_real_hardware=true 与 route_a.enabled=true
# ③ 严格体检（缺 robomaster/门控未开/模型缺失会 FAIL）
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py doctor --real --network

# ④ 只读连通检查：连接→取流→遥测→保存一帧真实相机截图→零速断开（不 ARM）
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py live-check --real --seconds 8 `
  --snapshot "D:\robomaster project\exports\robomaster_sim2real_v3\live_cam.png" `
  --out "D:\robomaster project\exports\robomaster_sim2real_v3\live_check_report.json"

# ⑤ 支架悬空、低速遥操作：启动默认失能；Enter=ARM，Space=急停，C=清急停，X/Ctrl+C=退出
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py drive --real --mode teleop
# ⑥ 标定通过后（先支架/低速小场地/人手可及急停）再试策略
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py drive --real --mode gimbal_onnx
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py drive --real --mode vision_onnx
```

**键盘**：`W/S` 前进/后退，`A/D` 左移/右移（底盘全向），`Q/E` 左转/右转，`I/K` 云台抬头/低头，`J/L` 云台左/右，`Space` 急停锁存，`C` 清急停（清完仍需 Enter 重新 ARM），`Enter` ARM/失能切换，`X` 或 `Ctrl+C` 退出。松开按键立即归零；没有按键自动前进。

**运行日志**：`logs\robomaster_s1\bridge\runtime_<mode>_<日期>_<时间>.jsonl` + 同名 `.summary.json`（逐拍命令/状态/遥测/错误/循环耗时）。

**标定用符号**：`config_v2.json` 的 `route_a` 提供 `chassis_vx_sdk_sign` / `chassis_vy_sdk_sign` / `chassis_wz_sdk_sign` / `gimbal_pitch_sdk_sign` / `gimbal_yaw_sdk_sign`（默认 1.0；架空实测某轴相反时只把对应项改 -1.0，不要改安全限幅）。

**云台位置控制**：默认 `gimbal_command_mode="position_closed_loop"`：读取 `sub_angle` 当前角度，用 `drive_speed` 做 20Hz 位置闭环（默认 `gimbal_position_kp=8.0`、死区 0.5°、最大角速度 180°/s；无有效遥测/遥测过期则拒绝定位并零速回退）。若闭环出现抖动/超调，先按 `CALIBRATION.md` 在架空低速下调 `gimbal_position_kp`（如 4–6）或增大死区；不要直接切回 `position` 做高频连续跟踪（`moveto` 是 Action 队列，会与 20Hz 下发冲突）。

## 4. 关键实现文件

| 文件 | 作用 |
|---|---|
| `run_s1.py` | 唯一入口：`doctor` / `live-check` / `drive` |
| `runtime\protocols.py` | `Telemetry` / `RobotAction` / `SafetyOutput` 统一契约 |
| `runtime\safety.py` | 安全层：默认失能、ARM、心跳/循环卡死、急停锁存、限速、云台反馈步长限制、遥测/非有限值保护 |
| `runtime\keyboard.py` | Windows 全局按键状态轮询（修复旧版按一次永久前进/无释放/无死手） |
| `runtime\adapters.py` | `DryRunAdapter`；路线 A `RealSdkAdapter`（真实 SDK 连接/取流/遥测/底盘/云台闭环/零速/断开，兼容 SDK 0.1.1.68 常量与回调形式）；路线 B `SbusEsp32Adapter`（串口/UDP，可选 USB 相机） |
| `runtime\policies.py` | `TeleopPolicy` / `VisionAvoidPolicy` / `GimbalTrackPolicy` / `LowDimExternalPolicy` 及路线能力校验 |
| `runtime\app.py` | 20 Hz 主循环、只读 `live-check`、JSONL 日志+summary、预热期不误锁急停、ARM 中故障立即锁存 |
| `runtime\doctor.py` | 只读体检：依赖、配置门控、四个 ONNX CPU 前向、固件结构、串口枚举、可选端口探测 |
| `bridge\onnx_policy.py` | 4a / 4b / 云台 single+stack2 ONNX 推理钩子（RGB 自动缩放、步长/限位保护） |
| `bridge\sbus_frame.py` | 标准 25 字节 SBus 帧（0x0F 头 + 22 字节 + flags + **footer 0x00**，无整帧 checksum） |
| `bridge\sbus_link.py` | 路线 B 通道映射与串口/UDP 传输（**注意：无 wz 转向通道，ch6 模式编码为占位未验证**） |
| `bridge\s1_bridge.py` | 旧入口兼容薄包装，转调统一运行时 |
| `adb_sdk_route\sdk_bridge.py` | 路线 A 兼容包装：`--dry-run` 不 import SDK；`--connect --allow-real-hardware` 只读探测；完整控制请用 `run_s1.py` |
| `esp32_sbus\src\main.cpp` | Arduino Core 2.x/3.x 兼容：非阻塞串口、8E2、SBus footer 0x00、急停锁存/需连续失能包解除、看门狗；**未编译/未烧录** |
| `bridge\config_v2.json` | 统一配置：限速包络、心跳、云台包络、策略模型路径、路线 A/B 参数（门控默认关闭） |

## 5. 部署模型

| 模型 | 路径（`D:\robomaster project\exports\` 下） | 校验 |
|---|---|---|
| 4a 低维避障 | `robomaster_sim2real\avoid_onnx\actor.onnx` + `layout.json` | ONNX checker + CPU 前向通过 |
| 4b 视觉避障 | `robomaster_sim2real_v2\vision_onnx\actor_vision.onnx` + `layout_vision.json` | 同上 |
| 云台跟踪 single（默认） | `robomaster_sim2real_v3\gimbal_track_onnx_single\actor.onnx` + `layout.json` + `export_report.json` | torch vs ORT max_abs=1.19e-7；20 场评估 5.341° |
| 云台跟踪 stack2（备选） | `robomaster_sim2real_v3\gimbal_track_onnx_stack2\actor.onnx` + `layout.json` + `export_report.json` | max_abs=2.98e-7；20 场评估 5.302° |

云台模型输入契约：图像（single 3×126×224 / stack2 6×126×224，RGB /255）+ proprio 6 维 `[pos_yaw,pos_pitch,vel_yaw,vel_pitch,act_yaw,act_pitch]`；输出归一化目标（yaw 半宽 250°、pitch 7.5°±27.5°），运行时按最大 540°/s 步长限幅。

## 6. 当前明确不足与未验证项（如实）

1. **真机完全未验证**：S1 SDK 未开通（40923 默认不通）、未连接真车、未取到真实相机帧、未标定云台正方向 sign/零位/相机颜色、未测真实延迟与急停距离。虽然已在 `.venv-s1` 安装官方 `robomaster==0.1.1.68` 并按源码核对了 `initialize(conn_type=...)`、`sub_angle/sub_attitude`、`drive_speed/moveto`、`start_video_stream/read_cv2_image` 的签名并修复了连接常量 `is` 比较、`moveto` Action 队列冲突与相机短超时，但**这些只是离线核对/假 SDK 测试，不等于真车已验证**；首次上机仍需按 `CALIBRATION.md` 核对并调 `gimbal_*_sdk_sign`、`chassis_*_sdk_sign`、闭环 kp/死区、相机颜色、`conn_type`（若直连 AP 不成改 `ap`）等。
2. **云台跟踪精度未达标**：当前最好学生 5.302°/5.341°（目标 ≤4°）；sim2real 未验证，禁止宣称达标。
3. **4a 低维策略依赖外部 27 维观测**：真机没有特权量；没有外部定位/感知模块写入观测文件时该模式不可用。
4. **4b 视觉避障/云台策略的 sim2real 未验证**：真实光照/相机畸变/曝光/轮地打滑/麦轮滑移等域差仍在。
5. **路线 B**：固件结构修正且静态自查通过，但本机无 PlatformIO、**未编译未烧录**；SBus 物理电平/8E2/通道语义未实测；**通道映射没有转向 wz 通道**，ch6 模式编码是占位，只适合作为不改机回退方案（主要前进/横移/云台）。
6. **离线测试全部使用假 SDK / 合成帧**：证明代码路径、状态机、符号映射、限幅与错误处理能跑通，不等于真机通过。