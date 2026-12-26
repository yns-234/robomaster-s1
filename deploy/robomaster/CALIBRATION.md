# RoboMaster S1 真机上线与标定清单（路线 A 主 / 路线 B 备）

> 适用：电脑外置大脑（`deploy/robomaster/run_s1.py`）连接 RoboMaster S1。
> **本清单本身不执行任何真机命令**；所有真机动作由操作者在场逐项完成并记录。首次上机必须在**空旷平整、四周≥1m 余量、断电开关/电子急停人手可及**的条件下，按 **支架悬空 → 架空离地 → 低速小场地 → 正式小场地** 逐级放行；任何一项不通过就停在当前级，不进入下一级。

## 0. 上机前硬性检查（全部打勾才继续）

- [ ] 仿真/离线自检通过：`tools\robomaster\validate_real_robot_ready.py` 输出 PASS；`offline_tests.json` 29/29 通过；`doctor_report.json` FAIL=0。
- [ ] 真机环境隔离：确认使用 `.venv-s1`（已建：Python 3.8.20 + 官方 `robomaster==0.1.1.68` + 运行依赖，不是 `.venv-sim`），并在 `.venv-s1` 下 `import robomaster`、以及 29/29 离线测试通过（`offline_tests_venv_s1.json`）。
- [ ] 路线 A 前置：S1 已用官方 App 激活/升级固件；按既定方案在 RoboMaster Lab 执行 `root_me()` 开 adb → 推送 `upload.sh` → 重启响两声；电脑连 S1 热点（密码 `12341234`），能 ping 通/配置目标 `192.168.2.1`，且 `192.168.2.1:40923` TCP 可连（`run_s1.py doctor --real --network` 检查）。
- [ ] 先不做任何配置门控打开：`config_v2.json` 默认 `allow_real_hardware=false`、`route_a.enabled=false`；确认备份存在 `deploy\robomaster\_backups\20261221_pre_realready\`。
- [ ] 场地清空杂物、地面平整干燥不滑；S1 电量 ≥80%，支架稳固，轮子悬空时车体不会滑落。
- [ ] 急停三重准备：键盘 `Space`（软件锁存）、官方 App/机身断电开关、路线 B 的 ESP32 物理键（如使用）。操作者手放在断电开关附近。
- [ ] 限速档为首次上机慢值 `limits_stage="first"`：vx≤0.20 m/s、vy≤0.15 m/s、wz≤0.60 rad/s；云台 yaw±250°、pitch −20°..+30°、540°/s 步长限制生效。
- [ ] 明确不发送任何开火/发射指令；路线 A 不创建/不调用 blaster。

## 1. 路线 A（明文 SDK，主路线）上机顺序

### 1.1 连接与只读体检（不 ARM、不发运动）

1. 保持支架悬空/车身不动，确认电脑连上 S1 热点并已打开明文 SDK 端口。
2. 首次先跑 `doctor`（此时门控仍关闭，`--real` 会提示门控未开是预期；确认 40923 和 SDK 包状态）：
   ```powershell
   & ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py doctor --real --network
   ```
3. 按风险确认后，编辑 `deploy\robomaster\bridge\config_v2.json`：改 `allow_real_hardware=true`、`route_a.enabled=true`；其余先保持默认（`conn_type="sta"`、`robot_ip="192.168.2.1"`、`local_ip=""`、`enable_camera=true`、`camera_color_order="bgr"`、`limits_stage="first"`）。
4. 运行只读 `live-check`：
   ```powershell
   & ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py live-check --real --seconds 8 `
     --snapshot "D:\robomaster project\exports\robomaster_sim2real_v3\live_cam.png" `
     --out "D:\robomaster project\exports\robomaster_sim2real_v3\live_check_report.json"
   ```
   **预期**：`connected=True`、`telemetry_valid=True`、`telemetry_valid_ratio` 高、`camera_frames>0`、`ready=True`、`armed=False`，并保存一张真实相机截图；结束打印零速断开。
   **失败预案**：
   - 连接失败：确认热点 IP/密码、S1 是否已开 adb/SDK 补丁（响两声）、电脑防火墙是否拦截；检查 40923 `doctor --network`。代码已按官方 0.1.1.68 `conn.request_connection` 的 `is` 比较修正为传 SDK 常量对象（`conn.CONNECTION_WIFI_STA`），若仍失败看日志原始错误；如果是直连 AP 模式而 `sta` 不通，保留 `sta` 原值并记录报错，按官方 SDK 实测把 `conn_type` 改 `ap`（一次只改一个变量）。
   - `robot.initialize` 返回 False：本程序会关闭并报错退出；按日志 `conn_type/robot_ip/local_ip` 检查网卡是否拿到 192.168.2.x 地址、目标是否为 192.168.2.1、明文 SDK 是否运行。
   - 遥测无效：检查 `gimbal.sub_angle` 回调签名/频率；日志会有 `[sdk] 警告：sub_angle 订阅失败`；不要进入运动。
   - 相机无帧：检查 `read_cv2_image()` 返回 None/超时、分辨率；可临时 `enable_camera=false` 仅验证底盘/云台，但视觉策略与云台跟踪禁用。
   - 退出码非 0：禁止进入下一步，先依据 `live_check_report.json` 的 `notes/error` 排查。

### 1.2 标定云台符号与零位（支架悬空，仅云台，低速移动）

1. 启动真机遥操作（默认失能）：
   ```powershell
   & ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py drive --real --mode teleop
   ```
2. 先按 `Enter` ARM（此时日志应出现 `已 ARM`，`telemetry_valid=True`）；手放 `Space` 随时急停。
3. **云台左右**：轻按 `J` 1 次（约 3°，限速 60°/s），记录：日志里的目标 `gim/yaw` 是增加（仿真约定左正）；真机云台观察朝向是否与“左”一致。
   - 若真机向右（与仿真/按键约定相反）：`Ctrl+C` 退出 → 把 `route_a.gimbal_yaw_sdk_sign` 由 `1.0` 改为 `-1.0` → 重跑 live-check/遥操作复测。
4. **云台上下**：轻按 `K` 1 次（约 3°，仿真约定 pitch 正=向下→低头），记录真机是否低头；若相反改 `route_a.gimbal_pitch_sdk_sign` 为 `-1.0`。
5. **零位/限位**：确认 `live-check` 或遥操作面板读数在静止时接近 0 附近且不漂移；连续短按感知软限位是否在约 ±250° / −20°..+30°；若 SDK 云台角度范围版本不同（官方 0.1.1.68 文档为 pitch −25°..+30°、yaw ±250°），把 `route_a.sdk_pitch_min_deg/sdk_pitch_max_deg` 调到实测安全范围，并在 `gimbal.pitch_min_deg/pitch_max_deg` 留更保守值。
6. **闭环参数（仅在架空低速调）**：真机默认 `gimbal_command_mode="position_closed_loop"`，由 `sub_angle` 当前角度 + `drive_speed` 做 20Hz 位置闭环（默认 `gimbal_position_kp=8.0`、死区 0.5°、`gimbal_position_max_speed_dps=180`）。轻按 J/L/I/K 后若出现抖动/来回超调：先把 `gimbal_position_kp` 降到 5 或 4，或把死区增到 0.8°–1.0°，每次只改一个；若响应明显迟钝则小幅提高 kp（不超过 12）。不要在高频跟踪时切回 `position`（`moveto` 是 Action 队列，连续下发会冲突）。若日志提示"遥测无效或过期"，先修 `sub_angle` 回调/频率，不要绕过闭环。
7. 记录到 `calibration_template.json` 的 `axis_sign_check` 与 `gimbal` 段；**未标定符号前禁止放地面/禁止策略模式**。

### 1.3 相机颜色/图像与遥测核对

1. 用 `live-check --snapshot` 保存的图（或把相机对准红色物体）核对 RGB：`camera_color_order="bgr"` 默认为 SDK BGR 转 RGB；如果照片/策略画面颜色明显反了，改 `camera_color_order="rgb"` 并记录。
2. 观察日志 `loop_ms` 与 `telemetry_valid`；若 20Hz 控制循环持续 >50ms 或遥测经常时效 >0.5s，先检查 Wi-Fi 干扰/热点距离，必要时把 `control_hz` 降为 10（同时把 `max_step_dps` 换算保持一致），不得带病运行。
3. 遥测速度项 `vel_yaw/vel_pitch` 是回调差分+低通估计，仅用于云台策略；首次上机时先核对云台静止时速度接近 0、匀速转动时符号跟随角度符号（若控台策略不追踪，先核对 `gimbal_*_sdk_sign`）。

### 1.4 底盘方向/速度标定（先架空，再地面低速）

1. **架空离地**（轮子悬空）逐项轻点：`W` 前进、`S` 后退、`A` 左移、`D` 右移、`Q` 左转、`E` 右转；核对轮子转向/车体预期方向。若某一轴相反：`Ctrl+C` 退出 → 只把 `route_a` 对应 `chassis_vx_sdk_sign` / `chassis_vy_sdk_sign` / `chassis_wz_sdk_sign` 改为 `-1.0` → 重跑复测；不要改 SafetyGuard 限幅来“凑”，也不要同时改多个变量。
2. 松开按键，确认轮子立即停；等待 250ms 以上不发指令确认 `drive_speed(timeout=0.3)` 自动停；按 `Space` 确认立即锁存急停（日志 `ESTOP`，`telemetry` 保持），按 `C` 清急停后仍失能，再按 `Enter` 才能重新 ARM。
3. **地面低速**（平整空旷、周边≥1m）：`limits_stage="first"` 下记录 0.10/0.15/0.20 m/s 直行 1–2 m 的距离/用时/实测速度比；横移 0.10/0.15 m/s；转向 0.3/0.5/0.6 rad/s 转 90° 的用时。记录打滑/跑偏/发飘（模板 `floor_friction`）。
4. 实测明显低于命令 0.85 或侧滑严重：先降速、换地面，确认麦轮磨损/电量；不要直接放开到 `conservative` 包络。
5. **延迟与急停距离**：测指令到轮子启动时间（前/横/转各 3 次中位）；0.20 m/s 直行触发 `Space`，测触发到停住的距离（目标 ≤0.10m，超过必须降速）。超 150ms 延迟先查 Wi-Fi/热点/电脑负载。

### 1.5 策略模式逐级放行（仅标定通过后）

1. **云台跟踪 `gimbal_onnx`（先支架/固定目标，再低速小场地）**：
   - 前提：`live-check` 通过、云台符号/零位标定通过、相机取流稳定。
   - 启动：`run_s1.py drive --real --mode gimbal_onnx`；默认失能，按 `Enter` ARM 后学生模型开始输出绝对云台目标。底盘被策略固定为零速。
   - 预期/风险：学生模型在仿真 20 场评估 5.302°（single 5.341°），**未达 ≤4° 目标**；首次 ARM 前确认云台当前姿态在安全范围内（默认闭环位置控制按 SafetyGuard 27°/拍步长 + 180°/s 速度上限收敛，但依然要先支架）。空白/遮挡输入下模型可能输出非零 pitch（neutral 约 11.7° 低头方向），必须确认不会撞限位/线缆。`Space`/`X` 随时退出，退出零速并断开。
   - 若抖动/延迟/方向异常：先停，检查 `gimbal_*_sdk_sign`、遥测延迟、图像颜色、`gimbal_position_kp/死区`；不要直接改大限位。
2. **视觉避障 `vision_onnx`（更慢，先架空）**：
   - 前提：相机帧正常、支架/架空确认电机响应；策略输出 3 轴底盘速度，受 `limits_stage` 限制。
   - 预期/风险：sim2real 未验证；真实地面摩擦/光照/障碍与训练域差异大，首次只在空中/架空低速观察轮子响应与日志，再放地面小场地、人手可及急停。
3. **低维避障 `lowdim_onnx`**：真机不直接可用；必须先有外部感知/定位模块按 layout 写 27 维观测 JSON 到 `policy.lowdim.observation_file`（`max_age_s=1.0`，过期拒动，ARM 中过期会锁存急停）。不要在真机上伪造/直写仿真 GT 特权量。
4. 出现任何异常（冲车、方向反、急停不停、遥测中断、相机断流、日志 `send_error/policy_error` 连续出现）：立即 `Space` 或断电，记录 `runtime_*.jsonl`/`.summary.json`，退出并把 `allow_real_hardware` 改回 `false` 后再排查。

## 2. 路线 B（官方 SBus + ESP32，备用/回滚方案）

> 路线 B 不破解 S1；无内置回传、无内置相机、**SBus 映射没有独立转向 `wz` 通道**（ch6 模式编码为占位，未经真机验证），仅作为回退：前进/后退/横移/云台归一化通道。需要完整功能与回传时走路线 A。ESP32 固件在本机**未编译、未烧录**。

1. 接线：S1 SBus 口（信号/5V/GND）↔ ESP32（默认 TX GPIO17；共地；电平/反相以实测为准）。急停可用板载 BOOT 键 GPIO0。
2. 准备 PlatformIO + ESP32 Arduino Core 3.x，在 `deploy\robomaster\esp32_sbus` 执行：
   ```bash
   pio run -e esp32dev
   pio run -e esp32dev -t upload
   pio device monitor -b 115200
   ```
   预期：编译通过；上电 1s 内 LED 灭/中位失能；无 PC 包 250ms 后进入 fail-safe 锁存（LED 快闪）；需 PC 持续发合法失能包 ≥100ms 才清锁存，之后仍需 PC 再发 ch7 高才会使能。
3. PC 配置 `config_v2.json`：`route_b.enabled=true`、`route_b.transport="serial"`（或 `"udp"`）、`serial.port="COMx"`（设备管理器确认，115200）；门控 `allow_real_hardware` 对路线 B 不适用但 `transport="null"` 已被禁止用于 `--real`。
4. 上机前 `doctor` 查看串口枚举；先不接 S1 电机/架空，运行 `run_s1.py drive --real --route b --mode teleop`，观察日志/ESP32 LED 与通道响应；再按 §1.2–§1.4 同样步骤核对方向/急停/超时。若需 USB 摄像头视觉策略，配置 `route_b.usb_camera_index=0` 并在 `route_b.camera_color_order` 核对颜色。
5. 已知限制：SBus 无回传→遥测 `valid=False`，依赖遥测的 `gimbal_onnx` 被拒绝；路线 B 无法转向；云台通道语义（位置/速度/混控、ch5/ch6 编码）需按真机遥控器/官方模式实测记录后再更新 `sbus_link.py` 与固件，不要把占位当已验证。

## 3. 标定后动作

1. 把 adopted 限速、云台符号/限位/相机颜色、实测延迟与故障现象写入 `calibration_template.json` 并保存副本到 `logs\robomaster_s1\bridge\`。
2. 仅在标定通过后才考虑把 `limits_stage` 从 `first` 改 `conservative`（vx 0.50/vy 0.40/wz 1.50）；每次提速只改一档，重新测急停距离。
3. 实测结果回填 sim2real 参数（摩擦/延迟等）后，再决定是否重训更贴近真机的策略；不要在未验证前宣称已完成 sim2real。
4. 操作员签字后，才允许策略自主模式；每次上机前重跑 `doctor` 与 `live-check`。

## 4. 故障处置速查

| 现象 | 首要处置 | 后续排查 |
|---|---|---|
| 上电/ARM 冲车 | 立即断电 | 固件 fail-safe/ch7 初始态；`gimbal_pitch_sdk_sign`/接线；不得再 ARM 直到复测 |
| 方向相反 | 停，保持失能 | 路线 A 核对 `drive_speed` 轴向与云台 sign；路线 B 核对 SBus 通道顺序/反相 |
| 相机无帧/花屏颜色反 | 不进入视觉/云台策略 | `live-check` 的 `notes`/`error`；`camera_color_order`、图传未就绪重试；检查 `enable_camera` |
| 遥测超时/抖动 | 立即失能 | Wi-Fi 热点距离/干扰、`telemetry_freq_hz`、回调是否订阅成功；`SafetyGuard` 会在 ARM 中锁存 `telemetry_invalid` |
| 云台抖动/超调/不跟随 | 立即 `Space` 或退出，架空排查 | 核对 `gimbal_*_sdk_sign`；把 `gimbal_position_kp` 降到 4–6 或死区增到 0.8°–1.0°；看 `sub_angle` 是否 20Hz 更新；确认 `gimbal_command_mode=position_closed_loop` |
| 策略/相机 ARM 中报错 | 自动锁存急停，按 `C` 清、重新检查后再 `Enter` | 看 `runtime_*.jsonl` 的 `policy_error/send_error`，不要绕过 SafetyGuard |
| 急停不停/松手仍动 | 断电 | 检查 `Space` 轮询、适配器 `safe_zero`、SDK `drive_speed(0,0,0)`；路线 B 查 ESP32 固件急停锁存与按键 |
| 低电量掉速 | 停车充电 | 记录电量现象，预留返航电量；单次上机≤10min |