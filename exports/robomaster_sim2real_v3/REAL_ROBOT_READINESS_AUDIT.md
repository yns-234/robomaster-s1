# RoboMaster S1 真机上线就绪审计（2026-12-21 15:49 最终复核）

> 本报告只针对“电脑端 → 真车”部署链路。**本次没有连接真车、没有操作 adb/串口、没有烧录固件、没有发送任何真实运动指令**；所有“通过”均指离线验证（假 SDK / 合成帧 / 静态检查 / ONNX CPU 前向）。

## 0. 一句话结论

**电脑端软件链路已经补齐并能离线跑通全部模式；但真车端仍是 0 验证，不能说“现在连上真车就一定流畅实现全部功能”。** 现在具备的是：一旦你在场按 `CALIBRATION.md` 开通 SDK、打开门控，就可以用统一入口 `deploy/robomaster/run_s1.py` 按“只读体检 → 支架标定 → 低速小场地 → 策略模式”逐步上机，而不是连上之后“什么都不会”。

- 离线审计：**42/42 项 PASS**（`real_robot_ready_report.json`，15:49:06）
- 官方 SDK 离线契约检查：**18/18 PASS**（`.venv-s1` 中核对 `robomaster==0.1.1.68` 签名 + 真实 `conn.request_connection` sta 分支用桩替换网络，未联网；`real_sdk_contract.json`）
- 离线单测/集成测试：**29/29 通过**（`.venv-sim`：`offline_tests.json`，12.1s，15:49:06；`.venv-s1` 真机环境：`offline_tests_venv_s1.json`，13.5s，15:46:30）
- 真机隔离环境：已建 `.venv-s1`（Python 3.8.20 + 官方 `robomaster==0.1.1.68` + numpy 1.23.5/opencv-python 4.10.0.84/onnxruntime 1.19.2/onnx 1.16.2/pyserial 3.5/Pillow 10.4.0），导入探测通过
- 体检：**PASS=18 / WARN=2 / FAIL=0**（`doctor_report.json`，15:46:03；WARN 为未安装官方 `robomaster` SDK 于 `.venv-sim` [故意隔离]、ESP32 固件未编译烧录；`.venv-s1 --real` 下 robomaster 为 PASS，仅门控预期 FAIL=2）
- 真车实测：**0 项**（`hardware_verified=false`）

## 1. 这次补齐/修正了什么（按文件，绝对路径，类型）

### 1.1 新增（Python 运行时与测试/审计）
| 文件 | 作用 |
|---|---|
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\run_s1.py` | 唯一入口：`doctor` / `live-check` / `drive`（默认干跑；真机需 `--real` 且配置门控） |
| `...\deploy\robomaster\runtime\protocols.py` | `Telemetry` / `RobotAction` / `SafetyOutput` 统一契约 |
| `...\deploy\robomaster\runtime\safety.py` | `SafetyGuard`：首次调用不死锁、相邻拍 >250ms 判 `loop_stalled`、默认失能、显式 ARM、急停锁存/清除后需重 ARM、限速、云台步长/速率限幅、遥测失效/非有限值锁存 |
| `...\deploy\robomaster\runtime\keyboard.py` | Windows `GetAsyncKeyState` 真实按下/松开轮询（修复旧版按一次永久前进/无释放），Space/C/Enter/X 边沿单次消费 |
| `...\deploy\robomaster\runtime\adapters.py` | `DryRunAdapter`；路线 A `RealSdkAdapter`（真实 SDK 初始化/连接常量归一化/遥测订阅/相机短超时取流/底盘 drive_speed/云台位置闭环 drive_speed 或带在途保护的 moveto/零速/急停/断开）；路线 B `SbusEsp32Adapter`（串口/UDP/可选 USB 相机，禁发绝对云台/无相机明确报错） |
| `...\deploy\robomaster\runtime\policies.py` | `TeleopPolicy`（松开归零、无有效遥测不盲发绝对云台）、`VisionAvoidPolicy`、`GimbalTrackPolicy`（要求遥测+相机）、`LowDimExternalPolicy`（外部观测 JSON 过期拒动）、`build_policy` 路线能力校验 |
| `...\deploy\robomaster\runtime\app.py` | 20Hz 主循环、只读 `live-check`（不 ARM、零速断开、真实帧截图、`ready` 判定）、JSONL 日志+summary、预热期相机/遥测未就绪不误锁急停、ARM 中故障立即锁存急停 |
| `...\deploy\robomaster\runtime\doctor.py` | 只读体检：依赖、配置门控、4 个 ONNX CPU 前向、固件结构、串口枚举、可选 TCP 探测 192.168.2.1:40923 |
| `...\deploy\robomaster\s1_menu.py` / `s1_menu.bat` | 中文编号一键菜单（医检/离线测试/3 个干跑/真机 live-check/真机 teleop/gimbal/vision）；真机固定用 `.venv-s1`，缺失时明示不回退到仿真环境；`s1_menu.bat` 为 ASCII+CRLF，双击可用 |
| `...\tools\robomaster\export_gimbal_onnx.py` | 导出云台跟踪 single/stack2 ONNX + layout + parity 报告 |
| `...\tools\robomaster\test_real_robot_offline.py` | 26 项离线单测/集成/子进程端到端测试（安全层、键盘、Teleop、假 SDK 全链路、ONNX、会话级预热/ARM/故障锁存、CLI、固件静态、底盘三轴符号可配） |
| `...\tools\robomaster\validate_real_robot_ready.py` | 本报告生成器：py_compile + 安全不变量 + doctor + 离线测试 + 云台导出核对 + 菜单检查 + `.venv-s1` 导入探测 + 诚实就绪矩阵 |

### 1.2 修改（均在 2026-12-21 15:0x–15:33；旧版备份在 `deploy\robomaster\_backups\20261221_pre_realready\`）
| 文件 | 改动 |
|---|---|
| `...\deploy\robomaster\bridge\sbus_frame.py` | 修正为标准 SBus 25 字节帧：footer 固定 `0x00`，去掉错误的整帧 checksum；decode 校验 0x0F/0x00；自测更新 |
| `...\deploy\robomaster\bridge\onnx_policy.py` | `VisionOnnxHook` 自动缩放/颜色兼容；新增 `GimbalOnnxHook`（224×126、单帧/双帧堆叠、proprio 归一化、限位+27°/拍步长）；`--self-test` 覆盖 720p 视觉与 360p 云台 |
| `...\deploy\robomaster\bridge\s1_bridge.py` | 旧入口改为薄包装，委托 `runtime.app.drive_session`，修复旧死锁/键盘/策略永远 Null 占位 |
| `...\deploy\robomaster\adb_sdk_route\sdk_bridge.py` | 从“调用即抛异常占位”改为委托 `RealSdkAdapter`：`--dry-run` 不 import SDK；`--connect --allow-real-hardware` 只读探测（门控/零速断开）；完整控制走 `run_s1.py` |
| `...\deploy\robomaster\bridge\config_v2.json` | 增加云台安全包络、策略模型路径（含 lowdim observation_file）、路线 A 相机/颜色/遥测/速度低通/云台符号/范围/moveto 速度、底盘三轴 SDK 符号（均默认 1.0）；默认门控仍关闭 |
| `...\deploy\robomaster\runtime\adapters.py`（后续复核修订） | 增补 `chassis_vx_sdk_sign` / `chassis_vy_sdk_sign` / `chassis_wz_sdk_sign` 三轴可配符号（默认 1.0，架空标定某轴相反时改为 -1.0）；遥测回调兼容多位置参数与单 tuple 参数（应对 SDK 版本回调差异）；订阅改为位置参数调用 |
| `...\deploy\robomaster\runtime\app.py`、`policies.py`、`keyboard.py`、`safety.py`、`protocols.py`、`doctor.py`、`run_s1.py` | 统一入口与运行时组件（见 1.1 表格） |
| `...\deploy\robomaster\s1_menu.py`、`s1_menu.bat`、`calibration_template.json`、`bridge\requirements.txt` | 一键菜单、标定模板补充路线/门控/轴方向项、依赖清单补全（numpy/onnx/onnxruntime/opencv/pyserial/Pillow） |
| `...\deploy\robomaster\esp32_sbus\src\main.cpp` | 非阻塞串口逐字符解析；`SERIAL_8E2` 反相；SBus footer 0x00 无 checksum；loop 检查 `estopFlag/estopLatched/buttonStop/stale/armDelay`；急停锁存需物理键松开+连续≥100ms 合法失能包才解除；看门狗兼容 Core 2.x/3.x；7ms 持续发安全帧 |
| `...\deploy\robomaster\README_v2.md`、`CALIBRATION.md`、`esp32_sbus\README.md`、`adb_sdk_route\README.md`、`D:\robomaster project\docs\真机适配层设计_RoboMasterS1_v1.md` | 按当前实现与未验证状态重写/更新（旧 README/CALIBRATION 已有备份） |
| `...\.venv-sim` 环境 | 用 `uv pip install` 安装 `opencv-python-headless==5.1.0.95`、`pyserial==3.5`（原 `.venv-sim` 缺 cv2/pyserial，导致 doctor 报 FAIL 且 USB 相机/串口代码不可运行）；**未安装 robomaster SDK**（保持 `.venv-sim` 与真机隔离） |
| `...\.venv-s1` 环境（新建） | 官方 `robomaster==0.1.1.68` wheel 仅支持 cp36–cp38（3.9/3.12 解析直接失败），故用 uv 下载 CPython 3.8.20 建隔离环境并安装 `robomaster==0.1.1.68`、`numpy==1.23.5`、`opencv-python==4.10.0.84`、`onnxruntime==1.19.2`、`onnx==1.16.2`、`pyserial==3.5`、`Pillow==10.4.0`；`.venv-s1` 下离线测试 29/29 通过 |
| `D:\robomaster project\exports\robomaster_sim2real_v3\gimbal_track_onnx_single|stack2\` | 新增导出产物 `actor.onnx`、`layout.json`、`export_report.json` |

### 1.4 安装官方 SDK 后按真实源码核对/修复的连接与控制问题（关键）

1. **`initialize(conn_type="sta")` 连接常量身份比较**：官方 `robomaster/conn.py` 的 `SdkConnection.request_connection` 用 `if conn_type is CONNECTION_WIFI_STA`（`is` 而非 `==`）；从 JSON 配置读出的普通 str 与模块常量不是同一对象（实测 `id` 不同、`is` 为 False），会跳过 sta 分支导致连接失败。已在 `_load_real_sdk` 导入 `robomaster.conn`，`connect()` 把配置字符串归一化为 SDK 自带的 `conn.CONNECTION_WIFI_STA/AP/USB_RNDIS` 常量对象再传入；`robot.initialize` 返回 `False` 时抛错并关闭清理；失败路径均已加单测。
2. **云台 `moveto` Action 队列冲突**：官方 `gimbal.moveto` 创建 `GimbalMoveAction` 交给 `ActionDispatcher`，若上一条同目标 action 未完成，再次 `send_action` 会抛 `Robot is already performing action(s)`，20Hz 连续位置跟踪会中断/报错。已将 `config_v2.json` 默认 `gimbal_command_mode` 改为 `position_closed_loop`：用 `sub_angle` 当前角度 + `gimbal.drive_speed` 做 20Hz 比例位置闭环（`gimbal_position_kp=8.0`、死区 0.5°、速度上限 180°/s，无有效/过期遥测拒绝并零速回退）；保留的 `position` 模式也加在途 action 保护（未完成不重复提交）。新增正/反 sign、死区、遥测过期测试。
3. **相机流启动与读帧**：实际 `robot.camera` 为 `EPCamera`，`start_video_stream(display=True, resolution="720p")` 接受 `"360p"` 字符串并返回 bool——`start_video_stream` 返回 `False` 现在会抛 `RuntimeError` 而不是假连接；`read_cv2_image(timeout=0.1, strategy="newest")` 改为短超时+取最新帧，避免默认 3s 阻塞 20Hz 主循环（对无参假 SDK 有 TypeError 回退）。
4. **回调与配置**：`sub_angle/sub_attitude` 仍兼容多位置参数与单 tuple 参数；`chassis_vx/vy/wz_sdk_sign` 三轴符号可配。

### 1.3 明确未改动的来源
- 仿真训练/评估核心：`wt_model.py`、`wt_terrain.py`、`wt_scenes.py`（S6 由 Organizer 负责，不在真机改动范围）、`wt_encoder.py`、`wt_common.py`、`train_appearance_encoder.py`、`probe_world_track.py`、`encoder.pt`、所有 XML/assets/eval 脚本。
- 旧 5 场景正式产物与 `*_old_baseline`、冻结 dual 源 `run_world_scene_frozen_dual_1425.py` / `wt_vision_frozen_dual_1425.py`。
- 旧 `tools\robomaster\validate_offline.py` 未改；仍可运行，但其“firmware compile status FAIL”是诚实提示（无 PlatformIO），新审计已替代其作为上线准入门禁。

## 2. 验证证据（可复核）

| 项目 | 结果 | 证据文件 |
|---|---|---|
| 就绪审计 | 42/42 PASS，software_offline_passed=true，hardware_verified=false（15:49:06） | `exports\robomaster_sim2real_v3\real_robot_ready_report.json` |
| 官方 SDK 契约 | 18/18 PASS：真实类签名 + `conn.request_connection` sta 分支（远程 192.168.2.1:20020、代理 30030、握手本地 IP），network_opened=false | `exports\robomaster_sim2real_v3\real_sdk_contract.json` |
| 离线测试（仿真/离线环境） | 29/29 通过（run=29 failures=0 errors=0，12.1s） | `exports\robomaster_sim2real_v3\offline_tests.json` |
| 离线测试（真机隔离环境） | 29/29 通过（`.venv-s1`，13.5s，含官方 robomaster 导入路径） | `exports\robomaster_sim2real_v3\offline_tests_venv_s1.json` |
| 体检 | PASS=18 WARN=2 FAIL=0；WARN=robomaster 未安装于 sim、固件未编译（15:46:03） | `exports\robomaster_sim2real_v3\doctor_report.json` |
| 真机环境体检 | `.venv-s1 --real`：robomaster PASS；仅 `allow_real_hardware=false`/`route_a.enabled=false` 两项门控预期 FAIL，无其他 FAIL | `exports\robomaster_sim2real_v3\doctor_report_venv_s1_real.json` |
| 菜单与自检 | `s1_menu.bat` 经 cmd 启动实测正常退出（现已自动用 `.venv-s1` 启动，显示 `.venv-s1 OK`）；`s1_menu.py` 输入 1 导出路径已修正并实测 rc=0；`sbus_frame.py --self-test` 通过；`onnx_policy.py --self-test` 的 lowdim/vision/gimbal-single/gimbal-stack2 全部通过（CPU，未连真机） | 终端输出 + 上述 JSON 报告 |
| 云台 ONNX single | onnx.checker 通过；torch vs ORT max_abs=1.19e-7；输入 image[batch,3,126,224]+proprio[batch,6]→action[batch,2] | `exports\robomaster_sim2real_v3\gimbal_track_onnx_single\export_report.json` |
| 云台 ONNX stack2 | max_abs=2.98e-7；image[batch,6,126,224] | `...\gimbal_track_onnx_stack2\export_report.json` |
| 端到端干跑 | `teleop` 30 步、`vision_onnx` 30 步、`gimbal_onnx` 24 步、`live-check` 干跑、`s1_bridge --dry-run`、`sdk_bridge --dry-run` 全部 exit 0；强制 `--real`（门控关）与路线 B `transport=null` 均被拒绝 | 测试输出与 `logs\robomaster_s1\bridge\runtime_*.jsonl/.summary.json` |
| 会话级回归 | 预热 3 拍相机/遥测未就绪：保持 SAFE 不锁急停；Enter ARM 后 3 拍 ARM；ARM 中相机故障立即锁存 ESTOP 并持续 | `offline_tests.json`（test_real_session_prearm_warmup_then_arm_and_estop_on_fault） |
| 假 SDK 全链路 | 设置 `LOCAL_IP_STR=""`/`ROBOT_IP_STR="192.168.2.1"`、`initialize(conn_type="sta")`、`set_robot_mode(FREE)`、chassis/gimbal 订阅、相机 BGR→RGB、`drive_speed` z 用 deg/s、`moveto` 符号/限位/去重、失能零速、断开清理；假 SDK 无 blaster 对象仍全程工作（证明不发开火） | 同上（AdapterTests） |

> 旧 `validate_offline.py` 的输出另存 `validate_offline_after_realready.json`：py_compile/JSON/SBus/两 ONNX/固件结构/路线 A dry-run 均 PASS，唯一 `[FAIL] firmware compile status` 是未装 PlatformIO/未编译的诚实提示（exit=0）。

## 3. 到底够不够上真机？分项判定

| 维度 | 状态 | 说明 |
|---|---|---|
| 电脑端控制主链路（路线 A） | **离线完成** | 连接/取流/遥测/底盘/云台/键盘遥操作/两个策略/云台跟踪/只读体检/日志/急停均已实现；假 SDK 全链路通过 |
| 路线 A 真机实测 | **未做（阻塞）** | S1 尚未开明文 SDK，40923 未监听，未接车，未取到真实相机帧 |
| 遥操作 | **离线完成** | 全向移动+转向+云台；松开归零；默认失能；Space 锁存急停；ARM 中相机/策略失效自动锁存 |
| 4b 视觉避障 ONNX | **部分（缺 sim2real）** | 推理+安全层闭环离线通过；真实光照/地面打滑/相机域差未验证 |
| 云台跟踪 ONNX | **部分（精度未达标）** | 部署接口/parity/限幅通过；20 场评估学生 **5.302°（stack2）/5.341°（single）> 4° 目标**；真机未验证 |
| 4a 低维避障 ONNX | **部分（缺外部观测）** | 需外部定位/感知写 27 维观测 JSON；真机无特权量；过期拒动 |
| 路线 B SBus+ESP32 | **部分（未编译烧录）** | 帧格式/8E2/固件安全锁存静态修正通过；未编译未烧录；**无 wz 转向通道**、ch6 模式编码占位、无回传/无内置相机 |
| 标定/文档/体检 | **离线完成** | `README_v2.md`、`CALIBRATION.md`、固件/路线 A README、设计文档状态更新；`doctor`/`live-check`/审计脚本齐备 |

## 4. 哪里还不够（严格自查，不掩盖）

### 4.1 训练不到位 / 未达标
1. **云台跟踪学生精度未达 ≤4°**：最好 5.302°（stack2，20 场 64 集口径），single 5.341°；尤其 p95/max 长尾与真实相机域差未验证。当前只能算“可部署接口就绪 + 受控测试候选”，不能算精度验收通过。要真正达标需在仿真里继续训练/蒸馏（例如更长训练、增加外观/运动随机化、重训 encoder），需 GPU 时间；本次 17:00 截止前未做新增训练，避免与 S6 30 轮抢占 8GB 单卡并违反串行约束。
2. **4a 低维避障依赖特权量**：27 维观测里的 `obstacles/goal/corridor` 仿真可直接取，真机没有；必须由外部视觉/定位模块生成等价观测，当前未实现该感知前端（不伪造 GT）。所以真机自主避障的主候选应是 4b 视觉策略，4a 只作为外部观测回放接口。
3. **4b 视觉避障 sim2real 未验证**：只在仿真训练/评估，真实相机畸变、曝光、纹理、地面滑移、电机延迟未覆盖；首次上机只能在架空/低速小场地做受控验证。
4. **噪声/动力学域差**：仿真地形多为解析高度场 + kinematic carrier（无轮-地接触物理）、电机/悬挂/麦轮滑移/传感器零偏/电池热/Wi-Fi 抖动未建模；需要在标定后回填真实延迟/速度比/打滑，再决定是否重训。

### 4.2 环境/硬件未就绪（必须用户在场）
1. S1 尚未开通明文 SDK：需按路线 A 在 RoboMaster Lab 执行 `root_me()` 开 adb → 推 `upload.sh` → 重启响两声；40923 端口当前默认不通；`doctor --real --network` 可探测。
2. 真机隔离环境 `.venv-s1` 已建好并通过 29/29 离线测试与官方 SDK 导入探测（仍不在 `.venv-sim` 混装）；剩余环境未就绪项仅为真机热点/S1 明文 SDK 未开通与相机/串口硬件未接。
3. 门控默认关闭：`allow_real_hardware=false`、`route_a.enabled=false`，需按 `CALIBRATION.md` 显式打开。
4. 真实硬件参数未知：`conn_type`（记忆为 `sta`，若直连 AP 不通需实测 `ap`）、相机 `read_cv2_image` 取流稳定性/颜色、`sub_angle/sub_attitude` 回调频率、云台 `gimbal_pitch/yaw_sdk_sign`、零位/pitch 范围（官方 0.1.1.68 文档 −25..30）、闭环 kp/死区/速度实测整定、`drive_speed` 轴向、麦轮滑移、延迟、急停制动距离。
5. 路线 B 固件未编译/烧录；本机无 PlatformIO；SBus 8E2 反相电平、通道语义/ch6 模式编码、云台通道位置/速度语义均待真机核对；且没有 wz 转向通道。
6. 真机安全风险：唯一一台 S1，破解/控制不当可能变砖/失去保修/撞机；首次必须支架悬空、低速、人手可及断电。

### 4.3 本次环境补齐
- `.venv-sim` 原来缺 `cv2`（doctor FAIL，且 USB 相机/截图无法运行）和 `pyserial`（路线 B 串口不可运行）；已用 uv 安装 `opencv-python-headless==5.1.0.95`、`pyserial==3.5`，doctor 恢复 FAIL=0。
- 本机没有 PlatformIO，因此 ESP32 固件未能编译；没有真机/热点环境，因此没有做 40923 探测（只保留 `--network` 命令）。这两项不伪造结果。

## 5. 现在怎么用（最简流程）

```powershell
# 仓库根目录 D:\robomaster project\jumper-main\jumper-main
# 1) 离线自检（今天已全绿；可随时复跑）
& ".venv-sim\Scripts\python.exe" tools\robomaster\validate_real_robot_ready.py

# 2) 真机阶段（用户在场，先只读再标定；.venv-s1 已建好，直接可用）
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py doctor --real --network
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py live-check --real --seconds 8 --snapshot "D:\robomaster project\exports\robomaster_sim2real_v3\live_cam.png"
& ".venv-s1\Scripts\python.exe" deploy\robomaster\run_s1.py drive --real --mode teleop
```

具体门控修改、按键、云台符号标定、相机颜色、急停测试、路线 B 备用流程见 `deploy\robomaster\CALIBRATION.md` 与 `README_v2.md`。

## 6. 结论分级

- **可称为“电脑端离线就绪（bench-ready software）”**：是，证据为 42/42 审计 + 29/29 双环境测试 + 18/18 官方 SDK 离线契约 + doctor FAIL=0 + ONNX parity + `.venv-s1` 官方 SDK 导入通过 + 菜单/自检验证。
- **可称为“连真车必然流畅实现全部功能”**：否，真车 0 验证，且云台模型精度未达 ≤4°、4a 需外部观测、路线 B 功能不完整；必须按 `CALIBRATION.md` 做真机分级验证并据实测修参数/必要时继续训练。
- **下一步（等用户放假回家/在场时）**：① 开通 S1 明文 SDK + `.venv-s1` 下 doctor/live-check 只读打通；② 标定云台 sign/零位/相机颜色/底盘三轴符号/闭环参数；③ 支架/低速遥操作与急停；④ 先 4b 视觉避障受控测试、再云台跟踪受控测试；⑤ 将真机测得延迟/速度比/打滑回填并在后续训练中提升云台精度到 ≤4°。