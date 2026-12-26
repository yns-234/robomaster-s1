# RoboMaster S1 — Sim2Real + 真机部署准备环境

> 本目录是 4a `robomaster.avoid` 蛇形避障策略走向真机的**部署准备包**：域随机化
> 预设、ONNX 导出与校验、PC 外置大脑 / SBus 桥接骨架、真机标定清单。
> 全部为代码 / 配置 / 脚本 / 文档；**未执行任何真机、网络、串口、adb 操作**，
> 未刷 S1 固件，未发任何真机运动指令。

## 1. 思路

```
4a checkpoint（logs/.../2026-12-20_19-52-59，训练进行中，不碰）
        │  导出 actor：观测归一化烘进图，动作裁剪 [-1,1]
        ▼
  actor.onnx + layout.json（27 维观测 → 3 维 body-frame 速度）
        │  PC 桥接服务：限速 / 急停 / 心跳超时 / 日志
        ▼
  PC ──串口/UDP──▶ ESP32 固件 ──SBus 帧──▶ S1（路线 B，不改机）
        ▲
  真机标定：速度映射 / 延迟 / 打滑 / 急停距离 / 电池 → 回填 DR 区间与限速包络
```

- **路线 B（推荐，不改机）**：官方 SBus 口 + ESP32 转发。SBus 通道：ch1 底盘左右、
  ch2 前后、ch3 云台上下、ch4 云台左右、ch5 速度、ch6 模式、ch7 底盘使能。
  SBus 无回传，不能开火。
- **路线 A（破解 adb / 官方 SDK，风险高，默认禁用）**：仅步骤与占位脚本，见
  `deploy/robomaster/adb_sdk_route/README.md`。
- **路线 C（改 CAN，ROS2 全栈）**：改动最大，不在本包交付范围。

## 2. 流程

1. **DR 预设**：`train`（强随机）/ `eval`（标称）/ `robot_conservative`（真机保守）
   三档，覆盖质量惯量、阻尼摩擦、牵引、侧移效率、电机时间常数、动作延迟、IMU
   噪声/偏置、出生位姿、障碍布局、观测噪声、速度包络。
2. **导出 ONNX**：从 4a checkpoint 导出 actor，观测归一化烘进图，输出裁剪 [-1,1]；
   写 `layout.json`（观测顺序、动作 scale/clip、控制频率、网络结构）。
3. **校验**：静态图检查（签名 / opset / 动态轴）+ onnxruntime CPU 随机前向范围检查
   + 可选 checkpoint torch 逐步比对（最大差 ≤ 1e-4）。
4. **桥接骨架**：PC 服务每拍（20 Hz）取指令（键盘遥操作；4b 视觉 ONNX 接口预留），
   限速、裁剪、心跳超时、软急停，经串口/UDP 发 ESP32；固件超时/按键/看门狗 fail-safe。
5. **真机标定**：支架悬空 → 地面低速速度映射 → 延迟 → 打滑 → 急停距离 → 电池，
   记录到模板，回填桥接限速与 sim2real 区间。

## 3. 配置

### 3.1 DR 三档（`tasks/robomaster/common/sim2real.py`）

| 档位 | 用途 | 关键取值（摘要） |
|---|---|---|
| `train` | 强 DR 训练 | 质量 α ±0.10，阻尼 ×0.5–2.0，牵引 0.85–1.00，侧移 0.80–1.00，τ 0.03–0.12 s，延迟 0–3 步，陀螺噪声 ±0.05 rad/s，偏置 ±0.02 |
| `eval` | 标称评测 | 全部坍缩标称，延迟 0、偏置 0，与 `play=True` 一致 |
| `robot_conservative` | 真机保守演练 | 扰动收窄，包络 vx ±0.35 / vy ±0.28 / wz ±1.0，延迟 0–2 步 |

接入补丁建议（**未改训练文件**，见模块 docstring）：在 `tasks/robomaster/avoid/env_cfg.py`
训练分支内取 `get_profile("train")`，替换现有写死的区间与延迟上限；事件层质量/阻尼
用 `dr_event_params(profile)` 返回值填 `EventTermCfg.params`。

### 3.2 桥接配置（`deploy/robomaster/bridge/config.example.json`）

- `transport`：`serial` / `udp`；串口 `port/baud`，UDP `ip/port`。
- `control_hz=20.0`（对齐仿真 `CONTROL_DT_S=0.05s`）；`heartbeat_timeout_s=0.25`。
- `limits`：真机保守包络；首次上机取更慢值（vx ≤ 0.20，vy ≤ 0.15，wz ≤ 0.60）。
- `policy.onnx_path / layout_path`：4b 视觉策略预留，留空=纯键盘遥操作。

### 3.3 SBus 通道（PC ↔ ESP32 协议行）

```
C,ch1,ch2,ch3,ch4,ch5,ch6,ch7,estop\n     通道值 172–1811，中位 991
```

| 通道 | 含义 | 通道 | 含义 |
|---|---|---|---|
| ch1 | 底盘左右 vy（左正） | ch5 | 速度 0..1 |
| ch2 | 前后 vx（前正） | ch6 | 模式（占位） |
| ch3 | 云台上下 pitch | ch7 | 底盘使能（1811/172） |
| ch4 | 云台左右 yaw | | |

## 4. 运行命令

> 仓库根目录，Python 用 `.venv-sim\Scripts\python.exe`。GPU 正被 4a 训练占用期间，
> 只跑 CPU 静态检查 / ONNX CPU 比对；需要 GPU 或真机的命令见第 7 节待办。

### 4.1 DR 预设自查（CPU，无训练）

```powershell
.venv-sim\Scripts\python.exe tasks\robomaster\common\sim2real.py
```

### 4.2 导出 ONNX（CPU 前向；env 构建在 CPU 完成）

```powershell
.venv-sim\Scripts\python.exe tools\robomaster\export_onnx_avoid.py `
  --checkpoint logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_100.pt `
  --out "D:\robomaster project\exports\robomaster_sim2real\avoid_onnx" `
  --device cpu
```

产物：`actor.onnx`、`layout.json`、`README.md`、checkpoint 副本。

### 4.3 ONNX 校验（CPU）

```powershell
# 仅静态图 + CPU 随机输入范围检查
.venv-sim\Scripts\python.exe tools\robomaster\validate_onnx_avoid.py `
  --onnx "D:\robomaster project\exports\robomaster_sim2real\avoid_onnx\actor.onnx" `
  --layout "D:\robomaster project\exports\robomaster_sim2real\avoid_onnx\layout.json"

# 附 checkpoint 做 torch 逐步比对（CPU 前向，不训练）
.venv-sim\Scripts\python.exe tools\robomaster\validate_onnx_avoid.py `
  --onnx ...\actor.onnx --layout ...\layout.json `
  --checkpoint logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_100.pt
```

### 4.4 桥接干跑（不开串口/UDP，CPU 自检）

```powershell
.venv-sim\Scripts\python.exe deploy\robomaster\bridge\s1_bridge.py `
  --config deploy\robomaster\bridge\config.json --dry-run
```

真机桥接（先支架悬空，再地面）：去掉 `--dry-run`，串口模式先 `pip install pyserial`。

### 4.5 标定记录

```powershell
# 生成空模板
.venv-sim\Scripts\python.exe tools\robomaster\calibrate_s1.py init-template --out my_calibration.json

# 分析桥接日志，生成标定骨架
.venv-sim\Scripts\python.exe tools\robomaster\calibrate_s1.py analyze `
  --log logs\robomaster_s1\bridge\bridge_<时间戳>.jsonl --out my_calibration.json
```

## 5. 安全检查清单（上机前逐项打勾）

- [ ] ONNX 校验全部通过：形状/范围/torch 比对一致。
- [ ] ESP32 固件已烧录；上电默认 fail-safe（中位 + ch7 失能）。
- [ ] 场地清空杂物，四周 ≥ 1 m 余量；地面平整干燥不滑。
- [ ] 三重急停就绪：键盘 Space、ESP32 按键、机身断电开关。
- [ ] 电池 ≥ 80%，记录起始电量；单次上机 ≤ 10 min。
- [ ] 桥接限速为首次慢值；未武装/未接线/未标定前不 ARM。
- [ ] 支架悬空先核对方向与符号（前/左/逆时针），再上地面。
- [ ] 唯一一台 S1：路线 A 破解未启用；任何改动可回滚。

## 6. 交付文件清单（绝对路径）

### 6.1 域随机化（新增模块，未改训练文件）

| 绝对路径 | 作用 |
|---|---|
| `D:\robomaster project\jumper-main\jumper-main\tasks\robomaster\common\sim2real.py` | 三档 DR 预设（train/eval/robot_conservative）、动作/事件参数翻译、Markdown 描述、静态自查 |

### 6.2 ONNX 导出与校验

| 绝对路径 | 作用 |
|---|---|
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\export_onnx_avoid.py` | 从 4a checkpoint 导出 actor ONNX（观测归一化烘进图、动作裁剪 [-1,1]），写 layout.json/README/副本 |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\validate_onnx_avoid.py` | 静态图检查（签名/opset/动态轴）+ CPU 随机前向范围检查 + 可选 torch 逐步比对；动态 batch 说明 |

### 6.3 PC 外置大脑 / SBus 桥接

| 绝对路径 | 作用 |
|---|---|
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\s1_bridge.py` | 桥接主服务：指令循环、保护层、JSONL 日志、键盘遥操作、4b 策略接口预留 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\sbus_link.py` | 传输层抽象（串口/UDP/空传输）、body→SBus 通道映射、协议编码、心跳判断 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\config.example.json` | 示例配置（传输、限速、心跳、策略预留） |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\requirements.txt` | 桥接 Python 依赖（pyserial） |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\bridge\README.md` | 桥接架构、配置、键盘、安全底线、4b 接入点 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\esp32_sbus\platformio.ini` | ESP32 PlatformIO 工程定义 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\esp32_sbus\src\main.cpp` | ESP32 固件：SBus 帧编码、失联超时/上电延迟/按键急停/看门狗、双重裁剪 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\esp32_sbus\README.md` | 接线表、协议、构建烧录、安全机制、已知限制 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\adb_sdk_route\README.md` | 路线 A 步骤、风险、启用前确认清单（默认禁用） |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\adb_sdk_route\sdk_bridge_stub.py` | 路线 A 占位脚本：不连真机、不执行 adb，打印检查清单后退出 |

### 6.4 真机标定

| 绝对路径 | 作用 |
|---|---|
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\CALIBRATION.md` | 标定步骤、安全边界、预期指标、故障处置 |
| `D:\robomaster project\jumper-main\jumper-main\deploy\robomaster\calibration_template.json` | 标定记录模板（方向符号/速度映射/延迟/打滑/急停/电池/采用限速） |
| `D:\robomaster project\jumper-main\jumper-main\tools\robomaster\calibrate_s1.py` | 解析桥接 JSONL 日志，汇总命令侧统计，生成标定记录骨架 |

### 6.5 总入口

| 绝对路径 | 作用 |
|---|---|
| `D:\robomaster project\exports\robomaster_sim2real\README.md` | 本文件 |

## 7. 已做验证 / 待验证项

### 已做（CPU，未碰 GPU 长任务、未碰真机）

- `sim2real.py`：三档预设区间合法性静态自查通过，Markdown 摘要正常生成。
- 三个 Python 脚本 `py_compile` 通过；依赖版本：Python 3.12.16、torch 2.11.0+cu128、
  onnx 1.24.0、onnxruntime 1.32.0。
- ONNX 骨架空跑：随机小 MLP 导出 → 图签名/opset/动态轴检查 → CPU 16 组随机前向，
  输出有限且全部落在 [-1,1]（harness 通过）。
- 桥接骨架空跑：通道映射（中位/使能/失能/裁剪）、未武装 fail-safe、JSONL 日志、
  协议行格式全部通过（harness 通过）。
- 标定骨架空跑：40 步模拟日志解析、统计汇总、模板填充通过（harness 通过）。

### 待 GPU / 真机验证（本环境未执行）

- [ ] 用 4a 最终 checkpoint 跑 `export_onnx_avoid.py`，完成 ONNX↔torch 逐步比对
      （最大差 ≤ 1e-4）与真机契约核对。
- [ ] ESP32 固件在装有 PlatformIO + ESP32 Arduino Core v3.x 的环境编译/烧录；
      本仓库无工具链，固件仅语法级自查，未实际编译。
- [ ] 串口模式需先 `pip install pyserial`；桥接真机首跑先支架悬空。
- [ ] 真机标定：速度映射、延迟、打滑、急停距离、电池行为需现场测量回填。
- [ ] 4b 视觉 ONNX 策略接入：观测补齐、推理循环、真机观测分布核对。

## 8. 风险与边界

- **唯一一台 S1**：任何破解/刷机操作有变砖、失保风险；路线 A 默认禁用，启用前必须
  用户本人确认并完成可回滚准备。
- **SBus 无回传**：电量、碰撞、实际速度 PC 读不到，仿真到真机的偏差只能靠标定与
  保守限速兜底；策略不可控时以急停为准。
- **4a 观测含教师特权量**：障碍/目标/走廊状态真机不可直接测量，4b 视觉模型落地前，
  真机只能键盘遥操作，不能跑自主避障。
- **训练进行中**：4a 相关文件（`tasks/robomaster/avoid/*`、`common/mdp/avoid.py`、
  `common/scene_obstacles.py`、`common/ppo.py`、`common/constants.py`、
  `tools/robomaster/eval_avoid.py`、`make_avoid_report.py`、`avoid_live_dashboard.py`、
  `scripts/*`、`rl/mjlab/*`、`rl/rsl_rl/*`）本次**一律未改动**；DR 扩展全部放在新模块
  `sim2real.py`，接入以补丁建议形式给出。
- **ONNX 固定 batch=1**：如需批量推理，按 `validate_onnx_avoid.py` 末尾说明改动态轴
  后重新导出并重跑校验。

---

## 9. 实际执行结果（2026-12-20 20:24，已用最终 checkpoint 完成）

4a v2.6 最终模型 `logs\robomaster_s1\robomaster.avoid\2026-12-20_19-52-59\model_799.pt` 已导出并校验：

- 导出命令：`tools\robomaster\export_onnx_avoid.py --checkpoint ...\model_799.pt --out exports\robomaster_sim2real\avoid_onnx --device cpu`
  → 产物 `actor.onnx`（191.6 KB，输入 [1,27] → 输出 [1,3]，opset 18）、`layout.json`、`model_799.pt` 副本、`README.md`；
  导出时与 torch 策略最大差 **0.00e+00**（裁剪后），全部落在 [-1,1]。
- 校验命令：`tools\robomaster\validate_onnx_avoid.py --onnx ...\actor.onnx --layout ...\layout.json --checkpoint ...\model_799.pt`
  → 静态图签名/无动态轴/无外部数据通过；onnxruntime CPU 32 组随机输入有限且在 [-1,1]；与 torch 确定性策略逐步比对
  **最大差 ≤1e-4，全部通过**（输出保存于 `avoid_onnx\validation.txt`）。
- DR 三档自查：`tasks\robomaster\common\sim2real.py` 运行通过（摘要保存于 `dr_profiles.md`）。
- 修复记录：`validate_onnx_avoid.py` 直接作为脚本运行时 `from tools.robomaster...` 缺少仓库根路径，
  已在文件头把仓库根加入 `sys.path`。
- 仍未执行/未验证：ESP32 固件编译烧录（无 PlatformIO 工具链）、真机串口/UDP 桥接、真机标定；
  路线 A（adb/破解）保持默认禁用，未执行任何真机或 adb 命令。
