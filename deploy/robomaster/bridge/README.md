# S1 PC 外置大脑桥接服务（路线 B）

PC 作为"外置大脑"：每拍（默认 20 Hz）取得指令（键盘遥操作，或后续接入 4b 视觉
ONNX 推理循环），经限速 / 裁剪 / 心跳保护 / 软急停后，串口或 UDP 发给 ESP32 固件，
由固件编码 SBus 帧送进 S1。

```
[键盘 / 4b ONNX 策略]
        │  BodyCommand(vx, vy, wz, gp, gy, speed, mode, enable, estop)
        ▼
[s1_bridge.py]  限速包络 + fail-safe + 心跳超时 + JSONL 日志
        │  文本行协议 C,ch1,...,ch7,estop
        ▼
[sbus_link.py]  归一化 → SBus 通道 [172,1811]
        │  serial / UDP
        ▼
[ESP32 固件]  超时/按键/看门狗 fail-safe → SBus 帧 → S1
```

## 文件

| 文件 | 作用 |
|---|---|
| `s1_bridge.py` | 桥接主服务：指令循环、保护层、日志、键盘遥操作、策略接口预留 |
| `sbus_link.py` | 传输层抽象（串口 / UDP / 空传输）、通道映射、协议编码、心跳判断 |
| `config.example.json` | 示例配置；复制为 `config.json` 后按真机改串口与限速 |

## 配置（`config.json`）

- `transport`：`serial`（USB 接 ESP32）或 `udp`（ESP32 连 S1 热点 / 自身 AP）。
- `serial.port / baud`：ESP32 串口号与波特率（固件串口 115200）。
- `udp.ip / port`：ESP32 地址与端口。
- `control_hz`：控制频率，默认 20 Hz（与仿真 `CONTROL_DT_S=0.05s` 对齐）。
- `heartbeat_timeout_s`：指令心跳超时，超时归零失能（默认 0.25 s）。
- `limits`：真机保守包络 `vx / vy / wz`（m/s, rad/s），对应 sim2real
  `robot_conservative` 档；**首次上机取更慢值**。
- `policy.onnx_path / layout_path`：4b 视觉 ONNX 策略预留，留空=纯键盘遥操作。

## 运行

```bash
# 依赖（串口模式需要 pyserial；UDP 模式用标准库）
pip install pyserial

# 干跑：不开串口/UDP，只跑状态机与日志（CPU 自检，不碰真机）
python deploy/robomaster/bridge/s1_bridge.py \
  --config deploy/robomaster/bridge/config.json --dry-run

# 真机桥接（先支架悬空，再地面；详见 ../CALIBRATION.md）
python deploy/robomaster/bridge/s1_bridge.py \
  --config deploy/robomaster/bridge/config.json
```

## 键盘

| 键 | 动作 |
|---|---|
| W / S | 前进 / 后退（vx） |
| A / D | 左移 / 右移（vy） |
| Q / E | 左转 / 右转（wz，逆时针为正） |
| Space | 软急停（锁存） |
| C | 清除急停（确认安全后） |
| Enter | ARM / 失能切换 |
| Ctrl+C | 退出（退出时自动发归零失能包） |

## 安全底线

- 默认失能，必须显式 ARM；未上电/未接线/未标定前不要 ARM。
- 软急停锁存，必须手动清除；超时、异常、未武装一律归零失能。
- 本服务**不连**官方 SDK（40923 默认不通）；**不发**开火指令；SBus 无回传，
  真机电量/碰撞/实际速度 PC 读不到。
- 限速表首次上机建议：vx ≤ 0.20 m/s，vy ≤ 0.15 m/s，wz ≤ 0.6 rad/s；
  确认方向、符号、延迟后再逐步放到保守包络。

## 4b 视觉模型接口预留

`PolicyHook.infer(observation) -> BodyCommand` 是策略接入点。接入 4b ONNX 时：

1. 按 `layout.json` 顺序拼观测（与 `export_onnx_avoid.py` 契约一致）；
2. onnxruntime CPU 单条推理，输出裁剪 [-1,1]；
3. 按 `action.scale / clip_after_scale` 映射成物理速度；
4. 真机不可测的项（障碍相对位姿/目标方向/走廊状态）由视觉模型或定位模块补齐。

当前 `OnnxVisionPolicyHook` 为占位实现，调用即报 `NotImplementedError`。

## 日志

每拍写 JSONL 到 `log_dir`（默认 `logs/robomaster_s1/bridge/bridge_<时间戳>.jsonl`），
字段：`ts, source, reason, vx, vy, wz, enable, estop, channels`。标定脚本读取
这些日志计算速度映射、延迟等指标（见 `../../tools/robomaster/calibrate_s1.py`）。
