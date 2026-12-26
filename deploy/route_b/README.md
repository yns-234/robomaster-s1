# 路线 B：RoboMaster S1 + ESP32（SBus 桥接）

> 目标：在**不改机、不依赖官方外部 SDK** 的前提下，用一块 ESP32 把电脑端的
> HAL 底盘/云台指令转换成标准 SBus 信号，接入 S1 运动控制器的 SBus 口。
> 本目录只包含 **CPU 代码、纯 CPU 单元测试与文档**；不含训练、GPU、MuJoCo 仿真运行。

## 1. 背景与边界（先读）

- DJI **未为 S1 公开发布外部 SDK**；S1 仅在 RoboMaster App 的 RoboMaster Lab 内编程。
  来源：<https://robomaster-dev.readthedocs.io/zh-cn/latest/introduction.html>
- S1 官方提供 **6 个 PWM 口 + 1 个 SBus 口**，可外接接收机或开发板，经 SBus 协议操控
  底盘与云台。SBus 链路**无回传**（读不到轮速/IMU/云台角度）。
  来源：<https://bbs.dji.com/pro/detail?tid=233744>
- S1 仅使用 **ch1–ch7**，通道定义固定；ch8–ch16 在本固件中固定中位 1024。
  来源：<https://bbs.dji.com/pro/detail?tid=233471>
- 本路线**硬性禁止任何开火/水弹指令**；代码中不存在发射通道路径。

## 2. 目录结构

```
deploy_route_b/
├── README.md                         # 本文件
├── firmware/
│   └── esp32_sbus_bridge/
│       ├── esp32_sbus_bridge.ino    # ESP32 固件：收串口帧 → 组 25 字节 SBus 帧 → 14ms 周期发出
│       └── config.h                  # 串口/引脚/failsafe/通道阈值集中配置（占位默认值）
├── pc_adapter/
│   ├── __init__.py
│   ├── sbus_protocol.py              # SBus 编解码（纯 CPU，无硬件）
│   ├── bridge.py                     # HAL→SBus 映射 + 限幅 + 心跳/failsafe 锁存
│   ├── serial_runner.py              # 串口接线层（pyserial 懒加载，仅真机用）
│   └── configs/
│       └── route_b_default.json      # 保守限位包络 + 串口/固件参数
└── tests/
    └── test_sbus_bridge.py           # 纯 CPU 单测：帧编解码/限幅/failsafe/心跳/急停
```

## 3. SBus 通道映射（S1 固定，待台架标定符号）

| 通道 | 功能 | 说明 |
|---|---|---|
| ch1 | 底盘左右（strafe） | 比例速度 |
| ch2 | 底盘前后（forward/back） | 比例速度 |
| ch3 | 云台上下（pitch） | **仅比例控制速度**，不控位置 |
| ch4 | 云台左右（yaw） | 比例速度 |
| ch5 | 速度档 | 三档：慢 / 中 / 快（占位通道值，待校准） |
| ch6 | 运动模式 | 云台+底盘模式 / 自由模式（占位值，待校准） |
| ch7 | 底盘使能 | 开 = 可移动，关 = 不可移动 |
| ch8–ch16 | 未使用 | 固定中位 1024 |

SBus 电气/帧格式：100000 baud、8 数据位、偶校验、2 停止位、**反相**；
帧长 25 字节：`0x0F` 头 + 16 通道 ×11 bit + 标志字节 + `0x00` 尾。

## 4. 硬件接线（示意，上电前断电操作）

| S1 SBus 口 | 信号 | ESP32 | 备注 |
|---|---|---|---|
| 信号 | SBus 数据 | ESP32 TX（默认 GPIO17，可改 `config.h`） | 需反相；核心不支持时外加反相电路 |
| 5V | 供电 | 5V 引脚（或独立供电，共地） | 电流/电压以真机与电机负载为准 |
| GND | 地 | GND | 必须共地 |

> 接线方向、引脚电平、是否由 S1 5V 给 ESP32 供电，均需在**架空状态**下逐项确认。
> 未确认前不要在地面带载上电。

## 5. 固件烧录

1. 安装 Arduino IDE 或 PlatformIO，选 ESP32 开发板。
2. 打开 `firmware/esp32_sbus_bridge/esp32_sbus_bridge.ino`，按需在 `config.h` 改 TX 引脚/串口参数。
3. 编译并烧录。固件默认：PC 串口 115200；SBus 100000 反相；帧周期 14 ms；失联 150 ms 进 failsafe。

> 不同 ESP32 Arduino 核心的串口反相 API 有差异；若反相输出不可用，外加反相电路并把
> `SBUS_TX_INVERT` 设为 `false`。

## 6. 电脑端桥接（Python）

```python
from pc_adapter.serial_runner import SBusSerialRunner
from pc_adapter.bridge import HALCommand

runner = SBusSerialRunner.from_config("pc_adapter/configs/route_b_default.json")
runner.connect()
runner.arm()

# 每个控制周期喂一次指令（示例 20 Hz）
runner.send(HALCommand(vx=0.1, vy=0.0, wz=0.0,
                       pitch_rate=0.0, yaw_rate=0.0), now_ms=millis())

# 异常时急停：锁存失能，sticks 归中
runner.estop()
runner.close()
```

安全语义（与 HAL 安全层一致）：
- 新建/失能状态不动；`arm()` 后才允许输出。
- 心跳超时（默认 150 ms）→ failsafe：ch1–ch4 归中、ch5 最慢档、ch7 失能，并置 SBus failsafe 标志。
- `estop()` 锁存：必须 `clear_estop()` 后重新 `arm()` 才能恢复。
- 指令先过保守限位包络（`route_b_default.json`），超出部分被钳制。

## 7. 纯 CPU 单元测试

在项目根目录用仿真 venv 运行（**禁止 GPU/训练/MuJoCo**）：

```powershell
$env:CUDA_VISIBLE_DEVICES=""
& .venv-sim/Scripts/python.exe -m unittest discover -s deploy_route_b/tests -v
```

覆盖项：帧头/尾、11-bit 编解码往返、越限钳制、HAL→通道限幅、通道符号、
速度档/模式映射、空闲即 failsafe、心跳刷新、超时触发 failsafe、急停锁存与清除。

## 8. 分级上真机验证（逐级放大，不跳级）

1. **悬空（轮子离地）**：上电只发中位；逐项确认 ch1/ch2/ch3/ch4 方向符号，
   确认 ch7 关闭时轮子不动、打开时才动；核对 ch5 三档、ch6 两模式。
2. **架空低速**：小速度（`first` 档：vx≤0.20、vy≤0.15、wz≤0.60 rad/s）短距离试走。
3. **小场地**：逐级放大到 `conservative` 档；每级先验证急停、心跳超时、失联 failsafe 真实生效。
4. **正式运行**：20 Hz 闭环；监控电量、电机温度；任何异常立即 `estop()`。

## 9. 占位/未核实项（诚实清单）

- 摇杆方向符号、ch5/ch6/ch7 离散通道阈值：**未在真机确认**，台架标定前不得带载使用。
- S1 Lab 内部控制循环速率：官方未公布；SDK 推送档位来自 EP 文档。
- 电机额定（连续）扭矩/转速、底盘最大加速度：DJI 未公布，禁止编造。
- SBus 无回传：本桥接无法读取轮速/IMU/云台角度，闭环只能依赖外部感知。

## 10. 来源

- DJI 官方 S1 规格页：<https://www.dji.com/mobile/robomaster-s1/specs>
- DJI 社区 SBus 接口教程（Futaba T14SG / R6303SB）：<https://bbs.dji.com/pro/detail?tid=233744>
- DJI 社区 SBus 通道映射表：<https://bbs.dji.com/pro/detail?tid=233471>
- EET-China 自制 SBus 接收器（帧字节布局）：<https://www.eet-china.com/mp/a73596.html>
- RoboMaster Developer Guide 接入方式：<https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/connection.html>
