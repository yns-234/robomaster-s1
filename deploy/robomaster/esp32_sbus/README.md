# ESP32 SBus 桥接固件（路线 B：不改机，备用/回滚）

把 PC 桥接服务下发的速度指令编码成标准 SBus 帧，送进 RoboMaster S1 机身的
**SBus 扩展口**（信号 / 5V / GND）。全程不刷 S1 固件、不破解系统、不使用官方
SDK（40923 端口默认不通）。**注意：本固件已按标准修正但尚未编译/烧录/上机验证。**

## 1. 接线

| S1 SBus 口 | ESP32 引脚（默认） | 说明 |
|---|---|---|
| 信号 (RX) | GPIO17（`SBUS_TX_PIN`） | ESP32 发送 → S1 接收 |
| 5V | 5V / VIN | 给 ESP32 供电（电流余量见 S1 手册） |
| GND | GND | 共地 |

- SBus 是**100000 baud、8E2（偶校验）、反转电平**；固件使用
  `Serial2.begin(100000, SERIAL_8E2, RX, TX, true)`。ESP32 GPIO 为 3.3V 电平，
  与 S1 SBus 口电平兼容性以实机为准，必要时加电平转换/反相器并重新实测。
- 急停按钮：板载 BOOT 键（GPIO0，内部上拉，按下接 GND）；可另接常闭按钮到 GPIO0 与 GND，放在人手可及处。
- **不要**接 S1 火控/弹仓相关引脚；本固件不产生任何开火/发射指令。

## 2. 通信协议（PC → ESP32，USB 串口 115200）

每行一包，ASCII 文本，`\n` 结尾：

```
C,ch1,ch2,ch3,ch4,ch5,ch6,ch7,estop\n
```

- `ch1..ch7`：SBus 通道值，合法区间 **172–1811**，中位 991；PC 与固件双重裁剪。
- `estop`：1=急停（全部中位、ch7 失能），0=正常。
- **非阻塞解析**：逐字符缓冲；超过 95 字节的损坏行整行丢弃，绝不 `readStringUntil` 阻塞控制循环。
- 通道含义（与 PC 端 `sbus_link.py` 对齐，上机前必须核对）：

| 通道 | 含义 |
|---|---|
| ch1 | 底盘左右（vy，左为正） |
| ch2 | 前后（vx，前为正） |
| ch3 | 云台上下（pitch） |
| ch4 | 云台左右（yaw） |
| ch5 | 速度（0..1 归一化） |
| ch6 | 模式（占位编码 `512+mode*100`，**未真机验证**） |
| ch7 | 底盘使能（1811=使能，172=失能） |

> **已知限制**：SBus 通道映射来自长期记录，**没有独立转向 `wz` 通道**；PC 端 `ChannelMapper` 不发送 wz → 路线 B 不能实现原地转向。ch3/ch4 云台是位置/速度/混控语义以及 ch5/ch6 编码未经真机确认，勿把占位当已验证。完整功能走路线 A。

## 3. 帧格式

25 字节标准 SBus 帧：`0x0F` 帧头 + 16 通道×11bit（22 字节）+ flags + **footer `0x00`**。
**SBus 协议没有整帧 checksum**；末字节固定 `0x00`，每字节由 UART 8E2 偶校验保护。
旧版误把 byte24 当“8 位校验和”、UART 8N1，现已修正（旧固件备份 `src/main.cpp.bak`）。

## 4. 安全机制（固件内）

- **上电延迟**：开机前 1000ms 全部中位、ch7 失能，避免一上电冲车。
- **失联超时**：250ms 没收到 PC 合法包 → fail-safe（中位 + 失能）并锁存急停。
- **急停触发**：上电延迟后失联 / 物理按键（GPIO0 低）/ PC 包 `estop=1` → 中位失能并**锁存**。
- **锁存解除**：必须物理键松开，且连续收到 **≥100ms 合法失能包**（`estop=0` 且 ch7 低）才清锁存并保持失能；之后仍需 PC 重新 ARM（ch7 高）才会使能，避免松手或下一包自动恢复。
- **看门狗**：任务卡死约 1s 自动复位 ESP32（兼容 Arduino Core 2.x `esp_task_wdt_init(timeout,true)` 与 3.x `esp_task_wdt_config_t` + `esp_task_wdt_reconfigure`）；复位后回到 fail-safe。
- **持续发帧**：每 7ms 发一帧，即使急停也持续发安全帧，避免 S1 收不到帧。
- **LED**：快闪=急停锁存/按键；常亮=已使能且链路正常；灭=安全/失能。

## 5. 构建 / 烧录 / 监视（本机未执行）

需要 PlatformIO + ESP32 Arduino Core v3.x：

```bash
cd deploy/robomaster/esp32_sbus
pio run -e esp32dev
pio run -e esp32dev -t upload
pio device monitor -b 115200
```

本仓库当前环境**未安装 PlatformIO 工具链，固件未编译、未烧录**；只做了静态结构检查（`doctor.py` / `validate_real_robot_ready.py` 报告里明确标 WARN/未验证）。首次编译如报 `SERIAL_8E2` 或 `esp_task_wdt_reconfigure` 差异，按所用 Arduino Core 版本调整并重新跑静态检查与上机验证。

## 6. 已知限制

- SBus **无下行回传**：电量、碰撞、实际速度、云台角度 PC 都读不到，只能靠外部观察与标定记录。
- 无内置相机回传；视觉策略需在 PC 配置外接 USB 摄像头（`route_b.usb_camera_index`）或改路线 A。
- 无法开火（设计如此）；路线 B 不能转向（无 wz 通道）。
- 云台闭合控制未在本固件实现，仅透传归一化通道；`gimbal_onnx` 在路线 B 会被明确拒绝。