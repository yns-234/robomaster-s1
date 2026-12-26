/*
 * ESP32 -> RoboMaster S1 SBus 桥接固件（路线 B，不改机）。
 *
 * 职责：
 *   1. 从 USB 串口非阻塞接收 PC 桥接服务下发的文本行协议（见 README）；
 *   2. 通道值双重裁剪到 SBus 合法范围 [172, 1811]；
 *   3. 编码标准 25 字节 SBus 帧经 UART2（100000 8E2，反转电平）发给 S1 SBus 口；
 *      帧结构：0x0F + 22 字节通道 + flags + footer 0x00（SBus 无整帧 checksum）；
 *   4. fail-safe：失联超时 / 上电延迟 / 物理急停键 / 收到 estop 标志 / 控制循环卡死 ->
 *      全部中位、ch7 底盘失能；急停锁存后必须收到 >=100ms 的“失能包”才解除锁存，
 *      之后还需 PC 重新 ARM（ch7 高）才会恢复，避免松手/下一包自动恢复；
 *   5. 看门狗：循环卡死 1s 后自动复位（兼容 ESP32 Arduino Core 2.x / 3.x）。
 *
 * SBus 通道约定（与 PC 桥接 sbus_link.py 对齐，上机前必须按 CALIBRATION.md 核对）：
 *   ch1 底盘左右（vy，左为正）
 *   ch2 前后（vx，前为正）
 *   ch3 云台上下（pitch）
 *   ch4 云台左右（yaw）
 *   ch5 速度（0..1 归一化）
 *   ch6 模式（占位编码）
 *   ch7 底盘使能（1811=使能，172=失能）
 *
 * 注意：SBus 无下行回传；真机电量、碰撞、实际速度 ESP32/PC 都读不到。
 * 本固件不产生任何开火/发射指令；USB 串口只接收 PC 指令。
 */

#include <Arduino.h>
#include <esp_task_wdt.h>
#if defined(ESP_ARDUINO_VERSION_MAJOR)
#include <esp_arduino_version.h>
#endif

// ── 引脚定义（ESP32 DevKit，按实际板子调整）─────────────────────────────────
#define SBUS_TX_PIN   17   // ESP32 TX -> S1 SBus RX
#define SBUS_RX_PIN   16   // 未使用（SBus 无回传）
#define LED_PIN       LED_BUILTIN
#define ESTOP_PIN     0    // BOOT 键：按下接 GND，内部上拉

// ── 协议/超时常量 ──────────────────────────────────────────────────────────
static const uint16_t CH_MIN  = 172;
static const uint16_t CH_MID  = 991;
static const uint16_t CH_MAX  = 1811;
static const uint32_t PACKET_TIMEOUT_MS = 250;  // 超时归零失能并锁存急停
static const uint32_t ARM_DELAY_MS      = 1000; // 上电延迟：先中位失能
static const uint32_t REARM_HOLD_MS     = 100;  // 清急停锁存所需连续失能包时长
static const uint32_t FRAME_INTERVAL_MS = 7;    // SBus 帧间隔（快档 7ms）
static const uint32_t WDT_TIMEOUT_MS    = 1000;

static uint16_t channels[16];
static uint32_t lastPacketMs = 0;
static bool     estopFlag = false;     // PC 包里的急停位
static bool     estopLatched = false;  // 锁存急停（物理键/超时/estop 包），需失能包清零
static uint32_t disarmHoldStartMs = 0;
static bool     lastPacketDisarmed = true;  // 最近一包是否为 estop=0 且 ch7 失能
static char     serialBuf[96];
static size_t   serialPos = 0;
static uint32_t lastFrameMs = 0;

static uint16_t clampCh(uint16_t v) {
  return min(max(v, CH_MIN), CH_MAX);
}

/* 编码一帧标准 25 字节 SBus：0x0F 头 + 22 字节通道 11bit 打包 + flags + footer 0x00。
 * 注意：SBus 协议没有整帧 checksum，末字节固定 0x00；每字节由 UART 8E2 偶校验保护。 */
void buildSbusFrame(const uint16_t ch[16], uint8_t frame[25]) {
  memset(frame, 0, 25);
  frame[0] = 0x0F;
  for (int i = 0; i < 16; ++i) {
    uint16_t v = clampCh(ch[i]);
    uint32_t bitPos = (uint32_t)i * 11u;
    int byteIdx = 1 + (int)(bitPos / 8u);
    int bitIdx  = (int)(bitPos % 8u);
    frame[byteIdx] |= (uint8_t)((v << bitIdx) & 0xFFu);
    if (byteIdx + 1 < 23) {
      frame[byteIdx + 1] |= (uint8_t)((v >> (8 - bitIdx)) & 0xFFu);
    }
  }
  frame[23] = 0x00;  // flags：ch17/ch18=0, frame lost=0, failsafe=0
  frame[24] = 0x00;  // footer 固定 0x00（非 checksum）
}

/* fail-safe：全部中位、ch7 底盘失能。不改变锁存状态本身。 */
void failSafe() {
  for (int i = 0; i < 16; ++i) channels[i] = CH_MID;
  channels[6] = CH_MIN;  // ch7 底盘失能
}

void latchEstop() {
  estopLatched = true;
  disarmHoldStartMs = 0;
}

/* 解析文本行：C,ch1,ch2,ch3,ch4,ch5,ch6,ch7,estop */
void parsePacket(const char* line, uint32_t now) {
  if (strncmp(line, "C,", 2) != 0) return;
  int vals[8];
  int n = sscanf(line, "C,%d,%d,%d,%d,%d,%d,%d,%d",
                 &vals[0], &vals[1], &vals[2], &vals[3],
                 &vals[4], &vals[5], &vals[6], &vals[7]);
  if (n != 8) return;
  if (vals[7] != 0 && vals[7] != 1) return;
  for (int i = 0; i < 7; ++i) {
    if (vals[i] < -200 || vals[i] > 2500) return;  // 拒绝明显损坏的串口行
  }
  for (int i = 0; i < 7; ++i) {
    channels[i] = clampCh((uint16_t)vals[i]);
  }
  for (int i = 7; i < 16; ++i) channels[i] = CH_MID;  // 未用通道保持中位
  estopFlag = (vals[7] != 0);
  // ch7 在 vals[6]（0-indexed）；失能包 = 非急停 + ch7 低位
  lastPacketDisarmed = (vals[7] == 0) && (vals[6] <= CH_MID + 50);
  lastPacketMs = now;
  if (estopFlag) latchEstop();
}

void pollSerial(uint32_t now) {
  while (Serial.available() > 0) {
    int c = Serial.read();
    if (c < 0) break;
    if (c == '\r') continue;
    if (c == '\n') {
      serialBuf[serialPos] = '\0';
      if (serialPos > 0) parsePacket(serialBuf, now);
      serialPos = 0;
    } else if (serialPos < sizeof(serialBuf) - 1) {
      serialBuf[serialPos++] = (char)c;
    } else {
      // 行过长：丢弃本行（绝不阻塞等待换行，避免拖死看门狗/控制循环）
      serialPos = 0;
      while (Serial.available() > 0) {
        int d = Serial.peek();
        if (d < 0 || d == '\n') { Serial.read(); break; }
        Serial.read();
      }
    }
  }
}

void setupWatchdog() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  esp_task_wdt_config_t cfg = {};
  cfg.timeout_ms = WDT_TIMEOUT_MS;
  cfg.idle_core_mask = 0;
  cfg.trigger_panic = true;
  esp_err_t err = esp_task_wdt_init(&cfg);
  if (err == ESP_ERR_INVALID_STATE) {
    esp_task_wdt_reconfigure(&cfg);
  }
#else
  esp_task_wdt_init(WDT_TIMEOUT_MS, true);
#endif
  esp_task_wdt_add(NULL);
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  pinMode(ESTOP_PIN, INPUT_PULLUP);

  Serial.begin(115200);  // PC 链路
  Serial.setTimeout(0);  // 即使误用阻塞读也不等待
  // UART2：100000 baud，8E2，偶校验，反转电平（SBus 标准；和旧版 8N1 相比修正）
  Serial2.begin(100000, SERIAL_8E2, SBUS_RX_PIN, SBUS_TX_PIN, true);

  for (int i = 0; i < 16; ++i) channels[i] = CH_MID;
  channels[6] = CH_MIN;
  lastPacketMs = 0;
  estopFlag = false;
  estopLatched = false;
  lastPacketDisarmed = true;
  disarmHoldStartMs = 0;
  serialPos = 0;
  lastFrameMs = 0;
  setupWatchdog();
}

void loop() {
  esp_task_wdt_reset();
  uint32_t now = millis();

  // 1) 非阻塞读取 PC 串口包
  pollSerial(now);

  bool buttonStop = (digitalRead(ESTOP_PIN) == LOW);
  if (buttonStop) latchEstop();

  bool armDelay = (now < ARM_DELAY_MS);
  bool stale = (lastPacketMs == 0) || ((now - lastPacketMs) > PACKET_TIMEOUT_MS);
  if (stale && !armDelay) latchEstop();  // 失联锁存，需 PC 重发失能包再人工重新 ARM

  // 2) 锁存急停清除条件：物理键松开 + 连续 >=100ms 合法“失能包”（estop=0 且 ch7 低位）
  bool freshDisarmPacket = (!stale) && (!estopFlag) && lastPacketDisarmed;
  if (estopLatched) {
    if (!buttonStop && freshDisarmPacket && !armDelay) {
      if (disarmHoldStartMs == 0) {
        disarmHoldStartMs = now;
      } else if ((now - disarmHoldStartMs) >= REARM_HOLD_MS) {
        estopLatched = false;
        disarmHoldStartMs = 0;
      }
    } else {
      disarmHoldStartMs = 0;
    }
  }

  // 3) 任一安全条件触发即强制中位失能
  if (armDelay || stale || buttonStop || estopLatched || estopFlag) {
    failSafe();
  }

  // 4) LED：快闪=急停锁存；常亮=已使能且链路正常；灭=安全/失能
  if (estopLatched || buttonStop) {
    digitalWrite(LED_PIN, ((now / 150) % 2) ? HIGH : LOW);
  } else if (!stale && channels[6] >= CH_MAX - 50) {
    digitalWrite(LED_PIN, HIGH);
  } else {
    digitalWrite(LED_PIN, LOW);
  }

  // 5) 7ms 周期发 SBus 帧（即使急停也持续发安全帧，避免 S1 收不到帧）
  if ((now - lastFrameMs) >= FRAME_INTERVAL_MS) {
    lastFrameMs = now;
    uint8_t frame[25];
    buildSbusFrame(channels, frame);
    Serial2.write(frame, 25);
  }
  delay(2);
}