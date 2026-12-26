/*
 * esp32_sbus_bridge.ino — Route B firmware for RoboMaster S1.
 *
 * The PC Python bridge (pc_adapter/bridge.py + serial_runner.py) converts HAL
 * chassis/gimbal commands into SBus channel values and sends a plain-text line
 * over USB-serial at 115200 baud:
 *
 *     ch1,ch2,ch3,ch4,ch5,ch6,ch7\n
 *
 * This sketch:
 *   1. receives the latest 7 channel values (0..2047, center 1024);
 *   2. clips every channel to 0..2047; ch8..ch16 are fixed center;
 *   3. emits a standard 25-byte SBus frame at a fixed 14 ms period on an
 *      inverted 100000 baud UART to the S1 SBus port;
 *   4. goes to FAILSAFE (sticks center, ch5 lowest speed, ch7 disabled) if no
 *      command arrives within SERIAL_TIMEOUT_MS.
 *
 * S1 SBus channel map (official DJI community, fixed, NO telemetry return):
 *   ch1 底盘左右   ch2 底盘前后   ch3 云台上下(速度)   ch4 云台左右(速度)
 *   ch5 速度档     ch6 模式       ch7 底盘使能
 *   ch8..ch16 fixed center 1024.
 *
 * WARNING (bench-verify placeholders):
 *   - Stick signs and the discrete-channel thresholds in config.h are defaults,
 *     NOT confirmed on a real S1. Verify with wheels off the ground first.
 *   - This firmware has NO blaster/fire command path.
 *
 * References:
 *   https://bbs.dji.com/pro/detail?tid=233744
 *   https://bbs.dji.com/pro/detail?tid=233471
 *   https://www.eet-china.com/mp/a73596.html
 */

#include <Arduino.h>
#include "config.h"

#ifndef SBUS_FRAME_PERIOD_MS
#define SBUS_FRAME_PERIOD_MS 14   // SBus frame period (task spec: 14 ms)
#endif

static HardwareSerial SBusSerial(2);

static int16_t channels[SBUS_NUM_CHANNELS];
static uint32_t last_cmd_ms = 0;
static bool have_cmd = false;

static int16_t clip_ch(int v) {
  if (v < SBUS_CHANNEL_MIN) v = SBUS_CHANNEL_MIN;
  if (v > SBUS_CHANNEL_MAX) v = SBUS_CHANNEL_MAX;
  return v;
}

// Parse: ch1,ch2,ch3,ch4,ch5,ch6,ch7
static void parse_line(const String &line) {
  int raw[7] = {SBUS_CHANNEL_CENTER, SBUS_CHANNEL_CENTER, SBUS_CHANNEL_CENTER,
                SBUS_CHANNEL_CENTER, SBUS_CHANNEL_CENTER, SBUS_CHANNEL_CENTER,
                SBUS_CHANNEL_CENTER};
  int idx = 0;
  int start = 0;
  for (int i = 0; i <= line.length(); i++) {
    if (i == line.length() || line.charAt(i) == ',') {
      if (idx < 7) raw[idx] = line.substring(start, i).toInt();
      idx++;
      start = i + 1;
    }
  }
  for (int i = 0; i < 7; i++) channels[i] = clip_ch(raw[i]);
  for (int i = 7; i < SBUS_NUM_CHANNELS; i++) channels[i] = SBUS_CHANNEL_CENTER;
  last_cmd_ms = millis();
  have_cmd = true;
}

// Build a 25-byte SBus frame from channels; returns buffer length.
static size_t build_frame(uint8_t *frame, bool failsafe, bool frame_lost) {
  memset(frame, 0, SBUS_FRAME_LEN);
  frame[0] = SBUS_HEADER;

  // Continuous LSB-first bitstream: channel i at bits [i*11, i*11+11).
  uint32_t stream[3] = {0, 0, 0};
  for (int i = 0; i < SBUS_NUM_CHANNELS; i++) {
    uint32_t c = (uint32_t)channels[i] & 0x07FF;
    int off = i * 11;
    stream[off / 32] |= c << (off % 32);
    if (off % 32 > 21) {  // bits spill into the next 32-bit word
      stream[off / 32 + 1] |= c >> (32 - (off % 32));
    }
  }
  for (int b = 0; b < 22; b++) {
    frame[1 + b] = (stream[b / 4] >> (8 * (b % 4))) & 0xFF;
  }

  uint8_t flags = 0;
  if (failsafe) flags |= SBUS_FLAG_FAILSAFE;
  if (frame_lost) flags |= SBUS_FLAG_FRAME_LOST;
  frame[23] = flags;
  frame[24] = SBUS_FOOTER;
  return SBUS_FRAME_LEN;
}

void setup() {
  PC_SERIAL.begin(PC_SERIAL_BAUD);
  for (int i = 0; i < SBUS_NUM_CHANNELS; i++) channels[i] = SBUS_CHANNEL_CENTER;

  // SBus: 100000 baud, 8 data, even parity, 2 stop bits, inverted.
  // Core-version note: HardwareSerial inversion API differs across ESP32
  // cores; if inverted output is unavailable, add an external inverter on the
  // TX line and set SBUS_TX_INVERT=false in config.h.
  SBusSerial.begin(SBUS_BAUD, SERIAL_8E2, -1, SBUS_TX_PIN, SBUS_TX_INVERT);
  last_cmd_ms = millis();
}

void loop() {
  static uint32_t next_frame_ms = 0;

  // Drain PC command line.
  while (PC_SERIAL.available()) {
    String line = PC_SERIAL.readStringUntil('\n');
    line.trim();
    if (line.length()) parse_line(line);
  }

  uint32_t now = millis();
  bool stale = !have_cmd || (now - last_cmd_ms > SERIAL_TIMEOUT_MS);
  bool failsafe = stale;

  if (failsafe) {
    channels[0] = FS_CH1_STRAFE;
    channels[1] = FS_CH2_FWD;
    channels[2] = FS_CH3_PITCH;
    channels[3] = FS_CH4_YAW;
    channels[4] = FS_CH5_SPEED_LEVEL;
    channels[5] = FS_CH6_MODE;
    channels[6] = FS_CH7_ENABLE;
    for (int i = 7; i < SBUS_NUM_CHANNELS; i++) channels[i] = SBUS_CHANNEL_CENTER;
  }

  if (now >= next_frame_ms) {
    uint8_t frame[SBUS_FRAME_LEN];
    build_frame(frame, failsafe, stale);
    SBusSerial.write(frame, SBUS_FRAME_LEN);
    next_frame_ms = now + SBUS_FRAME_PERIOD_MS;
  }

  delay(1);
}
