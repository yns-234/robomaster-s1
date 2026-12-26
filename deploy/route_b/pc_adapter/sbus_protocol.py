"""SBus frame encoding / decoding for RoboMaster S1 route B (ESP32 bridge).

Pure CPU, no hardware access. Standard Futaba SBus wire format:

    byte 0    : header 0x0F
    byte 1..22: 16 channels, each 11-bit, packed little-endian across bytes
    byte 23   : flags  (bit7 = ch17, bit6 = ch18, bit5 = frame lost,
                         bit4 = failsafe active, bit0-3 n/a)
    byte 24   : footer 0x00

Channel value range: 0 .. 2047, neutral 1024.
UART on the ESP32 side: 100000 baud, 8 data, even parity, 2 stop bits, inverted.

References:
  - Official DJI community SBus tutorial (Futaba T14SG / R6303SB):
    https://bbs.dji.com/pro/detail?tid=233744
  - Official DJI community SBus channel map (ch1-ch7 fixed):
    https://bbs.dji.com/pro/detail?tid=233471
  - EET-China homemade SBus receiver (frame byte layout):
    https://www.eet-china.com/mp/a73596.html
"""

from __future__ import annotations

SBUS_HEADER = 0x0F
SBUS_FOOTER = 0x00
SBUS_CHANNEL_MIN = 0
SBUS_CHANNEL_MAX = 2047
SBUS_CHANNEL_CENTER = 1024
SBUS_NUM_CHANNELS = 16
SBUS_FRAME_LEN = 25

# Flag bits in byte 23
SBUS_FLAG_CH17 = 0x80
SBUS_FLAG_CH18 = 0x40
SBUS_FLAG_FRAME_LOST = 0x20
SBUS_FLAG_FAILSAFE = 0x10


def clip_channel(value: int | float) -> int:
    """Clip a channel value into the valid 0..2047 SBus range."""
    v = int(round(float(value)))
    return max(SBUS_CHANNEL_MIN, min(SBUS_CHANNEL_MAX, v))


def encode_channels(channels: list[int | float],
                    failsafe: bool = False,
                    frame_lost: bool = False) -> bytes:
    """Pack 16 channel values into a 25-byte SBus frame.

    Fewer than 16 channels may be supplied; missing channels default to center.
    Out-of-range values are clipped (not rejected).
    """
    buf = bytearray(SBUS_FRAME_LEN)
    buf[0] = SBUS_HEADER
    buf[SBUS_FRAME_LEN - 1] = SBUS_FOOTER

    packed = [SBUS_CHANNEL_CENTER] * SBUS_NUM_CHANNELS
    for i, ch in enumerate(channels[:SBUS_NUM_CHANNELS]):
        packed[i] = clip_channel(ch)

    # Continuous LSB-first bitstream: channel i occupies bits [i*11, i*11+11).
    stream = 0
    for i, ch in enumerate(packed):
        stream |= ch << (i * 11)
    for b in range(22):
        buf[1 + b] = (stream >> (8 * b)) & 0xFF

    flags = 0
    if failsafe:
        flags |= SBUS_FLAG_FAILSAFE
    if frame_lost:
        flags |= SBUS_FLAG_FRAME_LOST
    buf[23] = flags
    return bytes(buf)


def decode_channels(frame: bytes) -> list[int]:
    """Inverse of encode_channels: extract the 16 11-bit channel values."""
    if len(frame) != SBUS_FRAME_LEN:
        raise ValueError(f"SBus frame must be {SBUS_FRAME_LEN} bytes, got {len(frame)}")
    stream = 0
    for b in range(22):
        stream |= frame[1 + b] << (8 * b)
    return [(stream >> (i * 11)) & 0x07FF for i in range(SBUS_NUM_CHANNELS)]


def decode_flags(frame: bytes) -> dict[str, bool]:
    """Decode the byte-23 flag bits."""
    if len(frame) != SBUS_FRAME_LEN:
        raise ValueError(f"SBus frame must be {SBUS_FRAME_LEN} bytes, got {len(frame)}")
    f = frame[23]
    return {
        "ch17": bool(f & SBUS_FLAG_CH17),
        "ch18": bool(f & SBUS_FLAG_CH18),
        "frame_lost": bool(f & SBUS_FLAG_FRAME_LOST),
        "failsafe": bool(f & SBUS_FLAG_FAILSAFE),
    }
