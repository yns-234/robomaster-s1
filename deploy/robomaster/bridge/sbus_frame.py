"""标准 25 字节 SBus 帧的 Python 编解码 + 结构校验（离线静态/干跑用）。

与 `../esp32_sbus/src/main.cpp` 的帧结构对齐，用于：
  * 在 PC 侧离线核对 16 通道 × 11 bit 打包与首/尾字节；**不打开串口、不向真机发送任何帧**。

帧结构（FUTABA SBus 标准，无协议级 checksum）
────────────────────────────────────────────
  byte 0    : 帧头 0x0F
  byte 1..22: 16 通道 × 11 bit 打包（小端位序，LSB first）
  byte 23   : flags（bit7=ch17, bit6=ch18, bit5=frame lost, bit4=fail-safe）
  byte 24   : 帧尾 0x00（固定；SBus 没有整帧 checksum，只有 UART 8E2 偶校验）

通道取值：标准 SBus 脉宽 172..1811（中位 991）。本项目只用 ch1..ch7，
其余通道填中位 991。

用法（仓库根目录，`.venv-sim`）：

    python deploy/robomaster/bridge/sbus_frame.py --self-test
"""

from __future__ import annotations

import argparse

SBUS_HEADER = 0x0F
SBUS_FOOTER = 0x00
SBUS_CH_MIN = 172
SBUS_CH_MID = 991
SBUS_CH_MAX = 1811
SBUS_NUM_CHANNELS = 16
SBUS_FRAME_LEN = 25


def _clamp_channel(v: int) -> int:
    return min(max(int(v), SBUS_CH_MIN), SBUS_CH_MAX)


def encode_frame(channels: list[int], flags: int = 0) -> bytes:
    """把最多 16 个通道值打包成 25 字节 SBus 帧（帧尾固定 0x00）。"""
    if len(channels) > SBUS_NUM_CHANNELS:
        raise ValueError(f"通道数 {len(channels)} 超过 {SBUS_NUM_CHANNELS}")
    ch = [_clamp_channel(v) for v in channels]
    ch += [SBUS_CH_MID] * (SBUS_NUM_CHANNELS - len(ch))

    packed = [0] * 22
    for i, value in enumerate(ch):
        bit_offset = i * 11
        # 把 11 bit 写进 packed 字节流（小端位序，与 SBus 标准 bit packing 一致）
        for b in range(11):
            bit = (value >> b) & 1
            byte_idx = (bit_offset + b) // 8
            bit_idx = (bit_offset + b) % 8
            packed[byte_idx] |= bit << bit_idx

    return bytes([SBUS_HEADER]) + bytes(packed) + bytes([flags & 0xFF, SBUS_FOOTER])


def decode_frame(frame: bytes) -> tuple[list[int], int, bool]:
    """解包 25 字节帧，返回 (channels16, flags, frame_ok)。

    ``frame_ok`` 检查帧头 0x0F 与帧尾 0x00（SBus 无整帧 checksum）。
    """
    if len(frame) != SBUS_FRAME_LEN:
        raise ValueError(f"帧长 {len(frame)} != {SBUS_FRAME_LEN}")
    if frame[0] != SBUS_HEADER:
        raise ValueError(f"帧头 0x{frame[0]:02X} != 0x0F")
    flags = frame[23]
    ok = frame[24] == SBUS_FOOTER

    channels: list[int] = []
    for i in range(SBUS_NUM_CHANNELS):
        bit_offset = i * 11
        value = 0
        for b in range(11):
            byte_idx = (bit_offset + b) // 8
            bit_idx = (bit_offset + b) % 8
            value |= ((frame[1 + byte_idx] >> bit_idx) & 1) << b
        channels.append(value)
    return channels, flags, ok


def _self_test(n: int = 16) -> None:
    import random

    rng = random.Random(12345)
    for _ in range(n):
        src = [rng.randint(SBUS_CH_MIN, SBUS_CH_MAX) for _ in range(7)]
        frame = encode_frame(src)
        assert len(frame) == SBUS_FRAME_LEN and frame[0] == 0x0F and frame[24] == 0x00
        channels, flags, ok = decode_frame(frame)
        if not ok:
            raise AssertionError("帧头/帧尾校验失败")
        if flags != 0:
            raise AssertionError("flags 应为 0")
        for i, v in enumerate(src):
            if channels[i] != v:
                raise AssertionError(f"ch{i+1} 往返不一致：{channels[i]} != {v}")
        assert all(c == SBUS_CH_MID for c in channels[7:])
    print(f"[sbus-frame] {n} 组随机通道往返一致，帧头 0x0F / 帧尾 0x00 通过；帧长 {SBUS_FRAME_LEN} 字节。")
    frame = encode_frame([100, 2000, 991, 0, 1812, 991, 500])
    channels, _, ok = decode_frame(frame)
    assert ok and channels[0] == SBUS_CH_MIN and channels[1] == SBUS_CH_MAX
    print("[sbus-frame] 越界裁剪到 [172,1811] 通过。")
    # 帧尾被破坏必须报错
    bad = bytearray(frame)
    bad[24] = 0x55
    _, _, ok_bad = decode_frame(bytes(bad))
    assert not ok_bad
    print("[sbus-frame] 帧尾破坏检测通过（SBus 无整帧 checksum，帧尾固定 0x00）。")
    print("[sbus-frame] 未打开串口，未向真机发送任何帧。")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()
    if args.self_test:
        _self_test(args.n)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()