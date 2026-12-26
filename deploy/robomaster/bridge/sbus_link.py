"""PC ↔ ESP32 链路：传输层抽象 + SBus 通道映射。

路线 B（官方 SBus 口 + ESP32 转发，不改机）：
  PC 桥接服务 ──串口/UDP──▶ ESP32 固件 ──SBus 帧──▶ S1

SBus 通道约定（来自真机长期记录，上机前再核对一次）：
  ch1 底盘左右（vy，左为正）
  ch2 前后（vx，前为正）
  ch3 云台上下（pitch）
  ch4 云台左右（yaw）
  ch5 速度（0..1 归一化）
  ch6 模式
  ch7 底盘使能（1=使能，0=失能）

SBus 脉宽编码（标准 FUTABA/DBUS 约定）：
  最小 172，中位 991，最大 1811；超出范围在固件与本层双重裁剪。
  注意：SBus 无回传，真机状态（电量、碰撞、实际速度）PC 读不到，只能靠外部
  观察与标定记录。
"""

from __future__ import annotations

import socket
import time
import warnings
from dataclasses import dataclass
from typing import Protocol

# ── SBus 通道常量 ───────────────────────────────────────────────────────────
SBUS_CH_MIN: int = 172
SBUS_CH_MID: int = 991
SBUS_CH_MAX: int = 1811

CHANNEL_NAMES: tuple[str, ...] = ("ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "ch7")

# 通道索引含义（与 CHANNEL_NAMES 对齐）
IDX_VY, IDX_VX, IDX_GP, IDX_GY, IDX_SPEED, IDX_MODE, IDX_ENABLE = range(7)


def clamp_sbus(value: int) -> int:
    """把通道值裁剪到 [172, 1811]。"""
    return min(max(int(value), SBUS_CH_MIN), SBUS_CH_MAX)


def _norm_to_sbus(n: float) -> int:
    """归一化 [-1, 1] -> SBus 通道值。"""
    n = min(max(float(n), -1.0), 1.0)
    return clamp_sbus(round(SBUS_CH_MID + n * (SBUS_CH_MAX - SBUS_CH_MID)))


@dataclass(frozen=True)
class BodyCommand:
    """一拍底盘/云台指令（物理单位，body frame）。"""

    vx: float = 0.0          # m/s，前为正
    vy: float = 0.0          # m/s，左为正
    wz: float = 0.0           # rad/s，逆时针为正
    gimbal_pitch: float = 0.0 # 归一化 [-1,1]
    gimbal_yaw: float = 0.0   # 归一化 [-1,1]
    speed: float = 0.5        # 归一化 [0,1]
    mode: int = 0
    enable: bool = False
    estop: bool = False


@dataclass(frozen=True)
class ChannelPacket:
    """发往 ESP32 的一包指令：7 个通道值 + 急停标志。"""

    channels: tuple[int, ...]
    estop: bool
    # True when the caller asked for a chassis yaw rate that this route cannot carry.
    # The flag exists so a non-strict (dry-run) caller can still see the drop in logs.
    dropped_wz: bool = False

    def encode(self) -> bytes:
        """文本行协议：`C,ch1,...,ch7,estop\\n`。固件只做范围裁剪与帧编码。"""
        ch = ",".join(str(clamp_sbus(c)) for c in self.channels)
        return f"C,{ch},{1 if self.estop else 0}\n".encode("ascii")


class ChannelMapper:
    """物理指令 + 限速包络 -> SBus 通道包。

    路线 B 的 ch1–ch7 里**没有偏航通道**（S1 的 SBus 口固定只认这 7 个量），
    所以底盘 `wz` 无法被传达。静默丢弃是最危险的失效方式：策略以为自己在转向，
    车却直着冲出去。因此这里默认 `strict_yaw=True` —— 只要 |wz| 超阈值就直接报错；
    只有明确知道自己不接受转向的调用方（例如 dry-run）才允许 `strict_yaw=False`，
    此时会在包上带 `dropped_wz=True` 并只警告一次。
    """

    def __init__(
        self,
        limits: dict[str, float],
        *,
        strict_yaw: bool = True,
        yaw_eps: float = 0.05,
    ):
        self.limits = limits
        self.strict_yaw = bool(strict_yaw)
        self.yaw_eps = float(yaw_eps)
        self._warned_wz = False

    def _scale(self, value: float, limit: float) -> float:
        if limit <= 0:
            return 0.0
        return min(max(value / limit, -1.0), 1.0)

    def map(self, cmd: BodyCommand) -> ChannelPacket:
        # 底盘三轴先按限速归一化到 [-1,1]，再映射 SBus。
        n_vx = self._scale(cmd.vx, self.limits["vx"])
        n_vy = self._scale(cmd.vy, self.limits["vy"])
        n_wz = self._scale(cmd.wz, self.limits["wz"])
        speed = min(max(cmd.speed, 0.0), 1.0)

        dropped_wz = False
        if abs(float(cmd.wz)) > self.yaw_eps:
            msg = (
                f"route B has no chassis yaw channel: wz={cmd.wz:.3f} rad/s "
                f"(normalised {n_wz:+.2f}) cannot be carried by SBus ch1-ch7. "
                "Use route A for turning, or command vy instead."
            )
            if self.strict_yaw:
                raise ValueError(msg)
            dropped_wz = True
            if not self._warned_wz:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                self._warned_wz = True

        channels = (
            _norm_to_sbus(n_vy),   # ch1 左右
            _norm_to_sbus(n_vx),   # ch2 前后
            _norm_to_sbus(cmd.gimbal_pitch),  # ch3 云台上下
            _norm_to_sbus(cmd.gimbal_yaw),    # ch4 云台左右
            clamp_sbus(round(SBUS_CH_MIN + speed * (SBUS_CH_MAX - SBUS_CH_MIN))),  # ch5 速度
            clamp_sbus(512 + int(cmd.mode) * 100),  # ch6 模式（占位编码）
            SBUS_CH_MAX if cmd.enable else SBUS_CH_MIN,  # ch7 使能
        )
        return ChannelPacket(channels=channels, estop=cmd.estop, dropped_wz=dropped_wz)


# ── 传输层 ───────────────────────────────────────────────────────────────────
class Transport(Protocol):
    """指令传输接口；串口与 UDP 各一份实现。"""

    def send(self, packet: ChannelPacket) -> None: ...
    def close(self) -> None: ...


class SerialTransport:
    """USB 串口到 ESP32（pyserial）。"""

    def __init__(self, port: str, baud: int = 115200, timeout_s: float = 0.05):
        import serial  # pyserial，延迟导入以便无串口环境做静态检查

        self._serial = serial.Serial(port=port, baudrate=baud, timeout=timeout_s)

    def send(self, packet: ChannelPacket) -> None:
        self._serial.write(packet.encode())
        self._serial.flush()

    def close(self) -> None:
        try:
            self._serial.close()
        except Exception:
            pass


class UdpTransport:
    """UDP 到 ESP32（ESP32 加入 S1 热点或自身 AP 时使用）。"""

    def __init__(self, ip: str, port: int):
        self._ip = ip
        self._port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, packet: ChannelPacket) -> None:
        self._sock.sendto(packet.encode(), (self._ip, self._port))

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


def build_transport(cfg: dict) -> Transport:
    """按配置字典构造传输层；未知类型报错。"""
    kind = cfg.get("transport", "serial")
    if kind == "serial":
        s = cfg["serial"]
        return SerialTransport(port=s["port"], baud=int(s.get("baud", 115200)),
                               timeout_s=float(s.get("timeout_s", 0.05)))
    if kind == "udp":
        u = cfg["udp"]
        return UdpTransport(ip=u["ip"], port=int(u["port"]))
    raise ValueError(f"未知传输类型：{kind!r}（支持 serial / udp）")


def is_stale(last_ts: float, timeout_s: float, now: float | None = None) -> bool:
    """心跳是否超时；`last_ts` 为 0 视为从未收到。"""
    if last_ts <= 0.0:
        return True
    now = time.monotonic() if now is None else now
    return (now - last_ts) > timeout_s
