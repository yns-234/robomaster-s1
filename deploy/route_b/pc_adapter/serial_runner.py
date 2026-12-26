"""PC-side serial runner: wires the SBusBridge to a real USB-serial link.

This is the host counterpart of the ESP32 firmware. It keeps the heartbeat /
failsafe logic in `bridge.SBusBridge` and only handles serial I/O here.

Hardware use (NOT exercised by the CPU unit tests):
    runner = SBusSerialRunner.from_config("configs/route_b_default.json")
    runner.connect()
    runner.send(HALCommand(vx=0.1), now_ms=millis())
    ...
    runner.close()

The serial module (`pyserial`) is imported lazily so the pure-CPU tests can
run without it installed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .bridge import BridgeLimits, HALCommand, SBusBridge


@dataclass
class SerialConfig:
    port: str
    baud: int = 115200
    timeout_s: float = 0.2


def _limits_from_dict(d: dict) -> BridgeLimits:
    return BridgeLimits(
        vx_max=d.get("vx_max", 0.20),
        vy_max=d.get("vy_max", 0.15),
        wz_max=d.get("wz_max", 0.60),
        gimbal_rate_max=d.get("gimbal_rate_max", 1.0),
        stick_half=d.get("stick_half", 852),
        speed_levels=tuple(d.get("speed_levels", [368, 1024, 1680])),
        mode_chassis=d.get("mode_chassis", 1024),
        mode_free=d.get("mode_free", 368),
        enable_off=d.get("enable_off", 0),
        enable_on=d.get("enable_on", 1024),
        failsafe_timeout_ms=d.get("failsafe_timeout_ms", 150),
    )


class SBusSerialRunner:
    """Bridge + serial link. Call `send()` each control cycle."""

    def __init__(self, limits: BridgeLimits, serial_cfg: SerialConfig) -> None:
        self.bridge = SBusBridge(limits)
        self.serial_cfg = serial_cfg
        self._ser = None

    @classmethod
    def from_config(cls, path: str) -> "SBusSerialRunner":
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        limits = _limits_from_dict(cfg.get("limits", {}))
        sc = cfg.get("serial", {})
        return cls(limits, SerialConfig(
            port=sc.get("port", "COM3"),
            baud=sc.get("baud", 115200),
            timeout_s=sc.get("timeout_s", 0.2),
        ))

    def connect(self) -> None:
        import serial  # lazy: pyserial only needed for real hardware

        self._ser = serial.Serial(
            port=self.serial_cfg.port,
            baudrate=self.serial_cfg.baud,
            timeout=self.serial_cfg.timeout_s,
        )

    def arm(self) -> None:
        self.bridge.arm()

    def disarm(self) -> None:
        self.bridge.disarm()

    def estop(self) -> None:
        self.bridge.estop()

    def send(self, cmd: HALCommand, now_ms: int) -> dict:
        """Feed one command, poll the bridge, and forward the channel line.

        Returns the bridge status dict. Under failsafe the disabled/neutral
        channel line is sent instead.
        """
        self.bridge.update(cmd, now_ms)
        _, status = self.bridge.poll(now_ms)
        ch = status["channels"]
        line = f"{ch[0]},{ch[1]},{ch[2]},{ch[3]},{ch[4]},{ch[5]},{ch[6]}\n"
        if self._ser is not None:
            self._ser.write(line.encode("utf-8"))
        return status

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None


if __name__ == "__main__":
    # Manual smoke entry point (hardware only). Path resolves next to this file.
    here = os.path.dirname(os.path.abspath(__file__))
    runner = SBusSerialRunner.from_config(os.path.join(here, "configs", "route_b_default.json"))
    print("Route B serial runner configured. Connect hardware before calling send().")
