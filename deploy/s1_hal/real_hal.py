"""RealHAL: real-hardware SKELETON. Safety + e-stop are implemented; transports are PLACEHOLDERS.

HONEST STATUS (read this before wiring anything):
  * The RoboMaster S1 has NO publicly released external SDK. There is no supported way to
    drive an S1 from this code today. This file is a scaffold for the day a route is chosen.
  * SerialTransport / NetworkTransport define the interface and the command formatting, but
    their actual I/O raises NotImplementedError. Nothing here moves a real robot.
  * RealHAL.connect() is gated by allow_real_hardware (default False). Even when enabled it
    only reaches the placeholder transports, so it still cannot drive hardware.
  * The SafetyLayer (arm / e-stop / heartbeat / clamp) IS fully implemented and is exercised
    by the self-test, so the safety contract is real even though the bus is not.

Routes (see docs/04 and params.py for sources):
  A. EP/EP Core official Python SDK or plaintext SDK over Wi-Fi/USB/UART. Works on EP, NOT S1.
     Reference call shapes are captured in EpSdkReference below for a future EP integration.
  B. Serial/UART bridge to an external controller (e.g. ESP32) that speaks the robot bus.
  C. Community reverse-engineered S1 Wi-Fi protocol (unofficial, fragile, firmware-dependent).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .base import Camera, Chassis, Gimbal, IMU, Motor, S1HAL
from .params import (
    default_camera_spec, default_chassis_limits, default_gimbal_limits,
    default_imu_spec, default_motor_limits,
)
from .safety import SafetyConfig, SafetyLayer
from .types import (
    CameraSpec, Capabilities, ChassisCommand, ChassisLimits, GimbalCommand, GimbalLimits,
    HALCommand, HALState, IMUSpec, MotorLimits, SafetyStatus, CONTROL_DT, RAD2DEG,
)


class HardwareDisabled(RuntimeError):
    """Raised when real-hardware access is attempted without explicit enablement."""


class TransportNotImplemented(NotImplementedError):
    """Raised by placeholder transports: the real bus I/O is intentionally not wired."""


# ── Transport placeholders ───────────────────────────────────────────────────────────────
class Transport:
    """Interface a real transport must implement. Placeholder I/O raises."""

    name = "abstract"

    def open(self) -> None:
        raise TransportNotImplemented(f"{self.name}.open() is a placeholder; wire real I/O here")

    def close(self) -> None:
        raise TransportNotImplemented(f"{self.name}.close() is a placeholder")

    def send(self, payload: bytes) -> None:
        raise TransportNotImplemented(f"{self.name}.send() is a placeholder")

    def recv(self, timeout_s: float = 0.1) -> bytes:
        raise TransportNotImplemented(f"{self.name}.recv() is a placeholder")


class SerialTransport(Transport):
    """UART/serial bridge placeholder (route B). Default baud 115200 per EP sensor-adapter UART."""

    name = "serial"

    def __init__(self, port: str = "COM3", baud: int = 115200) -> None:
        self.port = port
        self.baud = baud


class NetworkTransport(Transport):
    """TCP/UDP placeholder (route A plaintext SDK). EP direct-connect IP 192.168.2.1:40923."""

    name = "network"

    def __init__(self, host: str = "192.168.2.1", port: int = 40923, proto: str = "tcp") -> None:
        self.host = host
        self.port = port
        self.proto = proto


# ── EP plaintext command formatting (reference only; NOT sent by this skeleton) ──────────
def ep_enter_sdk() -> bytes:
    return b"command;"


def ep_quit_sdk() -> bytes:
    return b"quit;"


def ep_chassis_speed(vx_m_s: float, vy_m_s: float, wz_deg_s: float) -> bytes:
    # EP plaintext: chassis speed x {m/s} y {m/s} z {deg/s}. Sign must be calibrated per robot.
    return f"chassis speed x {vx_m_s:.3f} y {vy_m_s:.3f} z {wz_deg_s:.2f};".encode()


def ep_gimbal_moveto(yaw_deg: float, pitch_deg: float, speed_deg_s: float = 60.0) -> bytes:
    # EP plaintext gimbal moveto uses DJI convention (pitch UP positive). Calibrate sign.
    return (f"gimbal moveto p {pitch_deg:.2f} y {yaw_deg:.2f} "
            f"vp {speed_deg_s:.1f} vy {speed_deg_s:.1f};").encode()


@dataclass
class EpSdkReference:
    """Reference shapes for a future EP official-Python-SDK integration (route A).

    These are the documented call signatures from dji-sdk/RoboMaster-SDK, captured so an
    implementer does not have to re-derive them. They are NOT invoked here (S1 unsupported).
    """
    connect: str = "robot.initialize(conn_type='sta'|'ap'|'rndis'|'serial')"
    enter_sdk: str = "robot.set_robot_mode('free')"
    chassis: str = "robot.chassis.drive_speed(x=m/s, y=m/s, z=deg/s, timeout=...)"
    gimbal_speed: str = "robot.gimbal.drive_speed(pitch_speed=deg/s, yaw_speed=deg/s)"
    gimbal_moveto: str = "robot.gimbal.moveto(pitch=deg, yaw=deg, pitch_speed=, yaw_speed=)"
    gimbal_sub_angle: str = "robot.gimbal.sub_angle(freq=20, callback=...)"
    video: str = "robot.camera.start_video_stream(display=False); robot.camera.read_cv2_image()"
    note: str = "EP/EP Core only; S1 has no open external SDK. Calibrate all signs on a stand."


@dataclass
class SignCalibration:
    """Per-axis sign multipliers mapping canonical HAL units to the robot's convention.

    Defaults are 1.0 (identity) and MUST be verified on a suspended stand before ground use.
    Canonical gimbal pitch is DOWN-positive (sim); DJI is UP-positive, so a real EP typically
    needs gimbal_pitch_sign = -1. Never assume; measure.
    """
    chassis_vx: float = 1.0
    chassis_vy: float = 1.0
    chassis_wz: float = 1.0
    gimbal_yaw: float = 1.0
    gimbal_pitch: float = -1.0
    verified_on_stand: bool = False


@dataclass
class RealConfig:
    allow_real_hardware: bool = False
    route: str = "A"                     # A=EP SDK, B=serial bridge, C=community S1 Wi-Fi
    transport: str = "network"           # network|serial
    host: str = "192.168.2.1"
    port: int = 40923
    serial_port: str = "COM3"
    baud: int = 115200
    sign: SignCalibration = field(default_factory=SignCalibration)


# ── Subsystem stubs: reads raise (no telemetry source), commands stage for the bus ───────
class _RealMotor(Motor):
    def __init__(self, hal: "RealHAL") -> None:
        self._hal = hal

    def set_wheel_speeds(self, speeds_rad_s: Sequence[float]) -> None:
        self._hal._pending_wheel = tuple(float(s) for s in speeds_rad_s)

    def read_wheel_speeds(self) -> tuple[float, float, float, float]:
        raise TransportNotImplemented("RealHAL motor telemetry not wired (placeholder)")

    @property
    def limits(self) -> MotorLimits:
        return self._hal._motor_limits


class _RealGimbal(Gimbal):
    def __init__(self, hal: "RealHAL") -> None:
        self._hal = hal

    def move_to(self, yaw_rad: float, pitch_rad: float) -> None:
        self._hal._pending_gimbal = GimbalCommand(yaw_rad=yaw_rad, pitch_rad=pitch_rad)

    def drive_rate(self, yaw_rate_rad_s: float, pitch_rate_rad_s: float) -> None:
        self._hal._pending_gimbal = GimbalCommand(use_rate=True, yaw_rate_rad_s=yaw_rate_rad_s,
                                                pitch_rate_rad_s=pitch_rate_rad_s)

    def read_angles(self) -> tuple[float, float]:
        raise TransportNotImplemented("RealHAL gimbal telemetry not wired (placeholder)")

    def read_rates(self) -> tuple[float, float]:
        raise TransportNotImplemented("RealHAL gimbal telemetry not wired (placeholder)")

    def stop(self) -> None:
        self._hal._pending_gimbal = GimbalCommand(use_rate=True)

    @property
    def limits(self) -> GimbalLimits:
        return self._hal._gimbal_limits


class _RealCamera(Camera):
    def __init__(self, hal: "RealHAL") -> None:
        self._hal = hal

    def start_stream(self) -> None:
        raise TransportNotImplemented("RealHAL camera stream not wired (placeholder)")

    def stop_stream(self) -> None:
        pass

    def read_rgb(self) -> np.ndarray:
        raise TransportNotImplemented("RealHAL camera read not wired (placeholder)")

    @property
    def spec(self) -> CameraSpec:
        return self._hal._camera_spec


class _RealIMU(IMU):
    def __init__(self, hal: "RealHAL") -> None:
        self._hal = hal

    def read_gyro(self) -> tuple[float, float, float]:
        raise TransportNotImplemented("RealHAL IMU not wired (placeholder)")

    def read_accel(self) -> tuple[float, float, float]:
        raise TransportNotImplemented("RealHAL IMU not wired (placeholder)")

    def read_attitude(self) -> tuple[float, float, float]:
        raise TransportNotImplemented("RealHAL IMU not wired (placeholder)")

    @property
    def spec(self) -> IMUSpec:
        return self._hal._imu_spec


class _RealChassis(Chassis):
    def __init__(self, hal: "RealHAL") -> None:
        self._hal = hal

    def drive_velocity(self, vx: float, vy: float, wz: float) -> None:
        self._hal._pending_chassis = ChassisCommand(vx=vx, vy=vy, wz=wz)

    def read_velocity(self) -> tuple[float, float, float]:
        raise TransportNotImplemented("RealHAL chassis telemetry not wired (placeholder)")

    def read_pose(self) -> tuple[float, float, float]:
        raise TransportNotImplemented("RealHAL chassis telemetry not wired (placeholder)")

    def stop(self) -> None:
        self._hal._pending_chassis = ChassisCommand(0.0, 0.0, 0.0)

    @property
    def limits(self) -> ChassisLimits:
        return self._hal._chassis_limits


class RealHAL(S1HAL):
    """Real-hardware skeleton. Safety implemented; bus I/O is a gated placeholder."""

    def __init__(
        self,
        config: RealConfig | None = None,
        chassis_limits: ChassisLimits | None = None,
        gimbal_limits: GimbalLimits | None = None,
        safety_cfg: SafetyConfig | None = None,
    ) -> None:
        self.cfg = config or RealConfig()
        self._chassis_limits = chassis_limits or default_chassis_limits("first")
        self._gimbal_limits = gimbal_limits or default_gimbal_limits("real")
        self._motor_limits = default_motor_limits("real")
        self._camera_spec = default_camera_spec("real")
        self._imu_spec = default_imu_spec()
        self._safety = SafetyLayer(self._chassis_limits, self._gimbal_limits, safety_cfg)
        self._connected = False
        self._pending_chassis = ChassisCommand()
        self._pending_gimbal = GimbalCommand()
        self._pending_wheel = None
        self._transport: Transport | None = None
        self.ep_reference = EpSdkReference()
        self.motor: Motor = _RealMotor(self)
        self.gimbal: Gimbal = _RealGimbal(self)
        self.camera: Camera = _RealCamera(self)
        self.imu: IMU = _RealIMU(self)
        self.chassis: Chassis = _RealChassis(self)

    def _make_transport(self) -> Transport:
        if self.cfg.transport == "serial":
            return SerialTransport(self.cfg.serial_port, self.cfg.baud)
        return NetworkTransport(self.cfg.host, self.cfg.port)

    def connect(self) -> None:
        if not self.cfg.allow_real_hardware:
            raise HardwareDisabled(
                "RealHAL.connect() refused: allow_real_hardware=False. "
                "S1 has no open SDK; enable only after choosing a route and a stand test."
            )
        if not self.cfg.sign.verified_on_stand:
            raise HardwareDisabled(
                "RealHAL.connect() refused: sign calibration not verified on a suspended stand."
            )
        self._transport = self._make_transport()
        # Placeholder: real I/O is intentionally not implemented.
        self._transport.open()  # raises TransportNotImplemented
        self._connected = True

    def disconnect(self) -> None:
        self._safety.disarm("disconnect")
        if self._transport is not None:
            try:
                self._transport.close()
            except TransportNotImplemented:
                pass
        self._transport = None
        self._connected = False

    def step(self, cmd: HALCommand | None = None) -> HALState:
        if cmd is not None:
            self._pending_chassis = cmd.chassis
            self._pending_gimbal = cmd.gimbal
            raw = cmd
        else:
            raw = HALCommand(chassis=self._pending_chassis, gimbal=self._pending_gimbal)
        # Safety is real even though the bus is not: evaluate before any transmit.
        safe, reason = self._safety.evaluate(raw, None, telemetry_required=False)
        if not self._connected:
            # No hardware path: return a disarmed/zero state, never fabricate telemetry.
            return HALState(connected=False, valid=False,
                            extra={"safety_reason": reason, "note": "RealHAL bus not wired"})
        # Connected only after a real transport is implemented; placeholder raises here.
        assert self._transport is not None
        self._transport.send(ep_chassis_speed(safe.chassis.vx, safe.chassis.vy,
                                              safe.chassis.wz * RAD2DEG))
        raise TransportNotImplemented("RealHAL transmit path not wired (placeholder)")

    def read_state(self) -> HALState:
        return HALState(connected=self._connected, valid=False,
                        extra={"note": "RealHAL telemetry not wired (placeholder)"})

    def arm(self) -> tuple[bool, str]:
        return self._safety.arm()

    def disarm(self, reason: str = "disarmed") -> None:
        self._safety.disarm(reason)

    def estop(self, reason: str = "operator_estop") -> None:
        self._safety.estop(reason)

    def clear_estop(self) -> tuple[bool, str]:
        return self._safety.clear_estop()

    def safety_status(self) -> SafetyStatus:
        return self._safety.status()

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(has_camera=False, has_telemetry=False, has_gimbal_target=False,
                            has_wheel_speed=False, is_real=True, backend="real:skeleton",
                            transport=self.cfg.transport)

    @property
    def control_hz(self) -> float:
        return 1.0 / CONTROL_DT


__all__ = [
    "RealHAL", "RealConfig", "SignCalibration", "EpSdkReference",
    "Transport", "SerialTransport", "NetworkTransport",
    "HardwareDisabled", "TransportNotImplemented",
    "ep_enter_sdk", "ep_quit_sdk", "ep_chassis_speed", "ep_gimbal_moveto",
]
