"""MockRealHAL: a hardware-free stand-in that speaks the SAME contract as RealHAL.

Two modes:
  * loopback  - commands drive a small kinematic/servo model, telemetry is fed back with
                configurable latency/staleness. Lets a policy/teleop loop and the safety
                layer be exercised end-to-end with NO robot and NO MuJoCo.
  * replay    - plays back a recorded list of HALState frames (recorded from SimHAL or a
                real run), so downstream code can be tested against captured telemetry.

This backend is FULLY IMPLEMENTED as a mock (it is not a real-hardware path). It is the
reference for what RealHAL must return, and the substrate for the HAL self-test. It also
models the DJI-side sign convention option so sign-calibration logic can be unit-tested.
"""

from __future__ import annotations

import math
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
    HALCommand, HALState, IMUSpec, MotorLimits, SafetyStatus, CONTROL_DT,
)


def _wheel_targets(vx: float, vy: float, wz: float, r: float, arm: float,
                   max_w: float) -> tuple[float, float, float, float]:
    """Mecanum X-config inverse kinematics (matches tasks/robomaster/common geometry)."""
    w = ((vx - vy - arm * wz) / r, (vx + vy + arm * wz) / r,
         (vx + vy - arm * wz) / r, (vx - vy + arm * wz) / r)
    return tuple(min(max(x, -max_w), max_w) for x in w)  # type: ignore[return-value]


class _MockMotor(Motor):
    def __init__(self, hal: "MockRealHAL") -> None:
        self._hal = hal

    def set_wheel_speeds(self, speeds_rad_s: Sequence[float]) -> None:
        self._hal._pending_wheel = tuple(float(s) for s in speeds_rad_s)

    def read_wheel_speeds(self) -> tuple[float, float, float, float]:
        return self._hal._state.wheel_rad_s

    @property
    def limits(self) -> MotorLimits:
        return self._hal._motor_limits


class _MockGimbal(Gimbal):
    def __init__(self, hal: "MockRealHAL") -> None:
        self._hal = hal

    def move_to(self, yaw_rad: float, pitch_rad: float) -> None:
        self._hal._pending_gimbal = GimbalCommand(yaw_rad=yaw_rad, pitch_rad=pitch_rad)

    def drive_rate(self, yaw_rate_rad_s: float, pitch_rate_rad_s: float) -> None:
        self._hal._pending_gimbal = GimbalCommand(use_rate=True, yaw_rate_rad_s=yaw_rate_rad_s,
                                                pitch_rate_rad_s=pitch_rate_rad_s)

    def read_angles(self) -> tuple[float, float]:
        return (self._hal._state.gimbal_yaw_rad, self._hal._state.gimbal_pitch_rad)

    def read_rates(self) -> tuple[float, float]:
        return (self._hal._state.gimbal_yaw_rate_rad_s, self._hal._state.gimbal_pitch_rate_rad_s)

    def stop(self) -> None:
        self._hal._pending_gimbal = GimbalCommand(use_rate=True)

    @property
    def limits(self) -> GimbalLimits:
        return self._hal._gimbal_limits


class _MockCamera(Camera):
    def __init__(self, hal: "MockRealHAL") -> None:
        self._hal = hal

    def start_stream(self) -> None:
        self._hal._stream_on = True

    def stop_stream(self) -> None:
        self._hal._stream_on = False

    def read_rgb(self) -> np.ndarray:
        spec = self._hal._camera_spec
        # Deterministic synthetic frame (gradient + tick marker) so consumers can verify shape.
        h, w = spec.height, spec.width
        yy, xx = np.mgrid[0:h, 0:w]
        tick = int(self._hal._state.t_sim / CONTROL_DT) % 256
        frame = np.stack([
            ((xx * 255 // max(w - 1, 1))).astype(np.uint8),
            ((yy * 255 // max(h - 1, 1))).astype(np.uint8),
            np.full((h, w), tick, dtype=np.uint8),
        ], axis=-1)
        return frame

    @property
    def spec(self) -> CameraSpec:
        return self._hal._camera_spec


class _MockIMU(IMU):
    def __init__(self, hal: "MockRealHAL") -> None:
        self._hal = hal

    def read_gyro(self) -> tuple[float, float, float]:
        return self._hal._state.gyro_rad_s

    def read_accel(self) -> tuple[float, float, float]:
        return self._hal._state.accel_m_s2

    def read_attitude(self) -> tuple[float, float, float]:
        s = self._hal._state
        return (s.roll_rad, s.pitch_rad, s.yaw_rad)

    @property
    def spec(self) -> IMUSpec:
        return self._hal._imu_spec


class _MockChassis(Chassis):
    def __init__(self, hal: "MockRealHAL") -> None:
        self._hal = hal

    def drive_velocity(self, vx: float, vy: float, wz: float) -> None:
        self._hal._pending_chassis = ChassisCommand(vx=vx, vy=vy, wz=wz)

    def read_velocity(self) -> tuple[float, float, float]:
        s = self._hal._state
        return (s.vbx_m_s, s.vby_m_s, s.wbz_rad_s)

    def read_pose(self) -> tuple[float, float, float]:
        s = self._hal._state
        return (s.x_m, s.y_m, s.yaw_rad)

    def stop(self) -> None:
        self._hal._pending_chassis = ChassisCommand(0.0, 0.0, 0.0)

    @property
    def limits(self) -> ChassisLimits:
        return self._hal._chassis_limits


class MockRealHAL(S1HAL):
    """Hardware-free loopback/replay backend. Fully implemented as a mock."""

    def __init__(
        self,
        mode: str = "loopback",
        chassis_limits: ChassisLimits | None = None,
        gimbal_limits: GimbalLimits | None = None,
        safety_cfg: SafetyConfig | None = None,
        telemetry_latency_s: float = 0.0,
        velocity_tau_s: float = 0.10,
        dji_sign_convention: bool = False,
    ) -> None:
        if mode not in ("loopback", "replay"):
            raise ValueError(f"unknown mode {mode!r}")
        self._mode = mode
        self._chassis_limits = chassis_limits or default_chassis_limits("conservative")
        self._gimbal_limits = gimbal_limits or default_gimbal_limits("real")
        # The mock stands in for the shipped robot, so it uses the official wheel.
        self._motor_limits = default_motor_limits("real")
        self._camera_spec = default_camera_spec("real")
        self._imu_spec = default_imu_spec()
        self._safety = SafetyLayer(self._chassis_limits, self._gimbal_limits, safety_cfg)
        self._latency = telemetry_latency_s
        self._tau = velocity_tau_s
        self._dji_sign = dji_sign_convention
        self._connected = False
        self._stream_on = False
        self._pending_chassis = ChassisCommand()
        self._pending_gimbal = GimbalCommand()
        self._pending_wheel = None
        self._state = HALState(connected=False, valid=False)
        self._replay_frames: list[HALState] = []
        self._replay_idx = 0
        self._recorded: list[HALState] = []
        self._force_stale_age: float | None = None
        self.motor: Motor = _MockMotor(self)
        self.gimbal: Gimbal = _MockGimbal(self)
        self.camera: Camera = _MockCamera(self)
        self.imu: IMU = _MockIMU(self)
        self.chassis: Chassis = _MockChassis(self)

    # ── lifecycle ──────────────────────────────────────────────────────────────────
    def connect(self) -> None:
        self._connected = True
        self._state = HALState(connected=True, valid=True, t_sim=0.0, battery_pct=100.0,
                               rgb=self.camera.read_rgb() if self._stream_on else None)

    def disconnect(self) -> None:
        self._connected = False
        self._safety.disarm("disconnect")
        self._state = HALState(connected=False, valid=False)

    # ── replay / recording / fault injection ───────────────────────────────────────
    def load_replay(self, frames: Sequence[HALState]) -> None:
        self._replay_frames = list(frames)
        self._replay_idx = 0

    def recorded_frames(self) -> list[HALState]:
        return list(self._recorded)

    def inject_stale_telemetry(self, age_s: float) -> None:
        self._force_stale_age = age_s

    def clear_injections(self) -> None:
        self._force_stale_age = None

    # ── control tick ───────────────────────────────────────────────────────────────
    def step(self, cmd: HALCommand | None = None) -> HALState:
        if not self._connected:
            raise RuntimeError("MockRealHAL not connected; call connect() first")
        if cmd is not None:
            self._pending_chassis = cmd.chassis
            self._pending_gimbal = cmd.gimbal
            raw = cmd
        else:
            raw = HALCommand(chassis=self._pending_chassis, gimbal=self._pending_gimbal)

        safe, reason = self._safety.evaluate(raw, self._state, telemetry_required=True)

        if self._mode == "replay" and self._replay_frames:
            frame = self._replay_frames[min(self._replay_idx, len(self._replay_frames) - 1)]
            self._replay_idx += 1
            self._state = self._decorate(frame, reason)
        else:
            self._state = self._advance(safe, reason)

        self._recorded.append(self._state)
        return self._state

    def _advance(self, safe: HALCommand, reason: str) -> HALState:
        s = self._state
        dt = CONTROL_DT
        # Chassis: first-order velocity tracking toward the safe twist, then integrate pose.
        alpha = dt / max(self._tau, 1e-6)
        alpha = min(alpha, 1.0)
        vbx = s.vbx_m_s + alpha * (safe.chassis.vx - s.vbx_m_s)
        vby = s.vby_m_s + alpha * (safe.chassis.vy - s.vby_m_s)
        wbz = s.wbz_rad_s + alpha * (safe.chassis.wz - s.wbz_rad_s)
        yaw = s.yaw_rad + wbz * dt
        # Body twist -> world displacement (rotate by current yaw).
        dx = (vbx * math.cos(s.yaw_rad) - vby * math.sin(s.yaw_rad)) * dt
        dy = (vbx * math.sin(s.yaw_rad) + vby * math.cos(s.yaw_rad)) * dt
        x = s.x_m + dx
        y = s.y_m + dy
        # Gimbal servo.
        gl = self._gimbal_limits
        if safe.gimbal.use_rate:
            gyaw_v = safe.gimbal.yaw_rate_rad_s
            gpitch_v = safe.gimbal.pitch_rate_rad_s
            gyaw = s.gimbal_yaw_rad + gyaw_v * dt
            gpitch = s.gimbal_pitch_rad + gpitch_v * dt
        else:
            step = gl.max_step_rad
            gyaw = s.gimbal_yaw_rad + min(max(safe.gimbal.yaw_rad - s.gimbal_yaw_rad, -step), step)
            gpitch = s.gimbal_pitch_rad + min(max(safe.gimbal.pitch_rad - s.gimbal_pitch_rad, -step), step)
            gyaw_v = (gyaw - s.gimbal_yaw_rad) / dt
            gpitch_v = (gpitch - s.gimbal_pitch_rad) / dt
        gyaw = min(max(gyaw, -gl.yaw_limit_rad), gl.yaw_limit_rad)
        gpitch = min(max(gpitch, gl.pitch_min_rad), gl.pitch_max_rad)
        # Wheels from inverse kinematics of the achieved twist.
        ml = self._motor_limits
        wheels = _wheel_targets(vbx, vby, wbz, ml.wheel_radius_m,
                                ml.half_wheelbase_m + ml.half_track_m, ml.max_wheel_rad_s)
        # IMU: yaw rate on gyro-z; accel approximated from velocity change + gravity.
        ax = (vbx - s.vbx_m_s) / dt
        ay = (vby - s.vby_m_s) / dt
        gyro = (0.0, 0.0, wbz)
        accel = (ax, ay, 9.81)
        t_sim = s.t_sim + dt
        battery = max(0.0, s.battery_pct - 0.001)
        state = HALState(
            connected=True, valid=True, age_s=0.0, t_sim=t_sim,
            x_m=x, y_m=y, yaw_rad=yaw, roll_rad=0.0, pitch_rad=0.0,
            vbx_m_s=vbx, vby_m_s=vby, vbz_m_s=0.0, wbz_rad_s=wbz,
            gimbal_yaw_rad=gyaw, gimbal_pitch_rad=gpitch,
            gimbal_yaw_rate_rad_s=gyaw_v, gimbal_pitch_rate_rad_s=gpitch_v,
            wheel_rad_s=wheels, gyro_rad_s=gyro, accel_m_s2=accel,
            battery_pct=battery, rgb=self.camera.read_rgb() if self._stream_on else None,
        )
        return self._decorate(state, reason)

    def _decorate(self, state: HALState, reason: str) -> HALState:
        age = self._force_stale_age if self._force_stale_age is not None else self._latency
        state.age_s = age
        state.valid = self._connected and age <= self._safety.cfg.telemetry_timeout_s
        if self._dji_sign:
            # Report gimbal in DJI convention (pitch UP positive) for calibration testing.
            state.gimbal_pitch_rad = -state.gimbal_pitch_rad
            state.gimbal_pitch_rate_rad_s = -state.gimbal_pitch_rate_rad_s
        state.extra["safety_reason"] = reason
        return state

    def read_state(self) -> HALState:
        return self._state

    # ── safety passthrough ─────────────────────────────────────────────────────────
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
        return Capabilities(has_camera=True, has_telemetry=True, has_gimbal_target=True,
                            has_wheel_speed=True, is_real=False, backend=f"mock:{self._mode}",
                            transport="loopback")

    @property
    def control_hz(self) -> float:
        return 1.0 / CONTROL_DT


__all__ = ["MockRealHAL"]
