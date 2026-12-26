"""Canonical data types, units and frame conventions for the S1 hardware abstraction layer.

ONE canonical frame is shared by every backend (SimHAL / MockRealHAL / RealHAL) so a
policy exported from simulation drives any backend without a silent sign flip:

  Chassis (body frame, right-handed, Z up):
    vx  forward positive   [m/s]
    vy  left    positive   [m/s]
    wz  CCW     positive   [rad/s]
  Gimbal (relative to chassis):
    yaw   CCW positive     [rad]   (absolute target or rate)
    pitch DOWN positive    [rad]   <-- SIM / POLICY convention (matches phys_rl_env.py
                                       and deploy/robomaster/runtime/protocols.py).
                                       The real DJI gimbal reports pitch UP positive, so
                                       RealHAL applies a calibrated sign at the transport
                                       boundary (see params.py / CALIBRATION). Never assume
                                       the sign is verified before a bench calibration.
  IMU:
    gyro   body frame      [rad/s]
    accel  body frame      [m/s^2]  (includes gravity)
    attitude roll/pitch/yaw world z-up [rad]
  Camera:
    RGB uint8, shape (H, W, 3), channel order RGB.

Frequency: the control tick is 20 Hz by default (CONTROL_DT = 0.05 s), matching the sim
lane and deploy/robomaster/bridge/config_v2.json. Telemetry push on real hardware supports
{1, 5, 10, 20, 30, 50} Hz (official plaintext SDK); 50 Hz is the ceiling.

Safety: every command passes SafetyLayer (default disarmed, explicit ARM, heartbeat
watchdog, latched e-stop, clamp + gimbal rate/step limit). No fire/blaster command exists
anywhere in this package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

# Canonical control tick (s) and frequency (Hz). Aligned with the sim lane CONTROL_DT.
CONTROL_DT = 0.05
CONTROL_HZ = 20.0


@dataclass(frozen=True)
class ChassisLimits:
    """Body-frame velocity envelope [m/s, m/s, rad/s]. Asymmetric forward/backward."""

    vx_min: float = -0.36
    vx_max: float = 0.50
    vy_limit: float = 0.40
    wz_limit: float = 1.50


@dataclass(frozen=True)
class GimbalLimits:
    """Gimbal envelope in the canonical (pitch DOWN positive) frame [rad, rad/s]."""

    yaw_limit_rad: float = math.radians(250.0)
    pitch_min_rad: float = math.radians(-20.0)
    pitch_max_rad: float = math.radians(35.0)
    max_rate_rad_s: float = math.radians(540.0)
    max_step_rad: float = math.radians(540.0) * CONTROL_DT  # 27 deg per 20 Hz tick


@dataclass(frozen=True)
class MotorLimits:
    """Per-wheel brushless drive envelope and mecanum geometry.

    wheel_radius_m defaults to the repository CAD wheel (0.05754 m), the one the MuJoCo
    model is built from. The shipped robot's wheel is 0.050 m (official, 100 mm diameter),
    and the two differ by 15% in commanded speed. Build this through
    params.default_motor_limits(backend) so the radius follows the backend.
    """

    max_wheel_rad_s: float = 18.0
    max_accel_rad_s2: float = 80.0
    tau_s: float = 0.05
    wheel_radius_m: float = 0.05754
    half_wheelbase_m: float = 0.1100
    half_track_m: float = 0.09392
    roller_angle_deg: float = 45.0
    # False when max_wheel_rad_s is derived from a published spec instead of measured on
    # this car. Default True keeps every existing construction site unchanged; the real
    # backend sets it False until a bench measurement is passed in.
    ceiling_confirmed: bool = True


@dataclass(frozen=True)
class CameraSpec:
    """Onboard camera description. Sim renders 128x72; real link is 720p30 (see params)."""

    width: int = 128
    height: int = 72
    fov_deg: float = 60.0
    fps: float = 30.0
    latency_s: float = 0.0
    color_order: str = "rgb"


@dataclass(frozen=True)
class IMUSpec:
    """IMU description and noise levels (sim noise from tasks/robomaster constants)."""

    gyro_rate_hz: float = 200.0
    accel_rate_hz: float = 200.0
    attitude_rate_hz: float = 20.0
    gyro_noise_rad_s: float = 0.02
    accel_noise_m_s2: float = 0.05


@dataclass
class ChassisCommand:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


@dataclass
class GimbalCommand:
    """Absolute target (canonical frame) by default; set use_rate for velocity mode."""

    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    use_rate: bool = False
    yaw_rate_rad_s: float = 0.0
    pitch_rate_rad_s: float = 0.0


@dataclass
class HALCommand:
    """One control tick of intent. SafetyLayer gates/clamps before actuation."""

    chassis: ChassisCommand = field(default_factory=ChassisCommand)
    gimbal: GimbalCommand = field(default_factory=GimbalCommand)
    estop: bool = False
    source: str = "policy"


@dataclass
class HALState:
    """One frame of read-back state in the canonical frame. rgb is optional (camera off)."""

    connected: bool = False
    valid: bool = False
    age_s: float = 0.0
    t_sim: float = 0.0
    # chassis pose (world) and body twist
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_rad: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    vbx_m_s: float = 0.0
    vby_m_s: float = 0.0
    vbz_m_s: float = 0.0
    wbz_rad_s: float = 0.0
    # gimbal (canonical: pitch DOWN positive)
    gimbal_yaw_rad: float = 0.0
    gimbal_pitch_rad: float = 0.0
    gimbal_yaw_rate_rad_s: float = 0.0
    gimbal_pitch_rate_rad_s: float = 0.0
    # wheels (fl, fr, rl, rr) [rad/s]
    wheel_rad_s: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # IMU
    gyro_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    battery_pct: float = 100.0
    rgb: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Capabilities:
    """What a backend can actually do. Honest flags drive policy/observer selection."""

    has_camera: bool = False
    has_telemetry: bool = False
    has_gimbal_target: bool = False
    has_wheel_speed: bool = False
    is_real: bool = False
    backend: str = "base"
    transport: str = "none"


@dataclass(frozen=True)
class SafetyStatus:
    armed: bool = False
    estop_latched: bool = False
    reason: str = "disarmed"


__all__ = [
    "DEG2RAD", "RAD2DEG", "CONTROL_DT", "CONTROL_HZ",
    "ChassisLimits", "GimbalLimits", "MotorLimits", "CameraSpec", "IMUSpec",
    "ChassisCommand", "GimbalCommand", "HALCommand", "HALState",
    "Capabilities", "SafetyStatus",
]
