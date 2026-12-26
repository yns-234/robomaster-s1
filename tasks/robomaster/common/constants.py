"""Hardware placeholder constants and EntityCfg builder for RoboMaster S1.

Values in the calibration block below are initial placeholders intended to be
replaced after on-ground system identification (Stage D) and real-robot sign
verification (Stage C). Do NOT put per-task reward weights or curricula here.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .assets import S1_XML

# ── Joint / actuator naming (single source of truth) ──────────────────────
CHASSIS_JOINTS: tuple[str, ...] = ("base_x", "base_y", "base_yaw")
CHASSIS_ACTUATORS: tuple[str, ...] = ("act_bx", "act_by", "act_byaw")

GIMBAL_JOINTS: tuple[str, ...] = ("gimbal_yaw", "gimbal_pitch")
GIMBAL_ACTUATORS: tuple[str, ...] = ("act_gyaw", "act_gpitch")

ALL_JOINTS: tuple[str, ...] = CHASSIS_JOINTS + GIMBAL_JOINTS
ALL_ACTUATORS: tuple[str, ...] = CHASSIS_ACTUATORS + GIMBAL_ACTUATORS

# ── Control timing (20 Hz matches Stage-6 PC deploy loop) ─────────────────
SIM_TIMESTEP_S: float = 0.005
SIM_DECIMATION: int = 10
CONTROL_DT_S: float = SIM_TIMESTEP_S * SIM_DECIMATION  # 0.05 s = 20 Hz

# ── Placeholder hardware limits (recalibrate in Stage D) ──────────────────
# Conservative low-speed envelope for initial sim-to-real transfer; the real
# S1 firmware allows up to 3.5 m/s forward, 2.5 m/s backward, 2.8 m/s lateral
# and 600 deg/s (~10.47 rad/s) yaw (DJI official specs).  Batch-2 realism keeps
# the low-speed envelope but reproduces the official front/back/lateral
# asymmetry ratios.
MAX_LIN_VEL_MPS: float = 0.5  # forward envelope
MAX_LIN_VEL_BWD_MPS: float = 0.36  # ~0.5 * 2.5/3.5 (backward is weaker)
MAX_LIN_VEL_LAT_MPS: float = 0.40  # ~0.5 * 2.8/3.5 (mecanum lateral is weaker)
MAX_ANG_VEL_RPS: float = 1.5

# ── Batch-2 realism: mecanum / drive-train abstractions ───────────────────
# The planar model has no wheel-floor contact, so ground traction and the
# mecanum roller slip are represented as velocity efficiency multipliers in
# BodyFrameVelocityAction instead of geom friction.  All ranges are sampled
# per environment per episode during training (domain randomization).
LATERAL_EFFICIENCY_RANGE: tuple[float, float] = (0.85, 1.0)
TRACTION_RANGE: tuple[float, float] = (0.90, 1.0)
MOTOR_TAU_RANGE_S: tuple[float, float] = (0.03, 0.10)  # first-order response lag
# Deterministic nominal values used when play=True (eval / export).
LATERAL_EFFICIENCY_NOMINAL: float = 0.925
TRACTION_NOMINAL: float = 0.95
MOTOR_TAU_NOMINAL_S: float = 0.065

# Placeholder motor deadzones (0 until measured on-ground in Stage D).
DEFAULT_DEADZONE_LIN_MPS: float = 0.0
DEFAULT_DEADZONE_ANG_RPS: float = 0.0

# Placeholder sensor noise levels (uniform +/- bounds).
# Angular velocity corresponds to chassis.sub_imu gyro_z (NOT sub_velocity vbz).
IMU_ANG_VEL_NOISE: float = 0.05  # rad/s

# ── DJI RoboMaster S1 official gimbal limits (aligned 2026-12) ─────────────
# Source: https://www.dji.com/global/mobile/support/product/robomaster-s1
# Control range:  yaw +/-250 deg, pitch -20..+35 deg.
# Mechanical:     yaw +/-270 deg, pitch -24..+41 deg.
# Max rotation speed: 540 deg/s (= 9.4248 rad/s; at 20 Hz -> 0.4712 rad/step).
GIMBAL_YAW_CONTROL_RAD: float = math.radians(250.0)
GIMBAL_YAW_MECH_RAD: float = math.radians(270.0)
GIMBAL_PITCH_CONTROL_RAD: tuple[float, float] = (math.radians(-20.0), math.radians(35.0))
GIMBAL_PITCH_MECH_RAD: tuple[float, float] = (math.radians(-24.0), math.radians(41.0))
GIMBAL_MAX_SPEED_RPS: float = math.radians(540.0)
GIMBAL_MAX_STEP_RAD: float = GIMBAL_MAX_SPEED_RPS * CONTROL_DT_S

# ── Batch-3 vision scaffolding: on-board camera (sim placeholder) ──────────
# DJI S1 camera official specs: 120 deg diagonal FOV, 1/4" CMOS 5 MP,
# FHD 1920x1080 @30 fps video, max photo 2560x1440. Training renders 16:9
# (96x54) matching the FHD stream aspect; 640x360 preview is also 16:9.
# MuJoCo cameras are specified by a *vertical* fovy, so the diagonal figure is
# converted with `camera_fovy_from_diagonal_fov()` for a 16:9 image.
# Mount pose is anchored to the v4 CAD camera module (extracted from ysh3d CATIA
# project 542976): the measured lens bezel (node 605) is centred at
# (0.061, 0, 0.0375) m in gimbal_pitch_link frame with lens front at x=0.067 m.
# The render anchor (0.068, 0, 0.050) sits 1 mm ahead of the lens front and at
# the top edge of the bezel (z=0.049) so the real CAD gun barrel stays at the
# bottom edge of the 10-deg-down FOV instead of blocking its centre.  Geometric
# centre (0.061, 0, 0.0375) still describes the physical lens in the XML comment.
# Camera is rigidly mounted on gimbal_pitch_link (pans/tilts with the gimbal).
# Real S1 camera stream to PC is HARDWARE-UNVERIFIED (external camera fallback).
CAMERA_NAME: str = "front_camera"
CAMERA_PARENT_BODY: str = "robot/gimbal_pitch_link"
CAMERA_POS_IN_HEAD: tuple[float, float, float] = (0.068, 0.0, 0.050)
CAMERA_PITCH_DOWN_DEG: float = 10.0
CAMERA_DIAG_FOV_DEG: float = 120.0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 360


def camera_fovy_from_diagonal_fov(
    diagonal_fov_deg: float, width: int, height: int
) -> float:
    """Convert a diagonal field of view to MuJoCo's vertical fovy (degrees).

    tan(diag/2)^2 = tan(horizontal/2)^2 + tan(vertical/2)^2 and
    tan(horizontal/2) = (width/height) * tan(vertical/2), hence
    tan(vertical/2) = tan(diag/2) / sqrt(1 + aspect^2).
    """
    aspect = width / height
    tan_v = math.tan(math.radians(diagonal_fov_deg) / 2.0) / math.sqrt(1.0 + aspect**2)
    return 2.0 * math.degrees(math.atan(tan_v))


def camera_quat_pitch_down(pitch_down_deg: float) -> tuple[float, float, float, float]:
    """Camera quaternion (w, x, y, z) for a forward-looking camera pitched down.

    MuJoCo camera frame: +X right, +Y up, +Z backward (it looks along -Z).
    In the S1 body frame (+X forward, +Y left, +Z up) the camera looks along
    +X, so its axes are:
      x_cam = -Y_body (right), y_cam = +Z_body (up), z_cam = -X_body (backward).
    Pitching down by theta rotates the forward direction toward -Z_body.
    ``mju_mat2Quat`` takes a row-major rotation matrix whose *columns* are the
    camera axes expressed in the parent (body) frame.
    """
    th = math.radians(pitch_down_deg)
    x_axis = np.array([0.0, -1.0, 0.0])
    y_axis = np.array([math.sin(th), 0.0, math.cos(th)])
    z_axis = np.array([-math.cos(th), 0.0, math.sin(th)])
    rot = np.column_stack([x_axis, y_axis, z_axis])
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot, dtype=np.float64).ravel())
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def get_spec(asset: Path | None = None) -> mujoco.MjSpec:
    """Load the RoboMaster S1 MjSpec from XML."""
    path = Path(asset) if asset is not None else S1_XML
    if not path.exists():
        raise FileNotFoundError(f"RoboMaster S1 XML not found: {path}")
    return mujoco.MjSpec.from_file(str(path))


def get_s1_robot_cfg(asset: Path | None = None) -> EntityCfg:
    """Build the mjlab EntityCfg wrapping the XML actuators."""
    return EntityCfg(
        spec_fn=lambda: get_spec(asset),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={name: 0.0 for name in ALL_JOINTS},
            joint_vel={name: 0.0 for name in ALL_JOINTS},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(
                    target_names_expr=CHASSIS_JOINTS,
                    command_field="velocity",
                ),
                XmlActuatorCfg(
                    target_names_expr=GIMBAL_JOINTS,
                    command_field="position",
                ),
            ),
        ),
    )


__all__ = [
    "ALL_ACTUATORS",
    "ALL_JOINTS",
    "CAMERA_DIAG_FOV_DEG",
    "CAMERA_HEIGHT",
    "CAMERA_NAME",
    "CAMERA_PARENT_BODY",
    "CAMERA_PITCH_DOWN_DEG",
    "CAMERA_POS_IN_HEAD",
    "CAMERA_WIDTH",
    "CHASSIS_ACTUATORS",
    "CHASSIS_JOINTS",
    "CONTROL_DT_S",
    "camera_fovy_from_diagonal_fov",
    "camera_quat_pitch_down",
    "DEFAULT_DEADZONE_ANG_RPS",
    "DEFAULT_DEADZONE_LIN_MPS",
    "GIMBAL_ACTUATORS",
    "GIMBAL_JOINTS",
    "IMU_ANG_VEL_NOISE",
    "LATERAL_EFFICIENCY_NOMINAL",
    "LATERAL_EFFICIENCY_RANGE",
    "MAX_ANG_VEL_RPS",
    "MAX_LIN_VEL_BWD_MPS",
    "MAX_LIN_VEL_LAT_MPS",
    "MAX_LIN_VEL_MPS",
    "MOTOR_TAU_NOMINAL_S",
    "MOTOR_TAU_RANGE_S",
    "SIM_DECIMATION",
    "SIM_TIMESTEP_S",
    "TRACTION_NOMINAL",
    "TRACTION_RANGE",
    "get_s1_robot_cfg",
    "get_spec",
]
