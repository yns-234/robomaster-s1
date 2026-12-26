"""s1_hal: a hardware abstraction layer for the RoboMaster S1 sim-to-real path.

One contract (S1HAL + Motor/Gimbal/Camera/IMU/Chassis), three backends:
  * SimHAL       - wraps the real-physics MuJoCo lane (fully implemented).
  * MockRealHAL  - hardware-free loopback/replay stand-in (fully implemented as a mock).
  * RealHAL      - real-hardware skeleton; safety implemented, bus I/O is a gated placeholder.

HONEST STATUS: the RoboMaster S1 has no publicly released external SDK. SimHAL and MockRealHAL
run today; RealHAL cannot drive a real S1 yet (see real_hal.py and docs/04). All units, frames,
rates and limits are centralized in types.py / params.py; real-spec values carry provenance.

English-only package per repository rules. The Chinese teaching doc lives in train_runs/docs.
"""

from .base import Camera, Chassis, Gimbal, IMU, Motor, S1HAL
from .appearance_visibility import AppearanceVisibility, MultiScaleVisibility
from .blind_guard import ActionScaling, BlindGuard, BlindGuardConfig
from .first_drive import RealFirstDriveProfile, dji_up_positive_to_canonical
from .mock_real_hal import MockRealHAL
from .params import (
    ParamRow, default_camera_spec, default_chassis_limits, default_gimbal_limits,
    default_imu_spec, default_motor_limits, real_param_table,
)
from .real_hal import (
    EpSdkReference, HardwareDisabled, NetworkTransport, RealConfig, RealHAL,
    SerialTransport, SignCalibration, Transport, TransportNotImplemented,
)
from .safety import SafetyConfig, SafetyLayer
from .sim_hal import SimHAL
from .types import (
    CONTROL_DT, CONTROL_HZ, CameraSpec, Capabilities, ChassisCommand, ChassisLimits,
    GimbalCommand, GimbalLimits, HALCommand, HALState, IMUSpec, MotorLimits, SafetyStatus,
)


def make_hal(backend: str = "sim", **kwargs) -> S1HAL:
    """Factory: backend in {"sim", "mock", "real"}. Extra kwargs forwarded to the backend."""
    if backend == "sim":
        return SimHAL(**kwargs)
    if backend in ("mock", "mock_real"):
        return MockRealHAL(**kwargs)
    if backend == "real":
        return RealHAL(**kwargs)
    raise ValueError(f"unknown backend {backend!r}; choose sim|mock|real")


__all__ = [
    "S1HAL", "Motor", "Gimbal", "Camera", "IMU", "Chassis",
    "SimHAL", "MockRealHAL", "RealHAL", "make_hal",
    "SafetyLayer", "SafetyConfig",
    "BlindGuard", "BlindGuardConfig", "ActionScaling", "AppearanceVisibility",
    "MultiScaleVisibility",
    "RealFirstDriveProfile", "dji_up_positive_to_canonical",
    "RealConfig", "SignCalibration", "EpSdkReference",
    "Transport", "SerialTransport", "NetworkTransport",
    "HardwareDisabled", "TransportNotImplemented",
    "HALCommand", "HALState", "ChassisCommand", "GimbalCommand",
    "ChassisLimits", "GimbalLimits", "MotorLimits", "CameraSpec", "IMUSpec",
    "Capabilities", "SafetyStatus", "CONTROL_DT", "CONTROL_HZ",
    "ParamRow", "real_param_table",
    "default_chassis_limits", "default_gimbal_limits", "default_motor_limits",
    "default_camera_spec", "default_imu_spec",
]
