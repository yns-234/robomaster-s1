"""Abstract hardware interfaces: Motor / Gimbal / Camera / IMU / Chassis + composite S1HAL.

Every backend implements these so a policy or teleop loop is backend-agnostic. Units and
frame conventions are fixed in types.py. Subsystem command methods stage intent; the
composite `S1HAL.step(cmd)` is the authoritative one-tick entry (safety -> actuate -> read).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from .types import (
    CameraSpec,
    Capabilities,
    ChassisLimits,
    GimbalLimits,
    HALCommand,
    HALState,
    IMUSpec,
    MotorLimits,
    SafetyStatus,
)


class Motor(ABC):
    """Four per-wheel brushless drives (M3508I-like), X-config mecanum."""

    @abstractmethod
    def set_wheel_speeds(self, speeds_rad_s: Sequence[float]) -> None:
        """Command (fl, fr, rl, rr) wheel angular speeds [rad/s]."""

    @abstractmethod
    def read_wheel_speeds(self) -> tuple[float, float, float, float]:
        """Actual (fl, fr, rl, rr) wheel speeds [rad/s]."""

    @property
    @abstractmethod
    def limits(self) -> MotorLimits: ...


class Gimbal(ABC):
    """Two-axis gimbal. Canonical frame: yaw CCW+, pitch DOWN+ (see types.py)."""

    @abstractmethod
    def move_to(self, yaw_rad: float, pitch_rad: float) -> None:
        """Absolute target [rad] in the canonical frame (rate-limited by SafetyLayer)."""

    @abstractmethod
    def drive_rate(self, yaw_rate_rad_s: float, pitch_rate_rad_s: float) -> None:
        """Velocity mode [rad/s]."""

    @abstractmethod
    def read_angles(self) -> tuple[float, float]:
        """(yaw, pitch) [rad] canonical frame."""

    @abstractmethod
    def read_rates(self) -> tuple[float, float]:
        """(yaw_rate, pitch_rate) [rad/s]."""

    @abstractmethod
    def stop(self) -> None:
        """Zero gimbal rate (hold position)."""

    @property
    @abstractmethod
    def limits(self) -> GimbalLimits: ...


class Camera(ABC):
    """Onboard camera. read_rgb returns uint8 (H, W, 3) RGB."""

    @abstractmethod
    def start_stream(self) -> None: ...

    @abstractmethod
    def stop_stream(self) -> None: ...

    @abstractmethod
    def read_rgb(self) -> np.ndarray:
        """Latest frame, uint8 (H, W, 3), RGB order. Raises if stream unavailable."""

    @property
    @abstractmethod
    def spec(self) -> CameraSpec: ...


class IMU(ABC):
    """Inertial measurement unit. Body-frame gyro/accel, world z-up attitude."""

    @abstractmethod
    def read_gyro(self) -> tuple[float, float, float]:
        """Body angular velocity [rad/s]."""

    @abstractmethod
    def read_accel(self) -> tuple[float, float, float]:
        """Body specific force [m/s^2], includes gravity."""

    @abstractmethod
    def read_attitude(self) -> tuple[float, float, float]:
        """(roll, pitch, yaw) [rad], world z-up."""

    @property
    @abstractmethod
    def spec(self) -> IMUSpec: ...


class Chassis(ABC):
    """Mecanum chassis. Body-frame velocity command, world pose read-back."""

    @abstractmethod
    def drive_velocity(self, vx: float, vy: float, wz: float) -> None:
        """Command body twist: vx forward+ [m/s], vy left+ [m/s], wz CCW+ [rad/s]."""

    @abstractmethod
    def read_velocity(self) -> tuple[float, float, float]:
        """Actual body twist (vbx, vby, wbz) [m/s, m/s, rad/s]."""

    @abstractmethod
    def read_pose(self) -> tuple[float, float, float]:
        """World pose (x, y, yaw) [m, m, rad]."""

    @abstractmethod
    def stop(self) -> None:
        """Zero chassis velocity."""

    @property
    @abstractmethod
    def limits(self) -> ChassisLimits: ...


class S1HAL(ABC):
    """Composite hardware abstraction layer owning the five subsystems + lifecycle/safety."""

    motor: Motor
    gimbal: Gimbal
    camera: Camera
    imu: IMU
    chassis: Chassis

    @abstractmethod
    def connect(self) -> None:
        """Bring the backend up. Real backends MUST gate on explicit hardware permission."""

    @abstractmethod
    def disconnect(self) -> None:
        """Safe-zero and tear down. Idempotent."""

    @abstractmethod
    def step(self, cmd: HALCommand | None = None) -> HALState:
        """One control tick: SafetyLayer gate -> actuate -> advance -> read HALState.

        If cmd is None, the pending subsystem commands are used. Returns read-back state.
        """

    @abstractmethod
    def read_state(self) -> HALState:
        """Read current state without actuating or advancing."""

    @abstractmethod
    def arm(self) -> tuple[bool, str]:
        """Explicitly arm motion. Refused while e-stop is latched."""

    @abstractmethod
    def disarm(self, reason: str = "disarmed") -> None: ...

    @abstractmethod
    def estop(self, reason: str = "operator_estop") -> None:
        """Latch e-stop: zero motion, refuse commands until clear_estop + re-arm."""

    @abstractmethod
    def clear_estop(self) -> tuple[bool, str]:
        """Clear the latch but stay disarmed; an explicit arm() is still required."""

    @abstractmethod
    def safety_status(self) -> SafetyStatus: ...

    @property
    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @property
    @abstractmethod
    def control_hz(self) -> float: ...

    def close(self) -> None:
        """Alias for disconnect() so `with`-style cleanup is uniform."""
        self.disconnect()


__all__ = ["Motor", "Gimbal", "Camera", "IMU", "Chassis", "S1HAL"]
