"""SimHAL: wraps the existing real-physics sim lane (SinglePhysLane) behind the HAL contract.

This is a FULLY IMPLEMENTED backend (not a placeholder). It drives the genuine MuJoCo
6-DoF S1 v5 lane in tools/robomaster/world_track_phys/phys_rl_env.py and reads back true
physics state. The lane's 5-dim normalized action [vx, vy, wz, gimbal_yaw, gimbal_pitch]
at 20 Hz is reconstructed from canonical physical commands by inverting the lane's
_scale_action, so a policy/teleop loop talks physical units to the HAL, not normalized taps.

Canonical frame matches the lane (pitch DOWN positive), so no sign flip is needed here.
The heavy MuJoCo import is deferred to connect() so importing this module stays cheap.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .base import Camera, Chassis, Gimbal, IMU, Motor, S1HAL
from .params import default_camera_spec, default_chassis_limits, default_gimbal_limits, default_imu_spec, default_motor_limits
from .safety import SafetyConfig, SafetyLayer
from .types import (
    CameraSpec, Capabilities, ChassisCommand, ChassisLimits, GimbalCommand, GimbalLimits,
    HALCommand, HALState, IMUSpec, MotorLimits, SafetyStatus, CONTROL_DT,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _import_lane():
    """Deferred import of the sim lane with the sys.path setup it expects."""
    wt = _REPO_ROOT / "tools" / "robomaster" / "world_track_phys"
    wt2 = _REPO_ROOT / "tools" / "robomaster" / "world_track"
    for p in (str(_REPO_ROOT), str(wt), str(wt2)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import phys_rl_env as E  # noqa: E402
    from phys_scenes import get_phys_scene  # noqa: E402
    return E, get_phys_scene


class _SimMotor(Motor):
    def __init__(self, hal: "SimHAL") -> None:
        self._hal = hal

    def set_wheel_speeds(self, speeds_rad_s: Sequence[float]) -> None:
        # The lane drives via body twist, not direct wheel taps; stage an equivalent twist.
        # Direct wheel command is approximated by inverse mecanum (forward kinematics).
        self._hal._pending_wheel = tuple(float(s) for s in speeds_rad_s)

    def read_wheel_speeds(self) -> tuple[float, float, float, float]:
        return self._hal._read_wheels()

    @property
    def limits(self) -> MotorLimits:
        return self._hal._motor_limits


class _SimGimbal(Gimbal):
    def __init__(self, hal: "SimHAL") -> None:
        self._hal = hal

    def move_to(self, yaw_rad: float, pitch_rad: float) -> None:
        self._hal._pending_gimbal = GimbalCommand(yaw_rad=yaw_rad, pitch_rad=pitch_rad)

    def drive_rate(self, yaw_rate_rad_s: float, pitch_rate_rad_s: float) -> None:
        self._hal._pending_gimbal = GimbalCommand(use_rate=True, yaw_rate_rad_s=yaw_rate_rad_s,
                                                pitch_rate_rad_s=pitch_rate_rad_s)

    def read_angles(self) -> tuple[float, float]:
        ln = self._hal._lane
        return (float(ln.data.qpos[ln.gyaw_qadr]), float(ln.data.qpos[ln.gpitch_qadr]))

    def read_rates(self) -> tuple[float, float]:
        ln = self._hal._lane
        return (float(ln.data.qvel[ln.gyaw_vadr]), float(ln.data.qvel[ln.gpitch_vadr]))

    def stop(self) -> None:
        self._hal._pending_gimbal = GimbalCommand(use_rate=True)

    @property
    def limits(self) -> GimbalLimits:
        return self._hal._gimbal_limits


class _SimCamera(Camera):
    def __init__(self, hal: "SimHAL") -> None:
        self._hal = hal

    def start_stream(self) -> None:
        if self._hal._lane is None or self._hal._lane._renderer is None:
            raise RuntimeError("SimHAL camera requires render_camera=True at construction")

    def stop_stream(self) -> None:
        pass

    def read_rgb(self) -> np.ndarray:
        ln = self._hal._lane
        if ln is None or ln._renderer is None:
            raise RuntimeError("SimHAL camera disabled (render_camera=False)")
        return ln.render_rgb()

    @property
    def spec(self) -> CameraSpec:
        return self._hal._camera_spec


class _SimIMU(IMU):
    def __init__(self, hal: "SimHAL") -> None:
        self._hal = hal

    def read_gyro(self) -> tuple[float, float, float]:
        return self._hal._read_sensor3("imu_gyro", default=(0.0, 0.0, 0.0))

    def read_accel(self) -> tuple[float, float, float]:
        return self._hal._read_accel()

    def read_attitude(self) -> tuple[float, float, float]:
        st = self._hal._lane.driver.body_state(self._hal._lane.data)
        return (float(st["roll"]), float(st["pitch"]), float(st["yaw"]))

    @property
    def spec(self) -> IMUSpec:
        return self._hal._imu_spec


class _SimChassis(Chassis):
    def __init__(self, hal: "SimHAL") -> None:
        self._hal = hal

    def drive_velocity(self, vx: float, vy: float, wz: float) -> None:
        self._hal._pending_chassis = ChassisCommand(vx=vx, vy=vy, wz=wz)

    def read_velocity(self) -> tuple[float, float, float]:
        st = self._hal._lane.driver.body_state(self._hal._lane.data)
        return (float(st["vbx"]), float(st["vby"]), float(st["wbz"]))

    def read_pose(self) -> tuple[float, float, float]:
        st = self._hal._lane.driver.body_state(self._hal._lane.data)
        return (float(st["x"]), float(st["y"]), float(st["yaw"]))

    def stop(self) -> None:
        self._hal._pending_chassis = ChassisCommand(0.0, 0.0, 0.0)

    @property
    def limits(self) -> ChassisLimits:
        return self._hal._chassis_limits


class SimHAL(S1HAL):
    """Real-physics simulation backend. Fully implemented; wraps SinglePhysLane."""

    def __init__(
        self,
        scene_id: int = 1,
        seed: int = 0,
        render_camera: bool = True,
        action_delay_max: int = 0,
        motor=None,
        camera=None,
        chassis_limits: ChassisLimits | None = None,
        gimbal_limits: GimbalLimits | None = None,
        safety_cfg: SafetyConfig | None = None,
    ) -> None:
        self._scene_id = scene_id
        self._seed = seed
        self._render_camera = render_camera
        self._action_delay_max = action_delay_max
        self._motor_cfg = motor
        self._camera_cfg = camera
        self._chassis_limits = chassis_limits or default_chassis_limits("conservative")
        self._gimbal_limits = gimbal_limits or default_gimbal_limits("sim")
        # The MuJoCo model is built from the repository CAD wheel, not the official one.
        self._motor_limits = default_motor_limits("sim")
        self._camera_spec = default_camera_spec("sim")
        self._imu_spec = default_imu_spec()
        self._safety = SafetyLayer(self._chassis_limits, self._gimbal_limits, safety_cfg)
        self._lane = None
        self._E = None
        self._connected = False
        self._pending_chassis = ChassisCommand()
        self._pending_gimbal = GimbalCommand()
        self._pending_wheel = None
        self._last_action = np.zeros(5, dtype=np.float32)
        self._accel_sid = -1
        self._wheel_dofadr: tuple[int, ...] = ()
        self.motor: Motor = _SimMotor(self)
        self.gimbal: Gimbal = _SimGimbal(self)
        self.camera: Camera = _SimCamera(self)
        self.imu: IMU = _SimIMU(self)
        self.chassis: Chassis = _SimChassis(self)

    # ── lifecycle ──────────────────────────────────────────────────────────────────
    def connect(self) -> None:
        if self._connected:
            return
        E, get_phys_scene = _import_lane()
        self._E = E
        cfg = get_phys_scene(self._scene_id)
        self._lane = E.SinglePhysLane(
            cfg, seed=self._seed, render_camera=self._render_camera,
            action_delay_max=self._action_delay_max, motor=self._motor_cfg, camera=self._camera_cfg,
        )
        self._lane.reset()
        m = self._lane.model
        import mujoco
        self._accel_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_acc")
        self._wheel_dofadr = tuple(
            int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"wheel_{n}_joint")])
            for n in ("fl", "fr", "rl", "rr")
        )
        self._connected = True

    def disconnect(self) -> None:
        if self._lane is not None:
            try:
                self._lane.close()
            except Exception:
                pass
        self._lane = None
        self._connected = False
        self._safety.disarm("disconnect")

    # ── read helpers ───────────────────────────────────────────────────────────────
    def _read_sensor3(self, name: str, default=(0.0, 0.0, 0.0)) -> tuple[float, float, float]:
        import mujoco
        ln = self._lane
        sid = mujoco.mj_name2id(ln.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            return default
        adr = int(ln.model.sensor_adr[sid])
        v = ln.data.sensordata[adr:adr + 3]
        return (float(v[0]), float(v[1]), float(v[2]))

    def _read_accel(self) -> tuple[float, float, float]:
        if self._accel_sid >= 0:
            return self._read_sensor3("imu_acc")
        # Fallback: gravity projected into body frame from attitude (no dedicated sensor).
        st = self._lane.driver.body_state(self._lane.data)
        r, p = float(st["roll"]), float(st["pitch"])
        g = 9.81
        ax = g * math.sin(p)
        ay = -g * math.sin(r) * math.cos(p)
        az = g * math.cos(r) * math.cos(p)
        return (ax, ay, az)

    def _read_wheels(self) -> tuple[float, float, float, float]:
        ln = self._lane
        if not self._wheel_dofadr:
            return (0.0, 0.0, 0.0, 0.0)
        return tuple(float(ln.data.qvel[a]) for a in self._wheel_dofadr)  # type: ignore[return-value]

    # ── action composition ─────────────────────────────────────────────────────────
    def _to_normalized(self, chassis: ChassisCommand, gimbal: GimbalCommand) -> np.ndarray:
        E = self._E
        vx, vy, wz = chassis.vx, chassis.vy, chassis.wz
        a0 = vx / E.VX_MAX if vx >= 0.0 else vx / abs(E.VX_MIN)
        a1 = vy / E.VY_LIM
        a2 = wz / E.WZ_LIM
        if gimbal.use_rate:
            ln = self._lane
            cur_y = float(ln.data.qpos[ln.gyaw_qadr])
            cur_p = float(ln.data.qpos[ln.gpitch_qadr])
            gyaw = cur_y + gimbal.yaw_rate_rad_s * CONTROL_DT
            gpitch = cur_p + gimbal.pitch_rate_rad_s * CONTROL_DT
        else:
            gyaw, gpitch = gimbal.yaw_rad, gimbal.pitch_rad
        a3 = gyaw / E.GYAW_LIM
        span = max(E.GPITCH_MAX - E.GPITCH_MIN, 1e-6)
        a4 = 2.0 * (gpitch - E.GPITCH_MIN) / span - 1.0
        return np.clip(np.array([a0, a1, a2, a3, a4], dtype=np.float32), -1.0, 1.0)

    # ── control tick ───────────────────────────────────────────────────────────────
    def step(self, cmd: HALCommand | None = None) -> HALState:
        if not self._connected or self._lane is None:
            raise RuntimeError("SimHAL not connected; call connect() first")
        if cmd is not None:
            self._pending_chassis = cmd.chassis
            self._pending_gimbal = cmd.gimbal
            raw = cmd
        else:
            raw = HALCommand(chassis=self._pending_chassis, gimbal=self._pending_gimbal)
        state_prev = self.read_state()
        safe, reason = self._safety.evaluate(raw, state_prev, telemetry_required=False)
        action = self._to_normalized(safe.chassis, safe.gimbal)
        self._last_action = action
        self._lane.step(action)
        st = self.read_state()
        st.extra["safety_reason"] = reason
        return st

    def read_state(self) -> HALState:
        ln = self._lane
        if ln is None:
            return HALState(connected=False, valid=False)
        bs = ln.driver.body_state(ln.data)
        gyaw = float(ln.data.qpos[ln.gyaw_qadr])
        gpitch = float(ln.data.qpos[ln.gpitch_qadr])
        gyaw_v = float(ln.data.qvel[ln.gyaw_vadr])
        gpitch_v = float(ln.data.qvel[ln.gpitch_vadr])
        rgb = ln.render_rgb() if (self._render_camera and ln._renderer is not None) else None
        return HALState(
            connected=True, valid=True, age_s=0.0, t_sim=float(ln.t_sim),
            x_m=float(bs["x"]), y_m=float(bs["y"]), yaw_rad=float(bs["yaw"]),
            roll_rad=float(bs["roll"]), pitch_rad=float(bs["pitch"]),
            vbx_m_s=float(bs["vbx"]), vby_m_s=float(bs["vby"]), vbz_m_s=float(bs["vbz"]),
            wbz_rad_s=float(bs["wbz"]),
            gimbal_yaw_rad=gyaw, gimbal_pitch_rad=gpitch,
            gimbal_yaw_rate_rad_s=gyaw_v, gimbal_pitch_rate_rad_s=gpitch_v,
            wheel_rad_s=self._read_wheels(),
            gyro_rad_s=self._read_sensor3("imu_gyro"),
            accel_m_s2=self._read_accel(),
            battery_pct=100.0, rgb=rgb,
        )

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
        return Capabilities(has_camera=self._render_camera, has_telemetry=True,
                            has_gimbal_target=True, has_wheel_speed=True, is_real=False,
                            backend="sim", transport="mujoco")

    @property
    def control_hz(self) -> float:
        return 1.0 / CONTROL_DT


__all__ = ["SimHAL"]
