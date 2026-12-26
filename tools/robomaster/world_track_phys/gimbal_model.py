"""Standalone two-axis gimbal tracking rig with real motor dynamics (WS2).

Additive module: builds its own MuJoCo model (static S1-like chassis + yaw/pitch
gimbal + onboard camera + moving colored target inside a muted arena). Nothing in
the existing S1 pipeline or assets is modified.

Per-axis motor model:
  velocity servo (kv) with first-order command lag (dyntype="filter", dynprm=tau_m),
  torque clamp (forcerange), command speed clamp (ctrlrange), joint angle limits.

The controller contract is a 2-dim joint-velocity command [yaw, pitch] in rad/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from phys_visual_dr import VisualDR, VisualDRConfig

SIM_DT = 0.002
DECIMATION = 10
CONTROL_DT = SIM_DT * DECIMATION  # 0.02 s = 50 Hz
CAM_W, CAM_H = 480, 360
FOVY_DEG = 58.0

YAW_LIM = 2.79                      # rad, +/-160 deg
PITCH_MIN, PITCH_MAX = -0.62, 0.78  # rad, up 35 deg / down 45 deg
OMEGA_MAX = 6.0                     # rad/s command speed cap (~344 deg/s)
TAU_MAX = 2.0                       # N m torque clamp
KV_DEFAULT = 1.2                    # velocity servo gain N m / (rad/s)
TAU_M_DEFAULT = 0.04                # motor first-order lag time constant, s

SHAPES = ("sphere", "box", "cylinder")
TRAJS = ("orbit", "fig8", "sweep", "zoom")

# Saturated target palette (hue jitter added per episode).
TARGET_PALETTE = np.array([
    [0.92, 0.16, 0.10],  # red
    [0.10, 0.80, 0.22],  # green
    [0.16, 0.30, 0.92],  # blue
    [0.95, 0.55, 0.08],  # orange
    [0.85, 0.14, 0.72],  # magenta
    [0.90, 0.85, 0.12],  # yellow
], dtype=np.float32)


def _arena_xml() -> str:
    """Muted low-saturation room so HSV segmentation separates the target cleanly."""
    return """
    <geom name="floor" type="plane" size="12 12 0.1" contype="0" conaffinity="0"
          rgba="0.30 0.32 0.36 1"/>
    <geom name="wall_px" type="box" pos="6 0 2" size="0.1 6.2 2" contype="0" conaffinity="0"
          rgba="0.52 0.55 0.60 1"/>
    <geom name="wall_nx" type="box" pos="-6 0 2" size="0.1 6.2 2" contype="0" conaffinity="0"
          rgba="0.52 0.55 0.60 1"/>
    <geom name="wall_py" type="box" pos="0 6 2" size="6.2 0.1 2" contype="0" conaffinity="0"
          rgba="0.50 0.53 0.58 1"/>
    <geom name="wall_ny" type="box" pos="0 -6 2" size="6.2 0.1 2" contype="0" conaffinity="0"
          rgba="0.50 0.53 0.58 1"/>
    <geom name="ceiling" type="box" pos="0 0 4.1" size="6.2 6.2 0.05" contype="0" conaffinity="0"
          rgba="0.60 0.62 0.66 1"/>
    <geom name="distractor_a" type="box" pos="1.6 2.6 0.16" size="0.14 0.14 0.16"
          contype="0" conaffinity="0" rgba="0.55 0.44 0.34 1"/>
    <geom name="distractor_b" type="box" pos="3.4 -2.2 0.20" size="0.16 0.12 0.20"
          contype="0" conaffinity="0" rgba="0.42 0.47 0.50 1"/>
    <geom name="distractor_c" type="cylinder" pos="4.2 1.9 0.25" size="0.13 0.25"
          contype="0" conaffinity="0" rgba="0.50 0.42 0.40 1"/>
"""


def _gimbal_xml() -> str:
    return """
    <body name="chassis" pos="0 0 0.10">
      <geom name="chassis_box" type="box" size="0.16 0.11 0.05" contype="0" conaffinity="0"
            rgba="0.16 0.17 0.20 1"/>
      <geom name="wheel_fl" type="cylinder" pos="0.12 0.12 -0.05" size="0.045 0.02"
            euler="1.5708 0 0" contype="0" conaffinity="0" rgba="0.10 0.10 0.12 1"/>
      <geom name="wheel_fr" type="cylinder" pos="0.12 -0.12 -0.05" size="0.045 0.02"
            euler="1.5708 0 0" contype="0" conaffinity="0" rgba="0.10 0.10 0.12 1"/>
      <geom name="wheel_rl" type="cylinder" pos="-0.12 0.12 -0.05" size="0.045 0.02"
            euler="1.5708 0 0" contype="0" conaffinity="0" rgba="0.10 0.10 0.12 1"/>
      <geom name="wheel_rr" type="cylinder" pos="-0.12 -0.12 -0.05" size="0.045 0.02"
            euler="1.5708 0 0" contype="0" conaffinity="0" rgba="0.10 0.10 0.12 1"/>
      <body name="gimbal_base" pos="0 0 0.07">
        <geom name="gimbal_base_geom" type="cylinder" size="0.045 0.02" contype="0"
              conaffinity="0" rgba="0.25 0.26 0.29 1"/>
        <body name="yaw_link" pos="0 0 0.045">
          <joint name="gimbal_yaw" type="hinge" axis="0 0 1" limited="true"
                 range="-2.79 2.79" damping="0.03" armature="0.008"/>
          <geom name="yaw_arm" type="box" size="0.018 0.045 0.03" pos="0 0 0.03"
                contype="0" conaffinity="0" rgba="0.30 0.31 0.34 1"/>
          <body name="pitch_link" pos="0 0 0.07">
            <joint name="gimbal_pitch" type="hinge" axis="0 1 0" limited="true"
                   range="-0.62 0.78" damping="0.03" armature="0.008"/>
            <geom name="cam_housing" type="box" size="0.045 0.028 0.024" pos="0.015 0 0"
                  contype="0" conaffinity="0" rgba="0.12 0.13 0.15 1"/>
            <geom name="cam_lens" type="cylinder" size="0.013 0.010" pos="0.062 0 0"
                  euler="0 1.5708 0" contype="0" conaffinity="0" rgba="0.05 0.05 0.09 1"/>
            <camera name="gimbal_cam" pos="0.072 0 0" xyaxes="0 -1 0 0 0 1" fovy="58"/>
          </body>
        </body>
      </body>
    </body>
"""


def build_gimbal_xml(shape: str) -> str:
    if shape == "sphere":
        tgt = '<geom name="target_geom" type="sphere" size="0.07" contype="0" conaffinity="0"/>'
    elif shape == "box":
        tgt = '<geom name="target_geom" type="box" size="0.06 0.06 0.06" contype="0" conaffinity="0"/>'
    elif shape == "cylinder":
        tgt = ('<geom name="target_geom" type="cylinder" size="0.055 0.08" contype="0" '
               'conaffinity="0"/>')
    else:
        raise ValueError(f"unknown target shape {shape!r}")
    return f"""
<mujoco model="gimbal_track_ws2_{shape}">
  <compiler angle="radian"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.30 0.30 0.30" diffuse="0.45 0.45 0.45" specular="0.05 0.05 0.05"/>
  </visual>
  <worldbody>
    <light name="key" pos="1.5 -2.0 3.9" dir="-0.2 0.2 -1" diffuse="0.75 0.75 0.72"
           specular="0.1 0.1 0.1"/>
    <light name="fill" pos="-3.0 3.0 3.5" dir="0.3 -0.3 -1" diffuse="0.35 0.35 0.40"/>
{_arena_xml()}
{_gimbal_xml()}
    <body name="target" mocap="true" pos="2.4 0 0.7">
      {tgt}
    </body>
  </worldbody>
  <actuator>
    <general name="act_yaw" joint="gimbal_yaw" gaintype="fixed" gainprm="{KV_DEFAULT}"
             biastype="affine" biasprm="0 0 {-KV_DEFAULT}" dyntype="filter"
             dynprm="{TAU_M_DEFAULT}" ctrlrange="{-OMEGA_MAX} {OMEGA_MAX}"
             forcerange="{-TAU_MAX} {TAU_MAX}"/>
    <general name="act_pitch" joint="gimbal_pitch" gaintype="fixed" gainprm="{KV_DEFAULT}"
             biastype="affine" biasprm="0 0 {-KV_DEFAULT}" dyntype="filter"
             dynprm="{TAU_M_DEFAULT}" ctrlrange="{-OMEGA_MAX} {OMEGA_MAX}"
             forcerange="{-TAU_MAX} {TAU_MAX}"/>
  </actuator>
</mujoco>
"""


@dataclass
class Trajectory:
    """Analytic moving-target trajectory with exact velocity (for the privileged expert)."""

    kind: str
    speed: float
    params: dict = field(default_factory=dict)

    def setup(self, rng: np.random.Generator) -> None:
        s = self.speed
        p: dict = {"cx": 2.4, "cz": 0.70, "phase": float(rng.uniform(0, 2 * math.pi))}
        if self.kind == "orbit":
            p.update(r=float(rng.uniform(0.5, 1.0)), w=float(rng.uniform(0.5, 1.3)) * s,
                     zb=float(rng.uniform(0.10, 0.22)))
        elif self.kind == "fig8":
            p.update(A=float(rng.uniform(0.30, 0.60)), B=float(rng.uniform(0.7, 1.1)),
                     C=float(rng.uniform(0.15, 0.30)), w=float(rng.uniform(0.5, 1.0)) * s)
        elif self.kind == "sweep":
            p.update(B=float(rng.uniform(0.9, 1.4)), C=float(rng.uniform(0.12, 0.25)),
                     w=float(rng.uniform(0.8, 1.5)) * s)
        elif self.kind == "zoom":
            p.update(A=float(rng.uniform(0.7, 1.0)), C=float(rng.uniform(0.12, 0.25)),
                     w=float(rng.uniform(0.5, 1.0)) * s)
        else:
            raise ValueError(f"unknown trajectory {self.kind!r}")
        self.params = p

    def pos_vel(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        w, ph = p["w"], p["phase"]
        cx, cz = p["cx"], p["cz"]
        if self.kind == "orbit":
            a = w * t + ph
            pos = np.array([cx + p["r"] * math.cos(a), p["r"] * math.sin(a),
                            cz + p["zb"] * math.sin(1.3 * w * t + 0.5 * ph)])
            vel = np.array([-p["r"] * w * math.sin(a), p["r"] * w * math.cos(a),
                            p["zb"] * 1.3 * w * math.cos(1.3 * w * t + 0.5 * ph)])
        elif self.kind == "fig8":
            pos = np.array([cx + p["A"] * math.sin(w * t + ph),
                            p["B"] * math.sin(2 * w * t + ph),
                            cz + p["C"] * math.sin(1.5 * w * t)])
            vel = np.array([p["A"] * w * math.cos(w * t + ph),
                            p["B"] * 2 * w * math.cos(2 * w * t + ph),
                            p["C"] * 1.5 * w * math.cos(1.5 * w * t)])
        elif self.kind == "sweep":
            pos = np.array([cx + 0.25 * math.sin(0.6 * w * t),
                            p["B"] * math.sin(w * t + ph),
                            cz + p["C"] * math.sin(1.7 * w * t + 0.5 * ph)])
            vel = np.array([0.25 * 0.6 * w * math.cos(0.6 * w * t),
                            p["B"] * w * math.cos(w * t + ph),
                            p["C"] * 1.7 * w * math.cos(1.7 * w * t + 0.5 * ph)])
        else:  # zoom
            pos = np.array([cx + p["A"] * math.sin(w * t + ph),
                            0.35 * math.sin(0.8 * w * t),
                            cz + p["C"] * math.sin(1.2 * w * t)])
            vel = np.array([p["A"] * w * math.cos(w * t + ph),
                            0.35 * 0.8 * w * math.cos(0.8 * w * t),
                            p["C"] * 1.2 * w * math.cos(1.2 * w * t)])
        return pos, vel


class GimbalTrackEnv:
    """One gimbal rig lane: physics + camera + moving target + per-episode DR.

    reset() randomizes shape size, target color, trajectory, motor lag/gain/torque
    clamp, lighting and photometric params, and the command delay (0-2 steps).
    """

    def __init__(self, seed: int = 0, render: bool = True, dr: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        self.dr = dr
        self._rigs: dict[str, tuple] = {}
        self._active_shape: str | None = None
        self.model = None
        self.data = None
        self._renderer = None
        self.render_enabled = render
        self.vdr = VisualDR(VisualDRConfig(enable=True, skybox=False), seed=seed + 77)
        self._ep_params: dict = {}
        self.traj = Trajectory("orbit", 1.0)
        self.t = 0.0
        self.step_count = 0
        self.target_rgb = TARGET_PALETTE[0].copy()
        self.hint_rgb: np.ndarray | None = None
        self._delay_buf = np.zeros((3, 2), dtype=np.float64)
        self._delay_idx = 0
        self._cur_lag = 0
        self._spin_phase = 0.0
        self._cam_id = -1
        self._tgt_mid = -1
        self._tgt_gid = -1
        self._yaw_qadr = 0
        self._pitch_qadr = 1
        self._yaw_vadr = 0
        self._pitch_vadr = 1

    # -- model cache -----------------------------------------------------------
    def _rig(self, shape: str):
        if shape not in self._rigs:
            model = mujoco.MjModel.from_xml_string(build_gimbal_xml(shape))
            data = mujoco.MjData(model)
            renderer = (
                mujoco.Renderer(model, height=CAM_H, width=CAM_W)
                if self.render_enabled else None
            )
            self._rigs[shape] = (model, data, renderer)
        return self._rigs[shape]

    def _activate(self, shape: str) -> None:
        self.model, self.data, self._renderer = self._rig(shape)
        self._active_shape = shape
        m = self.model
        self._cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "gimbal_cam")
        self._tgt_mid = int(m.body_mocapid[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")])
        self._tgt_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
        self._yaw_qadr = int(m.jnt_qposadr[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")])
        self._pitch_qadr = int(m.jnt_qposadr[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")])
        self._yaw_vadr = int(m.jnt_dofadr[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")])
        self._pitch_vadr = int(m.jnt_dofadr[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")])

    # -- episode ---------------------------------------------------------------
    def reset(self, seed: int | None = None, shape: str | None = None,
              traj: str | None = None, speed: float | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r = self.rng
        shape = shape or SHAPES[int(r.integers(0, len(SHAPES)))]
        traj = traj or TRAJS[int(r.integers(0, len(TRAJS)))]
        speed = float(speed if speed is not None else r.uniform(0.7, 1.3))
        self._activate(shape)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        # Target appearance + size.
        base = TARGET_PALETTE[int(r.integers(0, len(TARGET_PALETTE)))]
        jitter = r.uniform(-0.06, 0.06, size=3).astype(np.float32)
        self.target_rgb = np.clip(base + jitter, 0.05, 1.0)
        m.geom_rgba[self._tgt_gid, :3] = self.target_rgb
        if shape == "sphere":
            m.geom_size[self._tgt_gid, 0] = r.uniform(0.060, 0.090)
        elif shape == "box":
            m.geom_size[self._tgt_gid, :3] = r.uniform(0.055, 0.080, size=3)
        else:
            m.geom_size[self._tgt_gid, 0] = r.uniform(0.050, 0.070)
            m.geom_size[self._tgt_gid, 1] = r.uniform(0.070, 0.100)
        self._spin_phase = float(r.uniform(0, 2 * math.pi))

        # Motor / joint DR.
        if self.dr:
            tau_m = float(r.uniform(0.020, 0.070))
            kv = float(r.uniform(0.9, 1.5))
            tau_max = float(r.uniform(1.5, 2.5))
            m.dof_damping[:] = float(r.uniform(0.02, 0.05))
        else:
            tau_m, kv, tau_max = TAU_M_DEFAULT, KV_DEFAULT, TAU_MAX
        for aid in range(m.nu):
            m.actuator_dynprm[aid, 0] = tau_m
            m.actuator_gainprm[aid, 0] = kv
            m.actuator_biasprm[aid, 2] = -kv
            m.actuator_forcerange[aid] = [-tau_max, tau_max]
        self._cur_lag = int(r.integers(0, 3)) if self.dr else 0
        self._delay_buf[:] = 0.0
        self._delay_idx = 0

        # Trajectory.
        self.traj = Trajectory(traj, speed)
        self.traj.setup(r)
        self.t = 0.0
        self.step_count = 0
        self._set_mocap(0.0)

        # Aim the gimbal at the target start so enrollment sees it centered.
        pos, _ = self.traj.pos_vel(0.0)
        cam_pos = np.array([0.072, 0.0, 0.285])
        rel = pos - cam_pos
        yaw0 = math.atan2(rel[1], rel[0])
        pitch0 = -math.atan2(rel[2], math.hypot(rel[0], rel[1]))
        d.qpos[self._yaw_qadr] = float(np.clip(yaw0, -YAW_LIM, YAW_LIM))
        d.qpos[self._pitch_qadr] = float(np.clip(pitch0, PITCH_MIN, PITCH_MAX))
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

        # Visual DR + color enrollment from a clean centered view.
        self._ep_params = self.vdr.sample_episode() if self.dr else {}
        if self.dr:
            self.vdr.randomize_lights(m, self._ep_params)
        self.hint_rgb = None
        if self.render_enabled:
            self.hint_rgb = self._enroll_hint()
        return {"shape": shape, "traj": traj, "speed": speed, "tau_m": tau_m,
                "kv": kv, "tau_max": tau_max, "cmd_lag": self._cur_lag,
                "target_rgb": self.target_rgb.tolist()}

    def _enroll_hint(self) -> np.ndarray | None:
        """Median color of the saturated blob nearest image center (no ground truth).

        Enrolled from the *DR-rendered* centered view so the hint matches the
        photometric appearance the detector sees at runtime (same episode params).
        """
        from gimbal_vision import ShapeDetector
        rgb = self.render(clean=False)
        det = ShapeDetector().detect(rgb, prev_center=(CAM_W / 2, CAM_H / 2))
        if det.found:
            # Detection.mean_rgb is 0-255; hint_rgb is stored in 0-1 (set_hint scales up).
            return np.asarray(det.mean_rgb, dtype=np.float32) / 255.0
        return self.target_rgb.copy()  # fallback only if enrollment render fails

    # -- runtime ---------------------------------------------------------------
    def _set_mocap(self, t: float) -> None:
        pos, _ = self.traj.pos_vel(t)
        self.data.mocap_pos[self._tgt_mid] = pos
        if self._active_shape != "sphere":
            qz = np.zeros(4)
            mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0.0, 1.0]),
                                      0.5 * t + self._spin_phase)
            qx = np.zeros(4)
            mujoco.mju_axisAngle2Quat(qx, np.array([1.0, 0.0, 0.0]), 0.35)
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, qz, qx)
            self.data.mocap_quat[self._tgt_mid] = q

    def step(self, omega_cmd: np.ndarray) -> None:
        cmd = np.clip(np.asarray(omega_cmd, dtype=np.float64), -OMEGA_MAX, OMEGA_MAX)
        self._delay_idx = (self._delay_idx + 1) % len(self._delay_buf)
        self._delay_buf[self._delay_idx] = cmd
        r_idx = (self._delay_idx - self._cur_lag) % len(self._delay_buf)
        self.data.ctrl[:] = self._delay_buf[r_idx]
        for _ in range(DECIMATION):
            self.t += SIM_DT
            self._set_mocap(self.t)
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

    def render(self, clean: bool = False) -> np.ndarray:
        if self._renderer is None:
            raise RuntimeError("env created with render=False")
        self._renderer.update_scene(self.data, camera=self._cam_id)
        rgb = self._renderer.render().copy()
        if not clean and self.dr and self._ep_params:
            rgb = self.vdr.apply_photometric(rgb, self._ep_params)
        return rgb

    def proprio(self, noisy: bool | None = None) -> np.ndarray:
        """Measurable gimbal state [yaw, pitch, yaw_v, pitch_v] (rad, rad/s)."""
        noisy = self.dr if noisy is None else noisy
        d = self.data
        x = np.array([d.qpos[self._yaw_qadr], d.qpos[self._pitch_qadr],
                      d.qvel[self._yaw_vadr], d.qvel[self._pitch_vadr]], dtype=np.float64)
        if noisy:
            x[:2] += self.rng.normal(0.0, 0.002, size=2)
            x[2:] += self.rng.normal(0.0, 0.02, size=2)
        return x

    def cam_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.data.cam_xpos[self._cam_id].copy(),
                self.data.cam_xmat[self._cam_id].reshape(3, 3).copy())

    def target_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Privileged ground truth (expert only): world pos/vel of the target."""
        return self.traj.pos_vel(self.t)

    def gt_pixel(self) -> tuple[float, float, bool]:
        """Pinhole projection of the target center; returns (u, v, in_frame)."""
        cam_pos, rot = self.cam_pose()
        pos, _ = self.target_state()
        pc = rot.T @ (pos - cam_pos)
        fwd = -pc[2]
        if fwd <= 1e-3:
            return (0.0, 0.0, False)
        f = (CAM_H / 2) / math.tan(math.radians(FOVY_DEG) / 2)
        u = CAM_W / 2 + f * pc[0] / fwd
        v = CAM_H / 2 - f * pc[1] / fwd
        return (float(u), float(v), bool(0 <= u < CAM_W and 0 <= v < CAM_H))

    def close(self) -> None:
        for _, _, renderer in self._rigs.values():
            if renderer is not None:
                renderer.close()
        self._rigs.clear()


__all__ = [
    "CAM_H", "CAM_W", "CONTROL_DT", "DECIMATION", "FOVY_DEG", "GimbalTrackEnv",
    "KV_DEFAULT", "OMEGA_MAX", "PITCH_MAX", "PITCH_MIN", "SHAPES", "SIM_DT",
    "TARGET_PALETTE", "TAU_M_DEFAULT", "TAU_MAX", "TRAJS", "Trajectory", "YAW_LIM",
    "build_gimbal_xml",
]
