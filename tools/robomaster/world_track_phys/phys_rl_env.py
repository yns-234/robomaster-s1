"""Multi-environment real-physics RL environment for RoboMaster S1 v5.

Every environment runs a genuine 6-DoF `<freejoint>` RoboMaster S1 v5 robot on
solid MuJoCo terrain (`phys_scenes.py` / `phys_terrain.py`), driven exclusively
through `MecanumMuJoCoDriver` (no teleporting, no fake height fields).

Supports two observation modes:
  - Privileged teacher (fast, no camera rendering): 23-dim state vector for PPO.
  - Deployable student (optional camera rendering): 128x72 RGB (`uint8` on CPU)
    + 32-dim target appearance embedding `z*` + 12-dim S1-measurable proprio.

Action contract (5-dim in [-1, 1], 20 Hz, matches real S1 envelope):
  [vx, vy, wz, gimbal_yaw_abs, gimbal_pitch_abs]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT))
_WT_DIR = REPO_ROOT / "tools" / "robomaster" / "world_track"
if str(_WT_DIR) not in sys.path:
    sys.path.insert(0, str(_WT_DIR))

from phys_scenes import PhysSceneCfg, get_phys_scene  # noqa: E402
from phys_terrain import emit_outer_walls_xml, emit_segment_xml  # noqa: E402
from tasks.robomaster.common.mecanum_physics import (  # noqa: E402
    MecanumMuJoCoDriver,
    MecanumParams,
)
from wt_common import StadiumTrack  # noqa: E402
from motor_model import MotorConfig, MotorModel  # noqa: E402
from camera_model import CameraConfig, CameraModel  # noqa: E402

SIM_DT = 0.002
DECIMATION = 25
CONTROL_DT = SIM_DT * DECIMATION  # 0.05 s = 20 Hz

# S1 safe control envelope (aligned with deploy/robomaster/README_v2.md).
VX_MIN, VX_MAX = -0.36, 0.50
VY_LIM = 0.40
WZ_LIM = 1.50
GYAW_LIM = math.radians(250.0)
GPITCH_MIN, GPITCH_MAX = math.radians(-20.0), math.radians(35.0)
GIMBAL_MAX_STEP = math.radians(540.0) * CONTROL_DT  # 27 deg/step

TEACHER_OBS_DIM = 23
PROPRIO_DIM = 12
ACTION_DIM = 5
CAM_W, CAM_H = 128, 72

S1_V5_XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v5_phys.xml"


def _scale_action(act_norm: np.ndarray):
    a = np.clip(act_norm, -1.0, 1.0)
    vx = (float(a[0]) * VX_MAX) if a[0] >= 0.0 else (float(a[0]) * abs(VX_MIN))
    vy = float(a[1]) * VY_LIM
    wz = float(a[2]) * WZ_LIM
    gyaw = float(a[3]) * GYAW_LIM
    gpitch = GPITCH_MIN + 0.5 * (float(a[4]) + 1.0) * (GPITCH_MAX - GPITCH_MIN)
    return vx, vy, wz, gyaw, gpitch


class SinglePhysLane:
    """One independent real-physics S1 v5 scene instance."""

    def __init__(
        self,
        cfg: PhysSceneCfg,
        seed: int = 0,
        render_camera: bool = False,
        action_delay_max: int = 2,
        randomize_friction: bool = True,
        motor: MotorConfig | None = None,
        camera: CameraConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.track = StadiumTrack(cfg.L, cfg.R, cfg.width)
        self.render_camera = render_camera
        self.action_delay_max = action_delay_max
        self.randomize_friction = randomize_friction

        world_geoms = emit_outer_walls_xml(self.track, "")
        dyn_bodies: list[str] = []
        for side in ("bottom", "top"):
            for si, seg in enumerate(cfg.segments.get(side, [])):
                gs, bs = emit_segment_xml(self.track, side, seg, "", si)
                world_geoms.extend(gs)
                dyn_bodies.extend(bs)

        # Target visual marker (no collision; moves along track ahead of robot).
        # Target color is randomized on every reset via model.geom_rgba.
        base_xml = f"""
<mujoco model="{cfg.key}_rl">
  <compiler angle="radian"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 8" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="25 25 0.1" contype="1" conaffinity="1"
          friction="1.0 0.005 0.0001" rgba="0.22 0.25 0.29 1"/>
{chr(10).join(world_geoms)}
{chr(10).join(dyn_bodies)}
    <body name="target_marker" mocap="true" pos="0 0 0.25">
      <geom name="target_geom" type="sphere" size="0.11" contype="0" conaffinity="0"
            rgba="0.98 0.45 0.10 1"/>
    </body>
  </worldbody>
</mujoco>
"""
        spec = mujoco.MjSpec.from_string(base_xml)
        robot_tpl = mujoco.MjSpec.from_file(str(S1_V5_XML))
        sx, sy = self.track.uv_to_xy("bottom", 0.10, 0.0)
        frame = spec.worldbody.add_frame()
        frame.pos = [sx, sy, 0.0]
        spec.attach(robot_tpl, prefix="", frame=frame)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        self.driver = MecanumMuJoCoDriver(self.model, prefix="", params=MecanumParams())
        # Optional realistic drive / camera (WS1/WS3); default None = clean behaviour.
        self.driver.motor_model = MotorModel(motor, seed=seed) if (motor and motor.enable) else None
        self.camera_model = CameraModel(camera, seed=seed) if (camera and camera.enable) else None
        self.gyaw_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
        self.gpitch_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
        self.gyaw_qadr = int(self.model.jnt_qposadr[self.gyaw_jid])
        self.gpitch_qadr = int(self.model.jnt_qposadr[self.gpitch_jid])
        self.gyaw_vadr = int(self.model.jnt_dofadr[self.gyaw_jid])
        self.gpitch_vadr = int(self.model.jnt_dofadr[self.gpitch_jid])
        self.gyaw_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gyaw")
        self.gpitch_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gpitch")
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "onboard")
        self.gyro_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.tgt_mid = int(self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_marker")
        ])
        self.tgt_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
        self.base_floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.base_floor_mu = float(self.model.geom_friction[self.base_floor_gid, 0])

        self._wall_gids = {
            gid for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(
                ("wall_", "bottom_", "top_")
            )
            and ("pillars" in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
                 or "narrow" in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
                 or "wall_" in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
                 or "start_gate" in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""))
        }
        self._chassis_gids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("base_col", "bumper_front_col", "bumper_rear_col", "turret_col")
        }

        self._renderer = (
            mujoco.Renderer(self.model, height=CAM_H, width=CAM_W) if render_camera else None
        )
        self._delay_buf = np.zeros((action_delay_max + 1, ACTION_DIM), dtype=np.float32)
        self._delay_idx = 0
        self._cur_lag = 0
        self.prev_act = np.zeros(ACTION_DIM, dtype=np.float32)
        self.last_gyaw_cmd = 0.0
        self.last_gpitch_cmd = 0.0
        self.t_sim = 0.0
        self.step_count = 0
        self.prev_s = 0.0
        self.last_mu = 1.0
        self.total_progress = 0.0
        self.wall_hits = 0
        self.target_sway_amp = 0.25
        self.target_sway_freq = 0.65
        self.target_lead = 1.10
        self.target_z_base = 0.26
        self.target_phase = 0.0
        self.target_rgb = np.array([0.98, 0.45, 0.10], dtype=np.float32)
        self.reset()

    def _update_target(self) -> np.ndarray:
        s_now, _ = self.track.project(
            float(self.data.xpos[self.driver.base_body_id, 0]),
            float(self.data.xpos[self.driver.base_body_id, 1]),
        )
        s_tgt = (s_now + self.target_lead) % self.track.P
        tx, ty, nx_t, ny_t = self.track.point(s_tgt)
        # Normal to track tangent points left: (-ny_t, nx_t).
        lat = self.target_sway_amp * math.sin(2.0 * math.pi * self.target_sway_freq * self.t_sim + self.target_phase)
        px = tx - ny_t * lat
        py = ty + nx_t * lat
        pz = self.target_z_base + 0.06 * math.sin(2.0 * math.pi * 0.45 * self.t_sim + 0.5 * self.target_phase)
        self.data.mocap_pos[self.tgt_mid] = [px, py, pz]
        return np.array([px, py, pz], dtype=np.float64)

    def reset(self, spawn_s: float | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        if self.randomize_friction:
            self.model.geom_friction[self.base_floor_gid, 0] = (
                self.base_floor_mu * float(self.rng.uniform(0.75, 1.25))
            )
        # Randomize target color & motion per episode so policies generalize beyond orange ball.
        self.target_rgb = self.rng.uniform(0.15, 0.98, size=3).astype(np.float32)
        max_c = float(self.target_rgb.max())
        if max_c > 1e-6:
            self.target_rgb = self.target_rgb / max_c * float(self.rng.uniform(0.78, 1.0))
        self.model.geom_rgba[self.tgt_gid, :3] = self.target_rgb
        self.target_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.target_sway_amp = float(self.rng.uniform(0.10, 0.26))
        self.target_sway_freq = float(self.rng.uniform(0.35, 0.85))
        self.target_lead = float(self.rng.uniform(0.85, 1.35))

        s0 = float(self.rng.uniform(0.04, 0.45)) if spawn_s is None else float(spawn_s)
        d_lim = 0.08
        if self.cfg.two_exit_start:
            d0 = self.cfg.exit_delta_m if (self.rng.random() < 0.5) else -self.cfg.exit_delta_m
        else:
            d0 = float(self.rng.uniform(-d_lim, d_lim))
        x0, y0, tx, ty = self.track.point(s0)
        yaw0 = math.atan2(ty, tx) + float(self.rng.uniform(-0.12, 0.12))
        self.data.qpos[0] = x0 - ty * d0
        self.data.qpos[1] = y0 + tx * d0
        self.data.qpos[2] = 0.0731
        self.data.qpos[3] = math.cos(0.5 * yaw0)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = math.sin(0.5 * yaw0)
        self.data.qvel[:] = 0.0

        self._delay_buf[:] = 0.0
        self._delay_idx = 0
        self._cur_lag = int(self.rng.integers(0, self.action_delay_max + 1)) if self.action_delay_max > 0 else 0
        if self.driver.motor_model is not None:
            self.driver.motor_model.randomize()
        if self.camera_model is not None:
            self.camera_model.randomize()
        self.prev_act[:] = 0.0
        self.last_gyaw_cmd = 0.0
        self.last_gpitch_cmd = 0.0
        self.t_sim = 0.0
        self.step_count = 0
        self.prev_s = s0
        self.last_mu = 1.0
        self.total_progress = 0.0
        self.wall_hits = 0

        self._update_target()
        mujoco.mj_forward(self.model, self.data)
        return self.teacher_obs()

    def _gimbal_angles_to_target(self) -> tuple[float, float, np.ndarray]:
        cam_pos = self.data.cam_xpos[self.cam_id]
        tgt_pos = self.data.mocap_pos[self.tgt_mid]
        rel_w = tgt_pos - cam_pos
        rot_cam = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        # Camera frame: +X right, +Y up, -Z forward.
        pc = rot_cam.T @ rel_w
        fwd = max(1e-4, float(-pc[2]))
        err_yaw = math.atan2(-float(pc[0]), fwd)  # positive = target left (+gimbal_yaw)
        err_pitch = math.atan2(-float(pc[1]), fwd)  # positive = target down (+gimbal_pitch tilts nose down)
        return err_yaw, err_pitch, rel_w

    def teacher_obs(self) -> np.ndarray:
        st = self.driver.body_state(self.data)
        s_now, d_now = self.track.project(st["x"], st["y"])
        _, _, tx, ty = self.track.point(s_now)
        hdg_err = math.atan2(math.sin(self._wrap(math.atan2(ty, tx) - st["yaw"])),
                             math.cos(self._wrap(math.atan2(ty, tx) - st["yaw"])))
        err_yaw, err_pitch, rel_w = self._gimbal_angles_to_target()
        rot_b = self.data.xmat[self.driver.base_body_id].reshape(3, 3)
        rel_b = rot_b.T @ rel_w
        gyaw = float(self.data.qpos[self.gyaw_qadr])
        gpitch = float(self.data.qpos[self.gpitch_qadr])
        return np.array([
            st["vbx"], st["vby"], st["vbz"],
            float(self.data.cvel[self.driver.base_body_id, 0]),
            float(self.data.cvel[self.driver.base_body_id, 1]),
            st["wbz"],
            st["roll"], st["pitch"],
            math.sin(hdg_err), math.cos(hdg_err),
            d_now / max(self.track.width, 0.1),
            self.last_mu,
            float(rel_b[0]) / 2.0, float(rel_b[1]) / 2.0, float(rel_b[2]) / 2.0,
            err_yaw, err_pitch,
            gyaw / GYAW_LIM,
            (gpitch - 0.5 * (GPITCH_MIN + GPITCH_MAX)) / max(0.5 * (GPITCH_MAX - GPITCH_MIN), 1e-3),
            float(self.prev_act[0]), float(self.prev_act[1]), float(self.prev_act[2]),
            float(self.prev_act[3]),
        ], dtype=np.float32)

    def proprio_obs(self) -> np.ndarray:
        """Strictly S1-measurable observation vector (zero privileged ground truth)."""
        st = self.driver.body_state(self.data)
        gyaw = float(self.data.qpos[self.gyaw_qadr])
        gpitch = float(self.data.qpos[self.gpitch_qadr])
        gyaw_v = float(self.data.qvel[self.gyaw_vadr])
        gpitch_v = float(self.data.qvel[self.gpitch_vadr])
        gyro_adr = int(self.model.sensor_adr[self.gyro_sid])
        gyro = self.data.sensordata[gyro_adr:gyro_adr + 3]
        gyro_noise = self.rng.normal(0.0, 0.02, size=3)
        return np.array([
            gyaw / GYAW_LIM,
            (gpitch - 0.5 * (GPITCH_MIN + GPITCH_MAX)) / max(0.5 * (GPITCH_MAX - GPITCH_MIN), 1e-3),
            gyaw_v / 3.0,
            gpitch_v / 3.0,
            float(gyro[0] + gyro_noise[0]) / 2.0,
            float(gyro[1] + gyro_noise[1]) / 2.0,
            float(gyro[2] + gyro_noise[2]) / 2.0,
            st["roll"] / 0.5,
            st["pitch"] / 0.5,
            float(self.prev_act[0]),
            float(self.prev_act[1]),
            float(self.prev_act[2]),
        ], dtype=np.float32)

    def render_rgb(self) -> np.ndarray:
        if self._renderer is None:
            raise RuntimeError("Renderer disabled on this lane (pass render_camera=True).")
        self._renderer.update_scene(self.data, camera=self.cam_id)
        rgb = self._renderer.render().copy()
        if self.camera_model is not None:
            rgb = self.camera_model.apply(rgb)
        return rgb

    @staticmethod
    def _wrap(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def step(self, action_norm: np.ndarray):
        a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
        self._delay_idx = (self._delay_idx + 1) % len(self._delay_buf)
        self._delay_buf[self._delay_idx] = a
        r_idx = (self._delay_idx - self._cur_lag) % len(self._delay_buf)
        a_exec = self._delay_buf[r_idx]

        vx, vy, wz, gyaw_tgt, gpitch_tgt = _scale_action(a_exec)
        # Enforce S1 real gimbal speed cap (540 deg/s => 27 deg/step @ 20 Hz).
        gyaw_cmd = max(self.last_gyaw_cmd - GIMBAL_MAX_STEP,
                       min(self.last_gyaw_cmd + GIMBAL_MAX_STEP, gyaw_tgt))
        gpitch_cmd = max(self.last_gpitch_cmd - GIMBAL_MAX_STEP,
                         min(self.last_gpitch_cmd + GIMBAL_MAX_STEP, gpitch_tgt))
        self.last_gyaw_cmd = gyaw_cmd
        self.last_gpitch_cmd = gpitch_cmd
        self.data.ctrl[self.gyaw_aid] = gyaw_cmd
        self.data.ctrl[self.gpitch_aid] = gpitch_cmd

        hit_wall = False
        mu_acc = 0.0
        mu_cnt = 0
        for _ in range(DECIMATION):
            info_c = self.driver.apply(self.data, vx, vy, wz)
            mujoco.mj_step(self.model, self.data)
            self.t_sim += SIM_DT
            if info_c["fn_total"] > 0.1:
                mu_acc += info_c["mean_mu"]
                mu_cnt += 1
            for ci in range(int(self.data.ncon)):
                c = self.data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in self._chassis_gids and g2 in self._wall_gids) or (
                    g2 in self._chassis_gids and g1 in self._wall_gids
                ):
                    hit_wall = True
        if mu_cnt > 0:
            self.last_mu = mu_acc / mu_cnt
        if hit_wall:
            self.wall_hits += 1

        self._update_target()
        mujoco.mj_forward(self.model, self.data)

        st = self.driver.body_state(self.data)
        s_now, d_now = self.track.project(st["x"], st["y"])
        ds = s_now - self.prev_s
        if ds < -0.5 * self.track.P:
            ds += self.track.P
        elif ds > 0.5 * self.track.P:
            ds -= self.track.P
        self.prev_s = s_now
        self.total_progress += ds

        err_yaw, err_pitch, _ = self._gimbal_angles_to_target()
        comp_err = math.hypot(err_yaw, err_pitch)
        r_prog = 6.0 * ds / max(self.cfg.v_nom * CONTROL_DT, 0.01)
        # Heading alignment: wide gaussian + cosine term so the gradient never vanishes at
        # large error (the old sigma=0.25 gaussian was ~0 beyond 0.5 rad -> "drive fast, ignore
        # heading"). Cosine gives a smooth pull toward zero error everywhere.
        r_track = 1.5 * math.exp(-(comp_err / 0.5) ** 2) + 1.0 * math.cos(comp_err)
        r_center = -0.35 * (abs(d_now) / max(0.5 * self.track.width, 0.1)) ** 2
        r_smooth = -0.05 * float(np.sum(np.square(a - self.prev_act)))
        r_wall = -1.5 if hit_wall else 0.0

        tipped = abs(st["roll"]) > math.radians(38.0) or abs(st["pitch"]) > math.radians(38.0)
        nonfinite = not all(math.isfinite(v) for v in st.values())
        r_tip = -8.0 if (tipped or nonfinite) else 0.0
        reward = float(r_prog + r_track + r_center + r_smooth + r_wall + r_tip)

        self.prev_act = a.copy()
        self.step_count += 1
        done = tipped or nonfinite or (self.step_count >= 400)
        info = {
            "progress_m": self.total_progress,
            "comp_err_deg": math.degrees(comp_err),
            "hit_wall": hit_wall,
            "tipped": tipped,
            "mu": self.last_mu,
            "vbx": st["vbx"],
            "vby": st["vby"],
        }
        return self.teacher_obs(), reward, done, info

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class PhysTrackVecEnv:
    """Simple synchronous batch of N independent real-physics S1 v5 lanes."""

    def __init__(
        self,
        scene_id: int = 1,
        num_envs: int = 16,
        seed: int = 2026,
        render_camera: bool = False,
        action_delay_max: int = 2,
        motor: "MotorConfig | None" = None,
        camera: "CameraConfig | None" = None,
    ) -> None:
        self.cfg = get_phys_scene(scene_id)
        self.num_envs = int(num_envs)
        self.lanes = [
            SinglePhysLane(
                self.cfg,
                seed=seed + i * 97,
                render_camera=render_camera,
                action_delay_max=action_delay_max,
                motor=motor,
                camera=camera,
            )
            for i in range(self.num_envs)
        ]

    def reset(self) -> np.ndarray:
        return np.stack([ln.reset() for ln in self.lanes], axis=0)

    def step(self, actions: np.ndarray):
        obs = np.empty((self.num_envs, TEACHER_OBS_DIM), dtype=np.float32)
        rews = np.empty((self.num_envs,), dtype=np.float32)
        dones = np.empty((self.num_envs,), dtype=np.bool_)
        infos = []
        for i, ln in enumerate(self.lanes):
            o, r, d, inf = ln.step(actions[i])
            infos.append(inf)
            rews[i] = r
            dones[i] = d
            if d:
                o = ln.reset()
            obs[i] = o
        return obs, rews, dones, infos

    def close(self) -> None:
        for ln in self.lanes:
            ln.close()


__all__ = [
    "ACTION_DIM",
    "CAM_H",
    "CAM_W",
    "CONTROL_DT",
    "PROPRIO_DIM",
    "PhysTrackVecEnv",
    "SinglePhysLane",
    "TEACHER_OBS_DIM",
]
