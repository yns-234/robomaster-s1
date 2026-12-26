"""v3 environment layer: wire the v3 random scenes and the random rich targets into
runnable MuJoCo lanes (one S1 + one rich random target per scene copy).

This module is **additive**: it creates new files only and does NOT edit
``phys_scenes_v2.py``, ``phys_rl_env.py``, ``phys_terrain.py``, any
``assets/robomaster/*.xml``, ``eval_sweep_v2.py`` or the parallel subtask
modules ``phys_scenes_v3_random.py`` / ``targets_v3_random.py`` /
``verify_v3_cpu.py`` / ``validate_v3_random.py``.

Read-only reuse
---------------
* ``phys_scenes_v3_random``: ``build_random_scenes_v3()`` / ``get_scene_v3()``
  for the five stadium configs (sids 201..205).
* ``targets_v3_random``: ``sample_target`` / ``sample_motion`` /
  ``evaluate_motion`` / ``emit_target_xml`` / ``target_to_dict`` /
  ``motion_to_dict``. The rich target (non-sphere shapes, textures, all six
  motion modes) is emitted for real into the compiled model; it is NOT reduced
  to a sphere + sinusoid.
* ``phys_scenes_v2``: the public ``PhysSceneV2Cfg`` / ``MoverSpec`` /
  ``TargetSpec`` dataclasses and the S1 template path / simulation constants.
  The terrain / mover XML emitters are pure string + coordinate helpers copied
  verbatim from ``phys_scenes_v2.py`` (source attribution below) so this module
  stays self-contained; the v2 file itself is never written to.

Model assembly per lane
-----------------------
1. Stadium track geometry from the v3 ``PhysSceneV2Cfg`` (walls + terrain
   segments + moving obstacle boxes), exactly the v2 emission layout.
2. The S1 v5 robot template attached through ``MjSpec.attach`` (same as v2).
3. ONE ``mocap="true"`` rich target body emitted by ``emit_target_xml``. Its
   world pose is driven every physics step from ``evaluate_motion(m, t, origin)``
   so the motion advances with physical time (mocap body, non-colliding).

Public interface
----------------
* ``build_v3_lane(cfg, seed=0, target=None, motion=None, render_camera=False)``
* ``V3Lane``: one copy. ``reset / step / teacher_obs / proprio_obs / close`` plus
  the target-reading interface used by an observe-then-track policy:
  ``target_pose()``, ``target_velocity()``, ``target_quat()``,
  ``target_feature()``, ``target_body_id()``, ``target_geom_ids()``.
* ``V3VecEnv``: synchronous batch over the five v3 scenes, N copies per scene,
  drop-in for the existing trainer contract (``.lanes / .num_envs / .reset /
  .step / .proprio_obs / .close``).

Hard rules honoured in this layer
---------------------------------
* CPU only. No desktop viewer, no offscreen renderer, no screenshot, no GPU, no
  closed-loop policy evaluation.
* Target motion is evaluated from the physical clock ``data.time`` /
  ``self.t_sim``; mocap bodies have no joint velocity, so target velocity is
  reported by finite difference of world position.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(REPO_ROOT), str(REPO_ROOT / "tools" / "robomaster" / "world_track")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phys_terrain import emit_outer_walls_xml, emit_segment_xml  # noqa: E402
from wt_common import StadiumTrack  # noqa: E402
from phys_scenes_v2 import (  # noqa: E402  (public dataclasses + constants)
    MoverSpec,
    PhysSceneV2Cfg,
    TargetSpec,
    S1_V5_XML,
    SIM_DT,
)
from phys_scenes_v3_random import (  # noqa: E402
    build_random_scenes_v3,
    get_scene_v3,
)
import targets_v3_random as tgt_mod  # noqa: E402
from targets_v3_random import (  # noqa: E402
    MotionV3,
    TargetV3,
    evaluate_motion,
    emit_target_xml,
    motion_to_dict,
    sample_motion,
    sample_target,
    target_to_dict,
)

# Driver / camera imports mirror phys_scenes_v2.py (public task package).
from tasks.robomaster.common.mecanum_physics import (  # noqa: E402
    MecanumMuJoCoDriver,
    MecanumParams,
)

# ─────────────────────────── simulation constants (mirror v2) ──────────────────
DECIMATION = 25
CONTROL_DT = SIM_DT * DECIMATION  # 0.05 s = 20 Hz

VX_MIN, VX_MAX = -0.36, 0.50
VY_LIM = 0.40
WZ_LIM = 1.50
GYAW_LIM = math.radians(250.0)
GPITCH_MIN, GPITCH_MAX = math.radians(-20.0), math.radians(35.0)
GIMBAL_MAX_STEP = math.radians(540.0) * CONTROL_DT

TEACHER_OBS_DIM = 23
PROPRIO_DIM = 12
ACTION_DIM = 5
CAM_W, CAM_H = 128, 72

WHEELBASE_M = 0.220  # copied from phys_scenes_v2.py (real S1 wheelbase, m)

# Expected S1 v5 part names (attached without prefix).
ROBOT_BODIES = {
    "base_link", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr",
    "gimbal_yaw_link", "gimbal_pitch_link",
}
ROBOT_JOINTS = {
    "root", "wheel_fl_joint", "wheel_fr_joint", "wheel_rl_joint", "wheel_rr_joint",
    "gimbal_yaw", "gimbal_pitch",
}
ROBOT_ACTUATORS = {"act_gyaw", "act_gpitch"}


# ════════════════════════ copied v2 terrain / mover emitters ════════════════════════
# The four helpers below are copied VERBATIM from phys_scenes_v2.py (lines ~218-394
# in the current v2 file). They are pure coordinate/string builders; copying
# them here keeps this module self-contained and avoids any write to v2. Source
# of truth remains phys_scenes_v2.py; if v2 is refactored, re-sync this block.

def _hfield_elev(nrow: int, ncol: int, amp: float, seed: int,
                 waves: tuple = ((1.0, 0.8, 0.7, 0.0), (0.5, 1.3, 1.1, 0.0),
                                 (0.25, 1.8, 1.6, 0.0))):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, ncol)
    y = np.linspace(0.0, 1.0, nrow)
    X, Y = np.meshgrid(x, y)
    e = np.zeros_like(X)
    for w, fx, fy, ph in waves:
        phx = ph + rng.uniform(0, 0.6)
        e += w * np.sin(2 * np.pi * fx * X + phx) * np.cos(2 * np.pi * fy * Y + 0.5 * phx)
    e -= e.min()
    if e.max() > 1e-9:
        e /= e.max()
    bx = np.clip(np.minimum(x, 1.0 - x) / 0.18, 0.0, 1.0)
    by = np.clip(np.minimum(y, 1.0 - y) / 0.18, 0.0, 1.0)
    taper = np.outer(by, bx)
    taper = taper * taper * (3.0 - 2.0 * taper)
    e *= taper
    if e.max() > 1e-9:
        e /= e.max()
    return e.astype(np.float32)


def _pose(track: StadiumTrack, side: str, u: float, d: float):
    x, y = track.uv_to_xy(side, u, d)
    yaw = 0.0 if side == "bottom" else math.pi
    return x, y, yaw


def _emit_v2_segment(track, side, seg, prefix, idx):
    """Return (geom_lines, body_lines, hfield_specs) for one segment.

    Legacy kinds delegate to phys_terrain.emit_segment_xml (public); hfield /
    stairs / trench / gravel are emitted here exactly as in v2.
    """
    k = seg.kind
    if k not in ("hfield", "stairs", "trench", "gravel"):
        gs, bs = emit_segment_xml(track, side, seg, prefix, idx)
        return gs, bs, []

    ln = seg.u1 - seg.u0
    w_half = track.width / 2.0
    base = f"{prefix}{side}_{idx}_{k}"
    geoms: list[str] = []
    bodies: list[str] = []
    hfields: list = []
    p = seg.params

    def box(name, u, d, z, sx, sy, sz, rgba, friction="1.0 0.005 0.0001", pitch=0.0):
        x, y, yaw = _pose(track, side, u, d)
        geoms.append(
            f'    <geom name="{name}" type="box" pos="{x:.5f} {y:.5f} {z:.5f}" '
            f'size="{sx:.5f} {sy:.5f} {sz:.5f}" euler="0 {pitch:.6f} {yaw:.6f}" '
            f'contype="1" conaffinity="1" friction="{friction}" rgba="{rgba}"/>'
        )

    if k == "hfield":
        amp = float(p.get("amp", 0.02))
        nrow = int(p.get("nrow", 40))
        ncol = int(p.get("ncol", 48))
        seed = int(p.get("seed", 0))
        elev = _hfield_elev(nrow, ncol, amp, seed)
        aname = f"{base}_hf"
        size = (0.5 * ln, w_half * 0.96, amp, 0.01)
        hfields.append((aname, nrow, ncol, size, elev))
        x, y, _ = _pose(track, side, 0.5 * (seg.u0 + seg.u1), 0.0)
        geoms.append(
            f'    <geom name="{base}_g" type="hfield" hfield="{aname}" '
            f'pos="{x:.5f} {y:.5f} 0" friction="1.0 0.005 0.0001" rgba="0.55 0.62 0.45 1"/>'
        )
    elif k == "stairs":
        n = int(p.get("n", 3))
        rise = float(p.get("rise", 0.012))
        tread = float(p.get("tread", 0.07))
        plat = float(p.get("plat", 0.14))
        need = 2 * n * tread + plat
        if need > ln + 1e-6:
            raise ValueError(f"stairs {base}: need {need:.3f} m > segment {ln:.3f} m")
        H = n * rise
        u = seg.u0
        rgba = "0.62 0.58 0.52 1"
        for i in range(n):
            h = (i + 1) * rise
            box(f"{base}_up{i}", u + 0.5 * tread, 0.0, 0.5 * h, 0.5 * tread, w_half * 0.96,
                0.5 * h, rgba)
            u += tread
        box(f"{base}_plat", u + 0.5 * plat, 0.0, 0.5 * H, 0.5 * plat, w_half * 0.96, 0.5 * H,
            "0.55 0.55 0.60 1")
        u += plat
        for i in range(n):
            h = (n - i) * rise
            box(f"{base}_dn{i}", u + 0.5 * tread, 0.0, 0.5 * h, 0.5 * tread, w_half * 0.96,
                0.5 * h, rgba)
            u += tread
    elif k == "trench":
        gap = float(p.get("gap", 0.12))
        lip = float(p.get("lip", 0.015))
        if gap >= WHEELBASE_M - 0.04:
            raise ValueError(f"trench {base}: gap {gap} too wide for wheelbase {WHEELBASE_M}")
        umid = 0.5 * (seg.u0 + seg.u1)
        ga, gb = umid - 0.5 * gap, umid + 0.5 * gap
        la, lb = ga - seg.u0, seg.u1 - gb
        rgba = "0.50 0.52 0.56 1"
        if la > 1e-4:
            box(f"{base}_slabA", seg.u0 + 0.5 * la, 0.0, 0.5 * lip, 0.5 * la, w_half * 0.96,
                0.5 * lip, rgba)
        if lb > 1e-4:
            box(f"{base}_slabB", gb + 0.5 * lb, 0.0, 0.5 * lip, 0.5 * lb, w_half * 0.96,
                0.5 * lip, rgba)
        box(f"{base}_bottom", umid, 0.0, 0.0005, 0.5 * gap, w_half * 0.96, 0.0005,
            "0.16 0.17 0.20 1", friction="0.9 0.005 0.0001")
    elif k == "gravel":
        mu = float(p.get("mu", 0.35))
        n_peb = int(p.get("n_pebbles", 10))
        pr = float(p.get("pebble_r", 0.007))
        seed = int(p.get("seed", 0))
        box(f"{base}_base", 0.5 * (seg.u0 + seg.u1), 0.0, -0.0032, 0.5 * ln, w_half * 0.96,
            0.0040, "0.60 0.56 0.50 0.95", friction=f"{mu:.3f} 0.002 0.0001")
        rng = np.random.default_rng(seed)
        for i in range(n_peb):
            up = seg.u0 + rng.uniform(0.05, ln - 0.05)
            dp = rng.uniform(-w_half * 0.8, w_half * 0.8)
            r = pr * rng.uniform(0.7, 1.3)
            x, y, _ = _pose(track, side, up, dp)
            cz = 0.0008 + 0.4 * r
            geoms.append(
                f'    <geom name="{base}_peb{i}" type="sphere" pos="{x:.5f} {y:.5f} {cz:.5f}" '
                f'size="{r:.5f}" contype="1" conaffinity="1" '
                f'friction="{mu:.3f} 0.002 0.0001" rgba="0.47 0.44 0.40 1"/>'
            )
    return geoms, bodies, hfields


def _emit_mover(track, mi, mv: MoverSpec, prefix):
    """Moving obstacle body + slide joint + position actuator (copied from v2)."""
    x, y, _ = _pose(track, mv.side, mv.u, mv.d)
    name = f"{prefix}mover_{mi}"
    hx, hy, hz = mv.half_size
    axis = "0 1 0" if mv.axis == "lateral" else "1 0 0"
    lim = mv.amp + 0.03
    body = (
        f'    <body name="{name}" pos="{x:.5f} {y:.5f} {hz + 0.003:.5f}">\n'
        f'      <joint name="{name}_j" type="slide" axis="{axis}" limited="true" '
        f'range="{-lim:.4f} {lim:.4f}" damping="2.0" armature="0.02"/>\n'
        f'      <geom name="{name}_g" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
        f'mass="{mv.mass:.3f}" contype="1" conaffinity="1" '
        f'friction="0.45 0.005 0.0001" rgba="{mv.rgba}"/>\n'
        f'    </body>'
    )
    act = (
        f'    <position name="{name}_a" joint="{name}_j" kp="400.0" '
        f'ctrlrange="{-mv.amp:.4f} {mv.amp:.4f}" forcerange="-40 40"/>'
    )
    return body, act, name


# ═══════════════════════════════ XML assembly ════════════════════════════════

def _build_track(cfg: PhysSceneV2Cfg) -> StadiumTrack:
    return StadiumTrack(cfg.L, cfg.R, cfg.width)


def _assemble_xml(cfg: PhysSceneV2Cfg, track: StadiumTrack,
                  target_emit) -> tuple[str, list, list[MoverSpec], list[str]]:
    """Assemble the base MuJoCo XML string for one lane.

    Returns ``(xml, hfield_specs, mover_specs, mover_names)``.
    ``target_emit`` is the ``EmitXML`` bundle from ``emit_target_xml`` (asset +
    rich target body).
    """
    world_geoms: list[str] = []
    dyn_bodies: list[str] = []
    hfield_specs: list = []
    mover_acts: list[str] = []
    mover_names: list[str] = []

    world_geoms.extend(emit_outer_walls_xml(track, ""))
    for side in ("bottom", "top"):
        for si, seg in enumerate(cfg.segments.get(side, [])):
            gs, bs, hfs = _emit_v2_segment(track, side, seg, "", si)
            world_geoms.extend(gs)
            dyn_bodies.extend(bs)
            hfield_specs.extend(hfs)
    for mi, mv in enumerate(cfg.movers):
        b, a, nm = _emit_mover(track, mi, mv, "")
        dyn_bodies.append(b)
        mover_acts.append(a)
        mover_names.append(nm)

    # Asset block: hfield declarations + target textures/materials/meshes.
    hf_lines: list[str] = []
    for aname, nrow, ncol, size, _elev in hfield_specs:
        hf_lines.append(
            f'    <hfield name="{aname}" nrow="{nrow}" ncol="{ncol}" '
            f'size="{size[0]:.5f} {size[1]:.5f} {size[2]:.5f} {size[3]:.5f}"/>'
        )
    asset_lines = hf_lines + ([target_emit.asset] if target_emit.asset else [])
    asset_xml = ""
    if asset_lines:
        asset_xml = "  <asset>\n" + "\n".join(asset_lines) + "\n  </asset>"

    xml = f"""
<mujoco model="{cfg.key}_v3env">
  <compiler angle="radian"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
{asset_xml}
  <worldbody>
    <light pos="0 0 8" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="25 25 0.1" contype="1" conaffinity="1"
          friction="1.0 0.005 0.0001" rgba="0.22 0.25 0.29 1"/>
{chr(10).join(world_geoms)}
{chr(10).join(dyn_bodies)}
{target_emit.body}
  </worldbody>
  <actuator>
{chr(10).join(mover_acts)}
  </actuator>
</mujoco>
"""
    return xml, hfield_specs, list(cfg.movers), mover_names


def _scale_action(act_norm):
    a = np.clip(np.asarray(act_norm, dtype=np.float32), -1.0, 1.0)
    vx = (float(a[0]) * VX_MAX) if a[0] >= 0.0 else (float(a[0]) * abs(VX_MIN))
    vy = float(a[1]) * VY_LIM
    wz = float(a[2]) * WZ_LIM
    gyaw = float(a[3]) * GYAW_LIM
    gpitch = GPITCH_MIN + 0.5 * (float(a[4]) + 1.0) * (GPITCH_MAX - GPITCH_MIN)
    return vx, vy, wz, gyaw, gpitch


# ════════════════════════════════ lane ══════════════════════════════════════

class V3Lane:
    """One v3 scene copy: real-physics S1 + one rich random mocap target.

    The action/obs contract mirrors ``SceneV2Lane`` (5-dim action @20 Hz,
    23-dim teacher obs, 12-dim proprio). The target is driven from the v3 motion
    module, not from the v2 sphere-marker sinusoid.
    """

    def __init__(self, cfg: PhysSceneV2Cfg, seed: int = 0,
                 target: Optional[TargetV3] = None, motion: Optional[MotionV3] = None,
                 render_camera: bool = False, attach_robot: bool = True):
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.render_camera = render_camera
        self.attach_robot = attach_robot

        # ---- sample the rich target + motion (deterministic from self.rng) ----
        if target is None:
            target = sample_target(self.rng)
        if motion is None:
            track = _build_track(cfg)
            motion = sample_motion(self.rng, length_m=track.P)
        self.target: TargetV3 = target
        self.motion: MotionV3 = motion

        prefix = f"lane{self.seed}_tgt"
        self.target_emit = emit_target_xml(self.target, self.motion, prefix, collision=False)
        self.target_body_name = self.target_emit.name

        self.track = _build_track(cfg)
        self.model, self.data, self.meta = self._compile()

        # ---- resolve handles ----
        self.driver = self.meta["driver"]
        self.cam_id = self.meta["cam_id"]
        self.root_qadr = self.meta["root_qadr"]
        self.root_vadr = self.meta["root_vadr"]
        self.gyaw_qadr = self.meta["gimbal_yaw_qadr"]
        self.gpitch_qadr = self.meta["gimbal_pitch_qadr"]
        self.gyaw_aid = self.meta["gyaw_aid"]
        self.gpitch_aid = self.meta["gpitch_aid"]
        self.gyaw_vadr = self.meta["gimbal_yaw_vadr"]
        self.gpitch_vadr = self.meta["gimbal_pitch_vadr"]
        self.gyro_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")

        self.tgt_body_id = self.meta["tgt_body_id"]
        self.tgt_mid = self.meta["tgt_mid"]
        self.tgt_geom_ids = self.meta["tgt_geom_ids"]
        self.floor_gid = self.meta["floor_gid"]
        self.base_floor_mu = float(self.model.geom_friction[self.floor_gid, 0])
        self.mover_aids = self.meta["mover_aids"]
        self.mover_specs = self.meta["mover_specs"]

        # Target motion frame: origin at spawn; future track-following can retarget
        # this through ``set_target_origin``.
        self.target_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._prev_tgt_pos: Optional[np.ndarray] = None
        self._prev_tgt_t: float = 0.0

        self.t_sim = 0.0
        self.step_count = 0
        self.prev_s = 0.0
        self.last_mu = 1.0
        self.total_progress = 0.0
        self.wall_hits = 0
        self.prev_act = np.zeros(ACTION_DIM, dtype=np.float32)
        self.last_gyaw_cmd = 0.0
        self.last_gpitch_cmd = 0.0
        self._delay_buf = np.zeros((3, ACTION_DIM), dtype=np.float32)
        self._delay_idx = 0

        self._renderer = (mujoco.Renderer(self.model, height=CAM_H, width=CAM_W)
                          if render_camera else None)
        self.reset()

    # ─────────────────────────── model build ───────────────────────────
    def _compile(self):
        xml, hfield_specs, mover_specs, mover_names = _assemble_xml(
            self.cfg, self.track, self.target_emit)
        spec = mujoco.MjSpec.from_string(xml)

        meta: dict = {"hfield_specs": hfield_specs, "mover_specs": mover_specs,
                      "mover_names": mover_names}

        if self.attach_robot:
            robot_tpl = mujoco.MjSpec.from_file(str(S1_V5_XML))
            sx, sy = self.track.uv_to_xy("bottom", 0.10, 0.0)
            frame = spec.worldbody.add_frame()
            frame.pos = [sx, sy, 0.0]
            spec.attach(robot_tpl, prefix="", frame=frame)

        model = spec.compile()
        data = mujoco.MjData(model)

        # Fill heightfield elevation buffers (proven runtime approach; no files).
        for aname, nrow, ncol, _size, elev in hfield_specs:
            hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, aname)
            if hid < 0:
                raise RuntimeError(f"hfield asset {aname} missing after compile")
            adr = int(model.hfield_adr[hid])
            n = int(model.hfield_nrow[hid]) * int(model.hfield_ncol[hid])
            model.hfield_data[adr:adr + n] = elev.ravel()

        # ---- target handles ----
        tgt_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.target_body_name)
        if tgt_body < 0:
            raise RuntimeError(f"target body {self.target_body_name} missing after compile")
        tgt_mid = int(model.body_mocapid[tgt_body])
        tgt_geom_ids = [
            g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
                self.target_body_name.replace("_target", ""))
        ]
        meta["tgt_body_id"] = int(tgt_body)
        meta["tgt_mid"] = tgt_mid
        meta["tgt_geom_ids"] = tgt_geom_ids
        meta["floor_gid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        meta["mover_aids"] = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{nm}_a")
            for nm in mover_names
        ]

        if self.attach_robot:
            params = MecanumParams()
            meta["driver"] = MecanumMuJoCoDriver(model, prefix="", params=params)
            meta["cam_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "onboard")
            root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
            meta["root_qadr"] = int(model.jnt_qposadr[root_jid])
            meta["root_vadr"] = int(model.jnt_dofadr[root_jid])
            for jn, tag in (("gimbal_yaw", "gimbal_yaw"), ("gimbal_pitch", "gimbal_pitch")):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                meta[f"{tag}_qadr"] = int(model.jnt_qposadr[jid])
                meta[f"{tag}_vadr"] = int(model.jnt_dofadr[jid])
            meta["gyaw_aid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gyaw")
            meta["gpitch_aid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gpitch")
        else:
            meta["driver"] = None
            meta["cam_id"] = -1
            meta["root_qadr"] = meta["root_vadr"] = 0
            for tag in ("gimbal_yaw", "gimbal_pitch"):
                meta[f"{tag}_qadr"] = meta[f"{tag}_vadr"] = 0
            meta["gyaw_aid"] = meta["gpitch_aid"] = -1

        mujoco.mj_forward(model, data)
        return model, data, meta

    # ────────────────────────── target motion ──────────────────────────
    def set_target_origin(self, xy: tuple[float, float]) -> None:
        """Reposition the motion-pattern origin (world XY). Z follows the pattern."""
        self.target_origin = (float(xy[0]), float(xy[1]), 0.0)

    def _place_target(self) -> np.ndarray:
        """Drive the mocap target from the v3 motion model at physical time t_sim."""
        p = evaluate_motion(self.motion, self.t_sim, origin=self.target_origin)
        self.data.mocap_pos[self.tgt_mid] = p
        # finite-difference velocity bookkeeping
        if self._prev_tgt_pos is not None and self.t_sim > self._prev_tgt_t + 1e-9:
            dt = self.t_sim - self._prev_tgt_t
            self._tgt_vel = (np.asarray(p) - self._prev_tgt_pos) / dt
        else:
            self._tgt_vel = np.zeros(3, dtype=np.float64)
        self._prev_tgt_pos = np.asarray(p, dtype=np.float64)
        self._prev_tgt_t = self.t_sim
        return np.asarray(p, dtype=np.float64)

    # ─────────────────── target-reading interface (policy) ──────────────
    def target_pose(self) -> np.ndarray:
        """World XYZ of the target body (mocap), shape (3,)."""
        return np.asarray(self.data.mocap_pos[self.tgt_mid], dtype=np.float64).copy()

    def target_quat(self) -> np.ndarray:
        """Target orientation quaternion [w, x, y, z]. Mocap body has no rotation
        channel in this layer, so identity is reported."""
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def target_velocity(self) -> np.ndarray:
        """World-frame target linear velocity (m/s), finite-differenced, shape (3,)."""
        return np.asarray(getattr(self, "_tgt_vel", np.zeros(3)), dtype=np.float64).copy()

    def target_feature(self) -> dict:
        """Static/appearance + motion descriptor for observe-then-track learning."""
        return {
            "body_id": int(self.tgt_body_id),
            "geom_ids": [int(g) for g in self.tgt_geom_ids],
            "target": target_to_dict(self.target),
            "motion": motion_to_dict(self.motion),
        }

    def target_body_id(self) -> int:
        return int(self.tgt_body_id)

    def target_geom_ids(self) -> list[int]:
        return list(self.tgt_geom_ids)

    # ──────────────────────────── reset ────────────────────────────────
    def reset(self, spawn_s: Optional[float] = None):
        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_friction[self.floor_gid, 0] = (
            self.base_floor_mu * float(self.rng.uniform(0.75, 1.25)))

        s0 = float(self.rng.uniform(0.04, 0.30)) if spawn_s is None else float(spawn_s)
        d0 = float(self.rng.uniform(-0.06, 0.06))
        x0, y0, tx, ty = self.track.point(s0)
        yaw0 = math.atan2(ty, tx) + float(self.rng.uniform(-0.10, 0.10))

        # Place target origin at the spawn point on the bottom straight.
        self.set_target_origin((x0, y0))

        if self.attach_robot:
            qa = self.root_qadr
            self.data.qpos[qa + 0] = x0 - ty * d0
            self.data.qpos[qa + 1] = y0 + tx * d0
            self.data.qpos[qa + 2] = 0.0731
            self.data.qpos[qa + 3] = math.cos(0.5 * yaw0)
            self.data.qpos[qa + 4] = 0.0
            self.data.qpos[qa + 5] = 0.0
            self.data.qpos[qa + 6] = math.sin(0.5 * yaw0)
        self.data.qvel[:] = 0.0
        self._delay_buf[:] = 0.0
        self.prev_act[:] = 0.0
        self.last_gyaw_cmd = 0.0
        self.last_gpitch_cmd = 0.0
        self.t_sim = 0.0
        self.step_count = 0
        self.prev_s = s0
        self.last_mu = 1.0
        self.total_progress = 0.0
        self.wall_hits = 0
        self._prev_tgt_pos = None
        self._prev_tgt_t = 0.0
        self._tgt_vel = np.zeros(3, dtype=np.float64)

        self._set_movers()
        self._place_target()
        mujoco.mj_forward(self.model, self.data)
        return self.teacher_obs()

    def _set_movers(self):
        for aid, mv in zip(self.mover_aids, self.mover_specs, strict=True):
            ref = mv.amp * math.sin(2 * math.pi * mv.freq * self.t_sim + mv.phase)
            self.data.ctrl[aid] = ref

    # ──────────────────────────── step ─────────────────────────────────
    def step(self, action_norm):
        a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
        self._delay_idx = (self._delay_idx + 1) % len(self._delay_buf)
        self._delay_buf[self._delay_idx] = a
        r_idx = (self._delay_idx - 0) % len(self._delay_buf)
        a_exec = self._delay_buf[r_idx]
        vx, vy, wz, gyaw_tgt, gpitch_tgt = _scale_action(a_exec)
        gyaw_cmd = max(self.last_gyaw_cmd - GIMBAL_MAX_STEP,
                       min(self.last_gyaw_cmd + GIMBAL_MAX_STEP, gyaw_tgt))
        gpitch_cmd = max(self.last_gpitch_cmd - GIMBAL_MAX_STEP,
                         min(self.last_gpitch_cmd + GIMBAL_MAX_STEP, gpitch_tgt))
        self.last_gyaw_cmd = gyaw_cmd
        self.last_gpitch_cmd = gpitch_cmd
        self.data.ctrl[self.gyaw_aid] = gyaw_cmd
        self.data.ctrl[self.gpitch_aid] = gpitch_cmd
        self._set_movers()

        hit_wall = False
        mu_acc = 0.0
        mu_cnt = 0
        for _ in range(DECIMATION):
            self.driver.apply(self.data, vx, vy, wz, diag={})
            mujoco.mj_step(self.model, self.data)
            self.t_sim += SIM_DT
        # Target motion advances with physical time after the physics sub-steps.
        self._place_target()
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
        tipped = abs(st["roll"]) > math.radians(38.0) or abs(st["pitch"]) > math.radians(38.0)
        nonfinite = not all(math.isfinite(v) for v in st.values())
        done = tipped or nonfinite or (self.step_count >= 400)
        info = {"progress_m": self.total_progress, "comp_err_deg": math.degrees(comp_err),
                "tipped": tipped, "nonfinite": nonfinite, "vbx": st["vbx"], "vby": st["vby"]}
        self.prev_act = a.copy()
        self.step_count += 1
        reward = 0.0
        return self.teacher_obs(), reward, done, info

    def _gimbal_angles_to_target(self):
        cam_pos = self.data.cam_xpos[self.cam_id]
        tgt_pos = self.data.mocap_pos[self.tgt_mid]
        rel_w = tgt_pos - cam_pos
        rot_cam = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        pc = rot_cam.T @ rel_w
        fwd = max(1e-4, float(-pc[2]))
        err_yaw = math.atan2(-float(pc[0]), fwd)
        err_pitch = math.atan2(-float(pc[1]), fwd)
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
        obs = [
            st["vbx"], st["vby"], st["vbz"],
            float(self.data.cvel[self.driver.base_body_id, 0]),
            float(self.data.cvel[self.driver.base_body_id, 1]),
            st["wbz"], st["roll"], st["pitch"],
            math.sin(hdg_err), math.cos(hdg_err),
            d_now / max(self.track.width, 0.1),
            self.last_mu,
            float(rel_b[0]) / 2.0, float(rel_b[1]) / 2.0, float(rel_b[2]) / 2.0,
            err_yaw, err_pitch,
            gyaw / GYAW_LIM,
            (gpitch - 0.5 * (GPITCH_MIN + GPITCH_MAX)) / max(0.5 * (GPITCH_MAX - GPITCH_MIN), 1e-3),
            float(self.prev_act[0]), float(self.prev_act[1]), float(self.prev_act[2]),
            float(self.prev_act[3]),
        ]
        return np.array(obs, dtype=np.float32)

    def proprio_obs(self) -> np.ndarray:
        st = self.driver.body_state(self.data)
        gyaw = float(self.data.qpos[self.gyaw_qadr])
        gpitch = float(self.data.qpos[self.gpitch_qadr])
        gyaw_v = float(self.data.qvel[self.gyaw_vadr])
        gpitch_v = float(self.data.qvel[self.gpitch_vadr])
        gyro_adr = int(self.model.sensor_adr[self.gyro_sid])
        gyro = self.data.sensordata[gyro_adr:gyro_adr + 3]
        obs = [
            gyaw / GYAW_LIM,
            (gpitch - 0.5 * (GPITCH_MIN + GPITCH_MAX)) / max(0.5 * (GPITCH_MAX - GPITCH_MIN), 1e-3),
            gyaw_v / 3.0, gpitch_v / 3.0,
            float(gyro[0]) / 2.0, float(gyro[1]) / 2.0, float(gyro[2]) / 2.0,
            st["roll"] / 0.5, st["pitch"] / 0.5,
            float(self.prev_act[0]), float(self.prev_act[1]), float(self.prev_act[2]),
        ]
        return np.array(obs, dtype=np.float32)

    @staticmethod
    def _wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def render_rgb(self):
        if self._renderer is None:
            raise RuntimeError("Renderer disabled (pass render_camera=True).")
        self._renderer.update_scene(self.data, camera=self.cam_id)
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ═══════════════════════════════ vec env ═════════════════════════════════════

class V3VecEnv:
    """Synchronous batch: five v3 scenes, ``num_envs`` independent copies per scene.

    Drop-in for the existing trainer: ``.lanes``, ``.num_envs``, ``.reset()``,
    ``.step(actions)``, ``.proprio_obs()``, ``.close()``.
    """

    def __init__(self, scene_ids: Optional[list[int]] = None, num_envs: int = 20,
                 seed: int = 2026, render_camera: bool = False):
        if scene_ids is None:
            scene_ids = [c.sid for c in build_random_scenes_v3()]
        self.scene_ids = list(scene_ids)
        self.copies_per_scene = int(num_envs)
        self.obs_dim = TEACHER_OBS_DIM
        self.proprio_dim = PROPRIO_DIM
        self.action_dim = ACTION_DIM
        self.lanes: list[V3Lane] = []
        for si, sid in enumerate(self.scene_ids):
            cfg = get_scene_v3(sid)
            for i in range(self.copies_per_scene):
                self.lanes.append(
                    V3Lane(cfg, seed=seed + si * 1000 + i * 97, render_camera=render_camera)
                )
        # Total lane count (matches existing vec-env contract: num_envs == len(lanes)).
        self.num_envs = len(self.lanes)

    def reset(self) -> np.ndarray:
        return np.stack([ln.reset() for ln in self.lanes], axis=0)

    def proprio_obs(self) -> np.ndarray:
        return np.stack([ln.proprio_obs() for ln in self.lanes], axis=0)

    def step(self, actions: np.ndarray):
        obs = np.empty((len(self.lanes), TEACHER_OBS_DIM), dtype=np.float32)
        rews = np.empty((len(self.lanes),), dtype=np.float32)
        dones = np.empty((len(self.lanes),), dtype=np.bool_)
        infos: list[dict] = []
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


# ═══════════════════════════════ factories ═══════════════════════════════════

def build_v3_lane(cfg: PhysSceneV2Cfg, seed: int = 0,
                  target: Optional[TargetV3] = None, motion: Optional[MotionV3] = None,
                  render_camera: bool = False) -> V3Lane:
    """Build one v3 lane (one S1 + one rich random target)."""
    return V3Lane(cfg, seed=seed, target=target, motion=motion,
                  render_camera=render_camera)


def build_v3_scene_lanes(sid: int, num_envs: int, seed: int = 2026) -> list[V3Lane]:
    """Build ``num_envs`` copies of one v3 scene (sid 201..205)."""
    cfg = get_scene_v3(sid)
    return [V3Lane(cfg, seed=seed + i * 97) for i in range(num_envs)]


__all__ = [
    "V3Lane",
    "V3VecEnv",
    "build_v3_lane",
    "build_v3_scene_lanes",
    "TEACHER_OBS_DIM",
    "PROPRIO_DIM",
    "ACTION_DIM",
]
