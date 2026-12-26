"""Complex real-physics scenes v2 for RoboMaster S1 v5 (additive, WS4).

Extends the v1 scene family (`phys_scenes.py`) with harder but still physically
plausible terrain and *dynamic* elements, all inside the real S1 envelope:

  New static terrain kinds (emitted here, on top of the legacy v1 kinds):
    - `hfield`  : genuine MuJoCo heightfield undulation (smooth rolling hills,
                  edge-tapered to the floor so there is no catching step).
    - `stairs`  : low climbable step terrace (rise <= 1.5 cm per step, up +
                  platform + down), replacing the impossible tall vertical stairs.
    - `trench`  : a real floor gap bridged by the 0.22 m wheelbase (gap <= 0.13 m,
                  slab lips <= 1.5 cm), i.e. a crossable gully.
    - `gravel`  : low-friction slab (mu ~ 0.35) scattered with small static pebbles.

  Dynamic elements:
    - `MoverSpec` : moving obstacle = a finite-mass box on a 1-DoF slide joint
                    driven by a position actuator along a sinusoidal trajectory.
                    Pure translation (no tipping), two-way physical interaction.
    - `TargetSpec`: a mocap visual marker sweeping ahead of the robot with lateral
                    sway + vertical bob, for gimbal tracking (no collision).

Legacy kinds (`ramp_up/down`, `curved_ramp`, `platform`, `bumps`, `ice`, `rough`,
`narrow`, `pillars`, `crates`, `start_gate`, `flat`) are delegated unchanged to
`phys_terrain.emit_segment_xml`, so v1 behaviour is preserved bit-for-bit.

Design rules honoured: no floating bodies (every static geom rests on the floor,
movers rest on the floor, heightfield min elevation = floor), realistic mass /
friction / size, and compile + short-step stability verified by the WS4 probe.

This module does NOT modify `mecanum_physics.py`, `phys_terrain.py`,
`phys_scenes.py` or `phys_rl_env.py`; it is a drop-in additive layer.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(REPO_ROOT), str(REPO_ROOT / "tools" / "robomaster" / "world_track")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phys_terrain import PhysSeg, emit_outer_walls_xml, emit_segment_xml  # noqa: E402
from tasks.robomaster.common.mecanum_physics import (  # noqa: E402
    MecanumMuJoCoDriver,
    MecanumParams,
)
from wt_common import StadiumTrack  # noqa: E402
from motor_model import MotorConfig, MotorModel  # noqa: E402
from camera_model import CameraConfig, CameraModel  # noqa: E402
from chassis_guard import (  # noqa: E402
    ChassisGuard,
    ChassisGuardCfg,
    HeadingHold,
    HeadingHoldCfg,
)


def _env_flag(name: str) -> bool:
    """True when env var `name` is set to a truthy value (layers are OFF by default)."""
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


SIM_DT = 0.002
DECIMATION = 25
CONTROL_DT = SIM_DT * DECIMATION  # 0.05 s = 20 Hz

# S1 safe control envelope (identical to phys_rl_env.py).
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


def proprio_dim() -> int:
    """Student proprio size: 12 legacy, 14 with ROBOMASTER_PROPRIO_EXT=1 (wheel odometry)."""
    return PROPRIO_DIM + (2 if _env_flag("ROBOMASTER_PROPRIO_EXT") else 0)


def teacher_obs_dim() -> int:
    """Teacher observation size: 23 legacy, 39 with ROBOMASTER_TEACHER_OBST=1 (4 props x 4)."""
    return TEACHER_OBS_DIM + (16 if _env_flag("ROBOMASTER_TEACHER_OBST") else 0)

S1_V5_XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v5_phys.xml"

# Real S1 geometry facts used to keep v2 terrain inside capability.
WHEEL_RADIUS_M = 0.05754
WHEELBASE_M = 0.220          # front->rear wheel centre distance
CHASSIS_CLEARANCE_M = 0.033  # ~3.3 cm above wheel bottoms
ROBOT_HALF_W_M = 0.120


# ────────────────────────────── config dataclasses ──────────────────────────────
class RectTrack:
    """Straight task line on an OPEN field (RMUC-style battlefield).

    Same interface as `StadiumTrack` so `SceneV2Lane` works unchanged:
    `point(s) -> (x, y, tx, ty)`, `project(x, y) -> (s, delta)`, `uv_to_xy(side, u, d)`,
    `P`, `width`, `L`, `R`.

    Travel direction is +x along the line y = y0 and `delta > 0` means LEFT (+y), exactly
    like the stadium track. The line is NOT a corridor: `width` only scales the centring
    reward, nothing physical keeps the robot on it. That is the point - a robot that cannot
    hold its heading has nowhere to hide.
    """

    closed = False

    def __init__(self, x0: float, x1: float, y0: float = 0.0, width: float = 1.0) -> None:
        self.x0 = float(x0)
        self.x1 = float(x1)
        self.y0 = float(y0)
        self.width = float(width)
        self.P = abs(self.x1 - self.x0)
        self.L = self.P
        self.R = 0.0

    def point(self, s: float):
        s = max(0.0, min(self.P, float(s)))
        return self.x0 + s, self.y0, 1.0, 0.0

    def project(self, x: float, y: float):
        s = max(0.0, min(self.P, float(x) - self.x0))
        return s, float(y) - self.y0

    def uv_to_xy(self, side: str, u: float, d: float):
        return self.x0 + float(u), self.y0 + float(d)


@dataclass
class MoverSpec:
    """A moving obstacle: finite-mass box on a slide joint, sinusoidal trajectory."""
    side: str
    u: float
    d: float = 0.0
    axis: str = "lateral"      # "lateral" (across lane, world Y) or "longitudinal" (world X)
    amp: float = 0.18          # sweep amplitude (m)
    freq: float = 0.40         # sweep frequency (Hz)
    phase: float = 0.0
    half_size: tuple = (0.04, 0.09, 0.05)  # box half dims (x, y, z) in world frame
    mass: float = 0.80
    rgba: str = "0.90 0.30 0.20 1"


@dataclass
class TargetSpec:
    """Moving mocap marker for gimbal tracking (no collision)."""
    radius: float = 0.10
    lead: float = 1.05         # metres ahead of robot along track
    sway_amp: float = 0.20
    sway_freq: float = 0.55
    z_base: float = 0.26
    bob_amp: float = 0.05
    bob_freq: float = 0.45
    rgba: tuple = (0.98, 0.45, 0.10, 1.0)


@dataclass
class PhysSceneV2Cfg:
    sid: int
    key: str
    title: str
    L: float
    R: float
    width: float
    v_nom: float
    segments: dict[str, list[PhysSeg]]
    movers: list[MoverSpec] = field(default_factory=list)
    target: TargetSpec = field(default_factory=TargetSpec)
    n_distractors: int = 0
    robot_half_w_m: float = ROBOT_HALF_W_M
    difficulty_note: str = ""
    # --- open-field / official-battlefield options (all default OFF: legacy scenes unchanged) ---
    track_kind: str = "stadium"          # "stadium" | "rect"
    rect_x0: float = -6.0
    rect_x1: float = 6.0
    rect_y0: float = 0.0
    walls: bool = True                   # emit the stadium outer walls
    field_obstacles: list[dict] = field(default_factory=list)
    fence: tuple[float, float, float] | None = None   # (len_x, wid_y, height) boundary
    terminate_on_contact: bool = False   # HARD RULE: touching any obstacle fails the episode
    paint_task_line: bool = True         # visible, non-colliding floor guide line (rect tracks)
    rmuc_field: bool = False             # use the composed RMUC-2025 battlefield (rmuc_field.py)


# ────────────────────────────── layout helpers ──────────────────────────────
def _pillars(u0: float, u1: float, lat_abs: float, rad: float, n: int):
    return [
        (round(u0 + (i + 0.5) * (u1 - u0) / n, 4), (lat_abs if i % 2 == 0 else -lat_abs), rad)
        for i in range(n)
    ]


def _staggered(gate_us: list[float], lat_main: float = 0.11, lat_wing: float = 0.27,
               rad_main: float = 0.05, rad_wing: float = 0.04, start_sign: float = 1.0):
    out = []
    for i, u in enumerate(gate_us):
        sgn = start_sign if i % 2 == 0 else -start_sign
        out.append((round(u, 4), round(sgn * lat_main, 4), rad_main))
        out.append((round(u + 0.07, 4), round(sgn * lat_wing, 4), rad_wing))
    return out


def _hfield_elev(nrow: int, ncol: int, amp: float, seed: int,
                 waves: tuple = ((1.0, 0.8, 0.7, 0.0), (0.5, 1.3, 1.1, 0.0),
                                 (0.25, 1.8, 1.6, 0.0))):
    """Smooth rolling-hill elevation in [0, 1], edge-tapered to 0 (no catching step).

    `waves` = (weight, cycles_across, cycles_along, phase). Physical height = amp * elev.
    Frequencies are kept low so local slopes stay gentle enough for the 5.75 cm wheels.
    """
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
    # Taper a ~18% border to zero so the patch meets the flat floor smoothly.
    bx = np.clip(np.minimum(x, 1.0 - x) / 0.18, 0.0, 1.0)
    by = np.clip(np.minimum(y, 1.0 - y) / 0.18, 0.0, 1.0)
    taper = np.outer(by, bx)
    taper = taper * taper * (3.0 - 2.0 * taper)  # smoothstep
    e *= taper
    if e.max() > 1e-9:
        e /= e.max()
    return e.astype(np.float32)


# ────────────────────────────── new-kind emitters ──────────────────────────────
def _pose(track: StadiumTrack, side: str, u: float, d: float):
    x, y = track.uv_to_xy(side, u, d)
    yaw = 0.0 if side == "bottom" else math.pi
    return x, y, yaw


def _emit_v2_segment(track, side, seg, prefix, idx):
    """Return (geom_lines, body_lines, hfield_specs) for one segment.

    Legacy kinds delegate to phys_terrain; new kinds are emitted here.
    hfield_specs = list of (asset_name, nrow, ncol, size4, elev_array).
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
        # size = (radius_x, radius_y, elevation_scale, base_depth). Min elev 0 -> on floor.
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
        for i in range(n):  # ascending solid steps
            h = (i + 1) * rise
            box(f"{base}_up{i}", u + 0.5 * tread, 0.0, 0.5 * h, 0.5 * tread, w_half * 0.96,
                0.5 * h, rgba)
            u += tread
        box(f"{base}_plat", u + 0.5 * plat, 0.0, 0.5 * H, 0.5 * plat, w_half * 0.96, 0.5 * H,
            "0.55 0.55 0.60 1")
        u += plat
        for i in range(n):  # descending solid steps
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
        # Dark trench bottom at floor level so the gap reads visually; wheels can touch it.
        box(f"{base}_bottom", umid, 0.0, 0.0005, 0.5 * gap, w_half * 0.96, 0.0005,
            "0.16 0.17 0.20 1", friction="0.9 0.005 0.0001")

    elif k == "gravel":
        mu = float(p.get("mu", 0.35))
        n_peb = int(p.get("n_pebbles", 10))
        pr = float(p.get("pebble_r", 0.007))
        seed = int(p.get("seed", 0))
        # Low-friction base slab (thin, like ice but medium-low mu).
        box(f"{base}_base", 0.5 * (seg.u0 + seg.u1), 0.0, -0.0032, 0.5 * ln, w_half * 0.96,
            0.0040, "0.60 0.56 0.50 0.95", friction=f"{mu:.3f} 0.002 0.0001")
        rng = np.random.default_rng(seed)
        for i in range(n_peb):
            up = seg.u0 + rng.uniform(0.05, ln - 0.05)
            dp = rng.uniform(-w_half * 0.8, w_half * 0.8)
            r = pr * rng.uniform(0.7, 1.3)
            x, y, _ = _pose(track, side, up, dp)
            cz = 0.0008 + 0.4 * r  # half-sunk into the slab -> stable, no floating
            geoms.append(
                f'    <geom name="{base}_peb{i}" type="sphere" pos="{x:.5f} {y:.5f} {cz:.5f}" '
                f'size="{r:.5f}" contype="1" conaffinity="1" '
                f'friction="{mu:.3f} 0.002 0.0001" rgba="0.47 0.44 0.40 1"/>'
            )

    return geoms, bodies, hfields


def _emit_mover(track, mi, mv: MoverSpec, prefix):
    """Moving obstacle body + slide joint + position actuator. Returns (body_xml, act_xml, name).

    The box is lifted 3 mm off the floor and driven by a stiff servo (kp 400, damping 2.0).
    WHY: with the box resting on the floor it had ~7.9 N of Coulomb friction against a
    kp=120 position servo, i.e. a ~6.5 cm deadband plus stick-slip, and it lagged the
    commanded sinusoid by ~12.5 deg. Measured with probe_root_causes.py: lifting it and
    stiffening the servo makes the motion exactly the commanded sinusoid, so an obstacle
    predictor can rely on it.
    """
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


# ────────────────────────────── model builder ──────────────────────────────
def build_scene_v2_model(cfg: PhysSceneV2Cfg, attach_robot: bool = True, spawn_s: float = 0.10):
    """Compile a v2 scene (optionally with the S1 robot attached).

    Returns (model, data, track, meta). meta carries mover/target handles, hfield
    info and (when attached) the mecanum driver + camera/gimbal ids.
    """
    track = (RectTrack(cfg.rect_x0, cfg.rect_x1, cfg.rect_y0, cfg.width)
             if cfg.track_kind == "rect" else StadiumTrack(cfg.L, cfg.R, cfg.width))
    world_geoms: list[str] = []
    dyn_bodies: list[str] = []
    hfield_specs: list = []
    mover_acts: list[str] = []
    extra_assets: list[str] = []
    extra_lights: list[str] = []
    floor_xml = ('    <geom name="floor" type="plane" size="25 25 0.1" contype="1" conaffinity="1"\n'
                 '          friction="1.0 0.005 0.0001" rgba="0.22 0.25 0.29 1"/>')

    if cfg.rmuc_field:
        # Official RMUC-2025 battlefield: geometry, contact parameters, ground texture and
        # lights all come from the rebuild composer (see rmuc_field.py). The old hand-placed
        # boxes / fence / painted task line are NOT emitted in this mode.
        from rmuc_field import floor_attrs, load_parts
        parts = load_parts()
        fspec = parts["spec"]["field"]
        extra_assets = list(parts["assets"])
        extra_lights = list(parts["lights"])
        world_geoms.extend(parts["geoms"])
        dyn_bodies.extend(parts["bodies"])
        hx = float(fspec["len_x"]) / 2.0
        hy = float(fspec["wid_y"]) / 2.0
        fr = fspec.get("floor_rgba", [0.74, 0.77, 0.80, 1.0])
        mat = (' material="rmuc_floor_mat"'
               if any("rmuc_floor_mat" in a for a in extra_assets) else "")
        floor_xml = (f'    <geom name="floor" type="plane" size="{hx:.4f} {hy:.4f} 0.1" '
                     f'{floor_attrs()}\n          rgba="{fr[0]} {fr[1]} {fr[2]} {fr[3]}"{mat}/>')

    if cfg.walls and not cfg.rmuc_field:
        world_geoms.extend(emit_outer_walls_xml(track, ""))
    for ob in ([] if cfg.rmuc_field else cfg.field_obstacles):
        ox, oy, oz = ob["pos"]
        sx, sy, sz = ob["size"]
        world_geoms.append(
            f'    <geom name="wall_{ob["name"]}" type="box" pos="{ox:.4f} {oy:.4f} {oz:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" contype="1" conaffinity="1" '
            f'friction="{ob.get("friction", 0.6)} 0.005 0.0001" rgba="{ob.get("rgba", "0.35 0.37 0.40 1")}"/>'
        )
    if cfg.fence is not None and not cfg.rmuc_field:
        fl, fw, fh = cfg.fence
        t = 0.05
        for nm, px, py, sx, sy in (
            ("fence_px", fl / 2 + t, 0.0, t, fw / 2 + 2 * t),
            ("fence_nx", -fl / 2 - t, 0.0, t, fw / 2 + 2 * t),
            ("fence_py", 0.0, fw / 2 + t, fl / 2 + 2 * t, t),
            ("fence_ny", 0.0, -fw / 2 - t, fl / 2 + 2 * t, t),
        ):
            world_geoms.append(
                f'    <geom name="wall_{nm}" type="box" pos="{px:.4f} {py:.4f} {fh / 2:.4f}" '
                f'size="{sx:.4f} {sy:.4f} {fh / 2:.4f}" contype="1" conaffinity="1" '
                f'friction="0.6 0.005 0.0001" rgba="0.10 0.10 0.11 1"/>'
            )
    if cfg.track_kind == "rect" and cfg.paint_task_line and not cfg.rmuc_field:
        # Painted guide line on the floor (like the coloured markings of the official field).
        # Non-colliding, but VISIBLE to the onboard camera - this is what makes "follow the
        # line" learnable from pixels instead of needing a privileged lateral offset.
        world_geoms.append(
            f'    <geom name="floor_taskline" type="box" '
            f'pos="{0.5 * (cfg.rect_x0 + cfg.rect_x1):.4f} {cfg.rect_y0:.4f} 0.0015" '
            f'size="{0.5 * (cfg.rect_x1 - cfg.rect_x0):.4f} 0.025 0.001" '
            f'contype="0" conaffinity="0" rgba="0.95 0.80 0.10 1"/>'
        )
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

    asset_xml = ""
    asset_lines = list(extra_assets)
    if hfield_specs:
        hf_lines = []
        for aname, nrow, ncol, size, _elev in hfield_specs:
            hf_lines.append(
                f'    <hfield name="{aname}" nrow="{nrow}" ncol="{ncol}" '
                f'size="{size[0]:.5f} {size[1]:.5f} {size[2]:.5f} {size[3]:.5f}"/>'
            )
        asset_lines = hf_lines + asset_lines
    if asset_lines:
        asset_xml = "  <asset>\n" + "\n".join(asset_lines) + "\n  </asset>"

    t = cfg.target
    base_xml = f"""
<mujoco model="{cfg.key}_v2">
  <compiler angle="radian"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
{asset_xml}
  <worldbody>
    <light pos="0 0 8" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
{chr(10).join(extra_lights)}
{floor_xml}
{chr(10).join(world_geoms)}
{chr(10).join(dyn_bodies)}
    <body name="target_marker" mocap="true" pos="0 0 {t.z_base:.3f}">
      <geom name="target_geom" type="sphere" size="{t.radius:.3f}" contype="0" conaffinity="0"
            rgba="{t.rgba[0]} {t.rgba[1]} {t.rgba[2]} {t.rgba[3]}"/>
    </body>
  </worldbody>
  <actuator>
{chr(10).join(mover_acts)}
  </actuator>
</mujoco>
"""
    spec = mujoco.MjSpec.from_string(base_xml)
    wheel_geom_r: float | None = None
    wheel_belief_r: float | None = None
    if attach_robot:
        robot_tpl = mujoco.MjSpec.from_file(str(S1_V5_XML))
        # Optional sim2real wheel-radius override, DEFAULT OFF so every historical number
        # stays reproducible. ROBOMASTER_WHEEL_RADIUS sets the wheel COLLISION radius;
        # ROBOMASTER_WHEEL_BELIEF_RADIUS sets the radius the mecanum driver uses for its
        # inverse kinematics and roller traction. Setting only the geometry reproduces
        # "a real 100 mm wheel driven by a controller that still believes 115 mm", which
        # is exactly the deployment case. The ride height follows the geometry (a smaller
        # wheel sits the chassis ~7.5 mm lower), which is physically what a 100 mm wheel does.
        _geo = os.environ.get("ROBOMASTER_WHEEL_RADIUS")
        if _geo:
            wheel_geom_r = float(_geo)
            for _wn in ("wheel_fl_col", "wheel_fr_col", "wheel_rl_col", "wheel_rr_col"):
                _g = robot_tpl.geom(_wn)
                if _g is None:
                    raise RuntimeError(f"wheel geom {_wn} not found in {S1_V5_XML.name}")
                _g.size[0] = wheel_geom_r
        _bel = os.environ.get("ROBOMASTER_WHEEL_BELIEF_RADIUS")
        if _bel:
            wheel_belief_r = float(_bel)
        elif wheel_geom_r is not None:
            wheel_belief_r = wheel_geom_r
        sx, sy = track.uv_to_xy("bottom", spawn_s, 0.0)
        frame = spec.worldbody.add_frame()
        frame.pos = [sx, sy, 0.0]
        spec.attach(robot_tpl, prefix="", frame=frame)
    model = spec.compile()
    if cfg.rmuc_field and attach_robot:
        # RMUC scenes: apply the calibrated stiff contact policy (P_static_C6 from
        # train_runs/rmuc_rebuild/tools/phys_params/contact_params.json) to the robot
        # collision geoms as well. Without this the robot keeps MuJoCo's default soft
        # contact (solref 0.02 / solimp d_w 0.9), which blends with the field's stiff
        # params and lets a 0.5 m/s impact sink ~2.4 mm into walls - above the 1 mm
        # penetration budget. Friction / condim / priority are left untouched so the
        # mecanum traction model is unchanged.
        for _gid in range(model.ngeom):
            model.geom_solref[_gid] = (0.004, 1.0)
            model.geom_solimp[_gid] = (0.95, 0.99, 0.001, 0.5, 2.0)
            model.geom_margin[_gid] = 0.0
    data = mujoco.MjData(model)

    # Fill heightfield elevation buffers (proven runtime approach; no external files).
    for aname, nrow, ncol, _size, elev in hfield_specs:
        hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, aname)
        if hid < 0:
            raise RuntimeError(f"hfield asset {aname} missing after compile")
        adr = int(model.hfield_adr[hid])
        n = int(model.hfield_nrow[hid]) * int(model.hfield_ncol[hid])
        model.hfield_data[adr:adr + n] = elev.ravel()

    meta: dict = {
        "hfield_specs": hfield_specs,
        "mover_names": [f"mover_{i}" for i in range(len(cfg.movers))],
        "mover_specs": list(cfg.movers),
        "target_spec": cfg.target,
        "tgt_mid": int(model.body_mocapid[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_marker")]),
        "tgt_gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom"),
        "floor_gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
    }
    meta["mover_aids"] = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"mover_{i}_a")
        for i in range(len(cfg.movers))
    ]
    if cfg.track_kind == "rect" and not cfg.rmuc_field:
        # Official-field floor: light 地胶 instead of the dark legacy lab floor, so the
        # onboard camera sees a plausible battlefield instead of a black void.
        fg = meta["floor_gid"]
        if fg >= 0:
            model.geom_rgba[fg, :3] = (0.74, 0.77, 0.80)
    if attach_robot:
        _params = (MecanumParams() if wheel_belief_r is None
                   else MecanumParams(wheel_radius_m=wheel_belief_r))
        meta["driver"] = MecanumMuJoCoDriver(model, prefix="", params=_params)
        meta["wheel_radius_geom_m"] = (WHEEL_RADIUS_M if wheel_geom_r is None else wheel_geom_r)
        meta["wheel_radius_belief_m"] = float(_params.wheel_radius_m)
        meta["cam_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "onboard")
        # The robot root freejoint qpos address is NOT necessarily 0: mover slide
        # joints (and any other worldbody joints) precede it. Resolve by name.
        root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        meta["root_qadr"] = int(model.jnt_qposadr[root_jid])
        meta["root_vadr"] = int(model.jnt_dofadr[root_jid])
        for jn in ("gimbal_yaw", "gimbal_pitch"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            meta[f"{jn}_qadr"] = int(model.jnt_qposadr[jid])
            meta[f"{jn}_vadr"] = int(model.jnt_dofadr[jid])
        meta["gyaw_aid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gyaw")
        meta["gpitch_aid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gpitch")
        # Place the robot at the spawn pose in absolute world coords (freejoint qpos
        # overrides the attach-frame offset), so the raw model starts on the track.
        sx, sy, tx, ty = track.point(spawn_s)
        yaw0 = math.atan2(ty, tx)
        qa = meta["root_qadr"]
        data.qpos[qa + 0] = sx
        data.qpos[qa + 1] = sy
        data.qpos[qa + 2] = 0.0731
        data.qpos[qa + 3] = math.cos(0.5 * yaw0)
        data.qpos[qa + 4] = 0.0
        data.qpos[qa + 5] = 0.0
        data.qpos[qa + 6] = math.sin(0.5 * yaw0)
    mujoco.mj_forward(model, data)
    return model, data, track, meta


# ────────────────────────────── runnable lane ──────────────────────────────
def _scale_action(act_norm):
    a = np.clip(act_norm, -1.0, 1.0)
    vx = (float(a[0]) * VX_MAX) if a[0] >= 0.0 else (float(a[0]) * abs(VX_MIN))
    vy = float(a[1]) * VY_LIM
    wz = float(a[2]) * WZ_LIM
    gyaw = float(a[3]) * GYAW_LIM
    gpitch = GPITCH_MIN + 0.5 * (float(a[4]) + 1.0) * (GPITCH_MAX - GPITCH_MIN)
    return vx, vy, wz, gyaw, gpitch


class SceneV2Lane:
    """One v2 scene instance: real-physics S1 + moving obstacles + moving target.

    Mirrors the SinglePhysLane action/obs contract (5-dim action @20 Hz, 23-dim
    teacher obs) so it is a drop-in candidate for the existing trainer.
    """

    def __init__(self, cfg: PhysSceneV2Cfg, seed: int = 0, render_camera: bool = False,
                 action_delay_max: int = 2, randomize_friction: bool = True,
                 motor: MotorConfig | None = None, camera: CameraConfig | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.render_camera = render_camera
        self.action_delay_max = action_delay_max
        self.randomize_friction = randomize_friction
        self.model, self.data, self.track, self.meta = build_scene_v2_model(cfg, attach_robot=True)
        self.driver = self.meta["driver"]
        self.cam_id = self.meta["cam_id"]
        # Optional field-of-view override for sim2real probes: the real S1 camera has a
        # ~120 deg diagonal FOV while the simulation renders a narrower one, so the
        # policy can be evaluated against the wider real field without retraining.
        # Set ROBOMASTER_FOVY_OVERRIDE (degrees, vertical) to change it.
        _fovy_override = os.environ.get("ROBOMASTER_FOVY_OVERRIDE")
        if _fovy_override:
            self.model.cam_fovy[self.cam_id] = float(_fovy_override)
        self.root_qadr = self.meta["root_qadr"]
        self.root_vadr = self.meta["root_vadr"]
        self.gyaw_qadr = self.meta["gimbal_yaw_qadr"]
        self.gpitch_qadr = self.meta["gimbal_pitch_qadr"]
        self.gyaw_aid = self.meta["gyaw_aid"]
        self.gpitch_aid = self.meta["gpitch_aid"]
        self.gyaw_vadr = self.meta["gimbal_yaw_vadr"]
        self.gpitch_vadr = self.meta["gimbal_pitch_vadr"]
        self.gyro_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        # Optional realistic drive / camera (WS1/WS3); default None = clean behaviour.
        self.driver.motor_model = MotorModel(motor, seed=seed) if (motor and motor.enable) else None
        self.camera_model = CameraModel(camera, seed=seed) if (camera and camera.enable) else None
        # Optional low-level chassis self-correction layers. OFF by default so that every
        # number reported before this change stays reproducible; enable with
        # ROBOMASTER_CHASSIS_GUARD=1 / ROBOMASTER_HEADING_HOLD=1.
        self.chassis_guard = ChassisGuard(ChassisGuardCfg()) if _env_flag("ROBOMASTER_CHASSIS_GUARD") else None
        self.heading_hold = HeadingHold(HeadingHoldCfg()) if _env_flag("ROBOMASTER_HEADING_HOLD") else None
        self._diag: dict = {}
        self._diag_last: dict | None = None
        self.last_cg: dict = {}
        self.last_hh: dict = {}
        self.tgt_mid = self.meta["tgt_mid"]
        self.tgt_gid = self.meta["tgt_gid"]
        self.floor_gid = self.meta["floor_gid"]
        self.base_floor_mu = float(self.model.geom_friction[self.floor_gid, 0])
        # Collision metric parity with v1 SinglePhysLane (integration fix, round 2):
        # wall/pillar/narrow/start_gate geoms + dynamic mover boxes count as obstacles.
        self._wall_gids = set()
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith(("wall_", "bottom_", "top_")) and (
                "pillars" in gname or "narrow" in gname or "wall_" in gname
                or "start_gate" in gname
            ):
                self._wall_gids.add(gid)
            elif "mover_" in gname and gname.endswith("_g"):
                self._wall_gids.add(gid)
        self._chassis_gids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("base_col", "bumper_front_col", "bumper_rear_col", "turret_col")
        }
        self.mover_aids = self.meta["mover_aids"]
        self.mover_specs = self.meta["mover_specs"]
        self.tspec = self.meta["target_spec"]
        self._renderer = (mujoco.Renderer(self.model, height=CAM_H, width=CAM_W)
                          if render_camera else None)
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
        self.target_phase = 0.0
        self.target_rgb = np.array(self.tspec.rgba[:3], dtype=np.float32)
        self.reset()

    # ---- dynamic elements ----
    def _set_movers(self):
        for aid, mv in zip(self.mover_aids, self.mover_specs, strict=True):
            ref = mv.amp * math.sin(2 * math.pi * mv.freq * self.t_sim + mv.phase)
            self.data.ctrl[aid] = ref

    def _update_target(self):
        s_now, _ = self.track.project(
            float(self.data.xpos[self.driver.base_body_id, 0]),
            float(self.data.xpos[self.driver.base_body_id, 1]))
        if getattr(self.track, "closed", True):
            s_tgt = (s_now + self.tspec.lead) % self.track.P
        else:
            s_tgt = min(s_now + self.tspec.lead, self.track.P)
        tx, ty, nx_t, ny_t = self.track.point(s_tgt)
        lat = self.tspec.sway_amp * math.sin(
            2 * math.pi * self.tspec.sway_freq * self.t_sim + self.target_phase)
        px = tx - ny_t * lat
        py = ty + nx_t * lat
        pz = self.tspec.z_base + self.tspec.bob_amp * math.sin(
            2 * math.pi * self.tspec.bob_freq * self.t_sim + 0.5 * self.target_phase)
        self.data.mocap_pos[self.tgt_mid] = [px, py, pz]
        return np.array([px, py, pz], dtype=np.float64)

    def reset(self, spawn_s: float | None = None):
        mujoco.mj_resetData(self.model, self.data)
        if self.randomize_friction:
            self.model.geom_friction[self.floor_gid, 0] = (
                self.base_floor_mu * float(self.rng.uniform(0.75, 1.25)))
        self.target_rgb = self.rng.uniform(0.15, 0.98, size=3).astype(np.float32)
        mx = float(self.target_rgb.max())
        if mx > 1e-6:
            self.target_rgb = self.target_rgb / mx * float(self.rng.uniform(0.78, 1.0))
        self.model.geom_rgba[self.tgt_gid, :3] = self.target_rgb
        self.target_phase = float(self.rng.uniform(0.0, 2 * math.pi))
        s0 = float(self.rng.uniform(0.04, 0.30)) if spawn_s is None else float(spawn_s)
        d0 = float(self.rng.uniform(-0.06, 0.06))
        x0, y0, tx, ty = self.track.point(s0)
        yaw0 = math.atan2(ty, tx) + float(self.rng.uniform(-0.10, 0.10))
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
        self._delay_idx = 0
        self._cur_lag = (int(self.rng.integers(0, self.action_delay_max + 1))
                         if self.action_delay_max > 0 else 0)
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
        if self.chassis_guard is not None:
            self.chassis_guard.reset()
        if self.heading_hold is not None:
            self.heading_hold.reset()
        self._diag = {}
        self._diag_last = None
        self.last_cg = {}
        self.last_hh = {}
        self._set_movers()
        self._update_target()
        mujoco.mj_forward(self.model, self.data)
        return self.teacher_obs()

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

    def teacher_obs(self):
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
        if _env_flag("ROBOMASTER_TEACHER_OBST"):
            # Privileged obstacle channels for the TEACHER only (never for the student):
            # relative position + velocity of up to 4 moving props in the body frame.
            # This is what lets a teacher learn to TIME a gap instead of bumping into it.
            for mi, (bid, vadr) in enumerate(self._mover_state()[:4]):
                rel_w = np.array([
                    float(self.data.xpos[bid, 0]) - st["x"],
                    float(self.data.xpos[bid, 1]) - st["y"],
                    0.0])
                rel_b2 = rot_b.T @ rel_w
                vel_w = np.zeros(3)
                vel_w[1 if self.mover_specs[mi].axis == "lateral" else 0] = float(self.data.qvel[vadr])
                vel_b2 = rot_b.T @ vel_w
                obs += [float(rel_b2[0]) / 2.0, float(rel_b2[1]) / 2.0,
                        float(vel_b2[0]) / 1.0, float(vel_b2[1]) / 1.0]
            while len(obs) < TEACHER_OBS_DIM + 16:
                obs.append(0.0)
        return np.array(obs, dtype=np.float32)

    def _mover_state(self):
        """Cached [(body_id, dof_adr)] of the moving props."""
        cache = getattr(self, "_mover_cache", None)
        if cache is None:
            cache = []
            for n in self.meta.get("mover_names", []):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_j")
                if bid >= 0 and jid >= 0:
                    cache.append((bid, int(self.model.jnt_dofadr[jid])))
            self._mover_cache = cache
        return cache

    def proprio_obs(self):
        """Strictly S1-measurable observation vector (zero privileged ground truth).

        Layout mirrors phys_rl_env.SinglePhysLane.proprio_obs exactly (12-dim):
        gyaw/GYAW_LIM, gpitch normalized, gyaw_v/3, gpitch_v/3, gyro3/2 (with noise),
        roll/0.5, pitch/0.5, prev_act[0:3].
        """
        st = self.driver.body_state(self.data)
        gyaw = float(self.data.qpos[self.gyaw_qadr])
        gpitch = float(self.data.qpos[self.gpitch_qadr])
        gyaw_v = float(self.data.qvel[self.gyaw_vadr])
        gpitch_v = float(self.data.qvel[self.gpitch_vadr])
        gyro_adr = int(self.model.sensor_adr[self.gyro_sid])
        gyro = self.data.sensordata[gyro_adr:gyro_adr + 3]
        gyro_noise = self.rng.normal(0.0, 0.02, size=3)
        obs = [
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
        ]
        if _env_flag("ROBOMASTER_PROPRIO_EXT"):
            # Wheel odometry (deployable: the real S1 has wheel encoders). The v9 checkpoint
            # does not have these two channels, which is exactly why it cannot see that it is
            # drifting sideways.
            odo_noise = self.rng.normal(0.0, 0.01, size=2)
            obs = obs + [
                float(st["vbx"] + odo_noise[0]) / 0.5,
                float(st["vby"] + odo_noise[1]) / 0.4,
            ]
        return np.array(obs, dtype=np.float32)

    def render_rgb(self):
        if self._renderer is None:
            raise RuntimeError("Renderer disabled (pass render_camera=True).")
        self._renderer.update_scene(self.data, camera=self.cam_id)
        rgb = self._renderer.render().copy()
        if self.camera_model is not None:
            rgb = self.camera_model.apply(rgb)
        return rgb

    @staticmethod
    def _wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def step(self, action_norm):
        a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
        self._delay_idx = (self._delay_idx + 1) % len(self._delay_buf)
        self._delay_buf[self._delay_idx] = a
        r_idx = (self._delay_idx - self._cur_lag) % len(self._delay_buf)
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
        # ---- low-level chassis self-correction (off unless the env flags are set) ----
        if self.chassis_guard is not None or self.heading_hold is not None:
            st_b = self.driver.body_state(self.data)
            cmd = (float(vx), float(vy), float(wz))
            if self.heading_hold is not None:
                cmd, self.last_hh = self.heading_hold.correct(
                    cmd, st_b["x"], st_b["y"], st_b["yaw"], self.track)
            if self.chassis_guard is not None:
                cmd, self.last_cg = self.chassis_guard.correct(
                    cmd, (st_b["vbx"], st_b["vby"], st_b["wbz"]), self._diag_last, CONTROL_DT)
            vx = max(VX_MIN, min(VX_MAX, cmd[0]))
            vy = max(-VY_LIM, min(VY_LIM, cmd[1]))
            wz = max(-WZ_LIM, min(WZ_LIM, cmd[2]))
        hit_wall = False
        mu_acc = 0.0
        mu_cnt = 0
        for _ in range(DECIMATION):
            info_c = self.driver.apply(self.data, vx, vy, wz, diag=self._diag)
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
        self._diag_last = self._diag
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
        # Heading reward parity with the fixed v1 trainer: wide gaussian + cosine so the
        # gradient never vanishes at large error (old narrow gaussian caused "drive fast,
        # ignore heading").
        r_track = 1.5 * math.exp(-(comp_err / 0.5) ** 2) + 1.0 * math.cos(comp_err)
        r_center = -0.35 * (abs(d_now) / max(0.5 * self.track.width, 0.1)) ** 2
        r_smooth = -0.05 * float(np.sum(np.square(a - self.prev_act)))
        r_wall = -1.5 if hit_wall else 0.0
        tipped = abs(st["roll"]) > math.radians(38.0) or abs(st["pitch"]) > math.radians(38.0)
        nonfinite = not all(math.isfinite(v) for v in st.values())
        r_tip = -8.0 if (tipped or nonfinite) else 0.0
        reward = float(r_prog + r_track + r_center + r_smooth + r_wall + r_tip)
        # HARD RULE (official-field scenes): touching any obstacle ends the episode as a
        # failure. There is no "scrape along the wall" option any more.
        failed = bool(self.cfg.terminate_on_contact and hit_wall)
        if failed:
            reward -= 10.0
        self.prev_act = a.copy()
        self.step_count += 1
        done = tipped or nonfinite or failed or (self.step_count >= 400)
        info = {"progress_m": self.total_progress, "comp_err_deg": math.degrees(comp_err),
                "hit_wall": hit_wall, "failed": failed,
                "fail_reason": ("contact" if failed else ("tipped" if tipped else "")),
                "tipped": tipped, "mu": self.last_mu, "vbx": st["vbx"], "vby": st["vby"]}
        return self.teacher_obs(), reward, done, info

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class SceneV2VecEnv:
    """Synchronous batch of N independent v2 scene lanes (interface == PhysTrackVecEnv).

    Drop-in for the existing trainer on the complex v2 terrain: reset/step/close return
    the same shapes as PhysTrackVecEnv (teacher obs N x 23). Also exposes a batched
    proprio_obs() (N x 12) for student/distillation policies that only see S1-measurable
    signals, plus per-lane access via self.lanes.
    """

    def __init__(self, scene_id: int = 1, num_envs: int = 16, seed: int = 2026,
                 render_camera: bool = False, action_delay_max: int = 2,
                 motor: MotorConfig | None = None, camera: CameraConfig | None = None):
        self.cfg = get_scene_v2(scene_id)
        self.num_envs = int(num_envs)
        self.obs_dim = TEACHER_OBS_DIM
        self.proprio_dim = PROPRIO_DIM
        self.action_dim = ACTION_DIM
        self.lanes = [
            SceneV2Lane(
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

    def proprio_obs(self) -> np.ndarray:
        return np.stack([ln.proprio_obs() for ln in self.lanes], axis=0)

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


# ────────────────────────────── scene catalogue ──────────────────────────────
def build_phys_scenes_v2() -> list[PhysSceneV2Cfg]:
    scenes: list[PhysSceneV2Cfg] = []

    # V2-S1: rolling heightfield hills + gentle ramp + gravel + light pillars + 1 mover.
    scenes.append(PhysSceneV2Cfg(
        sid=1, key="phys_v2_s1_rolling_hills",
        title="V2 S1: heightfield hills, 7deg ramp, gravel, 2 pillars, 1 sweeping mover",
        L=2.6, R=0.72, width=0.80, v_nom=0.42, n_distractors=1,
        segments={
            "bottom": [
                PhysSeg("hfield", 0.20, 1.05, {"amp": 0.018, "seed": 11}),
                PhysSeg("ramp_up", 1.25, 1.90, {"H": 0.08}),
                PhysSeg("ramp_down", 1.90, 2.55, {"H": 0.08}),
            ],
            "top": [
                PhysSeg("gravel", 0.20, 0.75, {"mu": 0.35, "n_pebbles": 8, "seed": 12}),
                PhysSeg("pillars", 1.30, 2.10, {"pillars": _pillars(1.30, 2.10, 0.26, 0.045, 2)}),
                PhysSeg("ice", 2.25, 2.55, {}),
            ],
        },
        movers=[MoverSpec("top", 1.02, axis="lateral", amp=0.20, freq=0.35, phase=0.0)],
        difficulty_note="v2-d1 intro to heightfield + gravel + one moving obstacle",
    ))

    # V2-S2: climbable step terrace + ice + narrow bridge + raised platform + 1 mover.
    scenes.append(PhysSceneV2Cfg(
        sid=2, key="phys_v2_s2_step_terrace",
        title="V2 S2: 1.2cm step terrace, ice, 46cm bridge, raised platform, 1 mover",
        L=2.7, R=0.72, width=0.78, v_nom=0.42, n_distractors=2,
        segments={
            "bottom": [
                PhysSeg("stairs", 0.25, 0.90, {"n": 3, "rise": 0.012, "tread": 0.07, "plat": 0.14}),
                PhysSeg("ice", 1.10, 1.60, {}),
                PhysSeg("narrow", 1.80, 2.40, {"width": 0.46}),
            ],
            "top": [
                PhysSeg("ramp_up", 0.20, 0.85, {"H": 0.09}),
                PhysSeg("platform", 0.85, 1.20, {"H": 0.09}),
                PhysSeg("ramp_down", 1.20, 1.85, {"H": 0.09}),
                PhysSeg("gravel", 2.05, 2.55, {"mu": 0.38, "n_pebbles": 8, "seed": 22}),
            ],
        },
        movers=[MoverSpec("top", 1.95, axis="lateral", amp=0.18, freq=0.45, phase=0.7)],
        difficulty_note="v2-d2 low step terrace + bridge + moving obstacle",
    ))

    # V2-S3: real trench gap + curved arch + gravel + staggered pillars + 2 movers.
    scenes.append(PhysSceneV2Cfg(
        sid=3, key="phys_v2_s3_trench_crossing",
        title="V2 S3: 12cm trench gap, curved arch, gravel, 3-pillar stagger, 2 movers",
        L=2.8, R=0.74, width=0.78, v_nom=0.44, n_distractors=3,
        segments={
            "bottom": [
                PhysSeg("trench", 0.30, 1.00, {"gap": 0.12, "lip": 0.015}),
                PhysSeg("curved_ramp", 1.20, 1.90, {"H": 0.035, "n_slices": 10}),
                PhysSeg("gravel", 2.10, 2.70, {"mu": 0.32, "n_pebbles": 12, "seed": 32}),
            ],
            "top": [
                PhysSeg("pillars", 0.25, 1.15,
                        {"pillars": _staggered([0.45, 0.85], start_sign=1.0)}),
                PhysSeg("ice", 1.35, 1.95, {}),
                PhysSeg("narrow", 2.15, 2.70, {"width": 0.44}),
            ],
        },
        movers=[
            MoverSpec("bottom", 1.10, axis="lateral", amp=0.18, freq=0.40, phase=0.0),
            MoverSpec("top", 2.05, axis="lateral", amp=0.16, freq=0.50, phase=1.4),
        ],
        difficulty_note="v2-d3 trench bridging + traction recovery + 2 moving obstacles",
    ))

    # V2-S4: long gravel + rough + dense staggered pillars + 2 movers + narrow bridge.
    scenes.append(PhysSceneV2Cfg(
        sid=4, key="phys_v2_s4_gravel_gauntlet",
        title="V2 S4: long gravel, rough cobbles, 4-pillar stagger x2, 2 movers, 42cm bridge",
        L=2.8, R=0.74, width=0.76, v_nom=0.42, n_distractors=3,
        segments={
            "bottom": [
                PhysSeg("gravel", 0.20, 0.90, {"mu": 0.30, "n_pebbles": 14, "seed": 42}),
                PhysSeg("pillars", 1.10, 2.00,
                        {"pillars": _staggered([1.30, 1.75], start_sign=1.0)}),
                PhysSeg("narrow", 2.20, 2.70, {"width": 0.42}),
            ],
            "top": [
                PhysSeg("rough", 0.20, 0.75, {"A": 0.012, "n_rows": 6}),
                PhysSeg("ice", 0.95, 1.50, {}),
                PhysSeg("pillars", 1.70, 2.50,
                        {"pillars": _staggered([1.90, 2.30], start_sign=-1.0)}),
            ],
        },
        movers=[
            MoverSpec("bottom", 1.00, axis="lateral", amp=0.18, freq=0.42, phase=0.3),
            MoverSpec("top", 1.60, axis="lateral", amp=0.16, freq=0.55, phase=2.0),
        ],
        difficulty_note="v2-d4 low-traction gauntlet + dense pillars + 2 moving obstacles",
    ))

    # V2-S5: mixed alpine — heightfield + stairs + trench + ice + pillars + 2 movers.
    scenes.append(PhysSceneV2Cfg(
        sid=5, key="phys_v2_s5_mixed_alpine",
        title="V2 S5: heightfield + step terrace + trench + ice + 4 pillars + 2 movers",
        L=3.0, R=0.76, width=0.76, v_nom=0.44, n_distractors=4,
        segments={
            "bottom": [
                PhysSeg("hfield", 0.20, 0.95, {"amp": 0.020, "seed": 51}),
                PhysSeg("stairs", 1.15, 1.80, {"n": 3, "rise": 0.012, "tread": 0.07, "plat": 0.14}),
                PhysSeg("trench", 2.00, 2.60, {"gap": 0.12, "lip": 0.015}),
            ],
            "top": [
                PhysSeg("gravel", 0.20, 0.80, {"mu": 0.34, "n_pebbles": 10, "seed": 52}),
                PhysSeg("ice", 1.00, 1.55, {}),
                PhysSeg("pillars", 1.75, 2.55, {"pillars": _pillars(1.75, 2.55, 0.25, 0.045, 4)}),
                PhysSeg("narrow", 2.70, 2.95, {"width": 0.44}),
            ],
        },
        movers=[
            MoverSpec("bottom", 1.90, axis="lateral", amp=0.16, freq=0.45, phase=0.9),
            MoverSpec("top", 1.65, axis="lateral", amp=0.16, freq=0.50, phase=2.4),
        ],
        difficulty_note="v2-d5 all new terrain classes combined + 2 moving obstacles",
    ))

    # V2-S6: dynamic gauntlet — dense pillars + 3 movers (mixed axes) + gravel + bridge.
    scenes.append(PhysSceneV2Cfg(
        sid=6, key="phys_v2_s6_dynamic_gauntlet",
        title="V2 S6: 5-pillar rows x2, 3 lateral movers, gravel, 40cm bridge, ice",
        L=3.2, R=0.82, width=0.72, v_nom=0.46, n_distractors=5,
        segments={
            "bottom": [
                PhysSeg("ice", 0.20, 0.65, {}),
                PhysSeg("pillars", 0.85, 1.75, {"pillars": _pillars(0.85, 1.75, 0.24, 0.044, 5)}),
                PhysSeg("gravel", 1.95, 2.50, {"mu": 0.32, "n_pebbles": 10, "seed": 62}),
                PhysSeg("curved_ramp", 2.70, 3.15, {"H": 0.030, "n_slices": 10}),
            ],
            "top": [
                PhysSeg("narrow", 0.15, 0.60, {"width": 0.40}),
                PhysSeg("rough", 0.80, 1.30, {"A": 0.013, "n_rows": 6}),
                PhysSeg("pillars", 1.50, 2.40, {"pillars": _pillars(1.50, 2.40, 0.24, 0.044, 5)}),
                PhysSeg("ice", 2.60, 3.05, {}),
            ],
        },
        movers=[
            MoverSpec("bottom", 0.75, axis="lateral", amp=0.18, freq=0.45, phase=0.0),
            MoverSpec("bottom", 1.85, axis="lateral", amp=0.16, freq=0.38, phase=1.2),
            MoverSpec("top", 1.40, axis="lateral", amp=0.16, freq=0.55, phase=2.2),
        ],
        difficulty_note="v2-d6 dense pillars + 3 moving obstacles sweeping across the lane",
    ))

    # V2-S7: boss circuit — every new class + dense pillars + 4 movers + bridges.
    scenes.append(PhysSceneV2Cfg(
        sid=7, key="phys_v2_s7_boss_circuit",
        title="V2 S7 boss: heightfield + stairs + trench + gravel + ice + 5 pillars + 4 movers",
        L=3.2, R=0.82, width=0.74, v_nom=0.44, n_distractors=6,
        segments={
            "bottom": [
                PhysSeg("hfield", 0.35, 1.00, {"amp": 0.018, "seed": 71}),
                PhysSeg("stairs", 1.15, 1.75,
                        {"n": 3, "rise": 0.012, "tread": 0.065, "plat": 0.13}),
                PhysSeg("trench", 1.95, 2.50, {"gap": 0.12, "lip": 0.015}),
                PhysSeg("gravel", 2.70, 3.15, {"mu": 0.30, "n_pebbles": 12, "seed": 72}),
            ],
            "top": [
                PhysSeg("narrow", 0.12, 0.55, {"width": 0.40}),
                PhysSeg("ice", 0.75, 1.25, {}),
                PhysSeg("pillars", 1.45, 2.35, {"pillars": _pillars(1.45, 2.35, 0.24, 0.044, 5)}),
                PhysSeg("rough", 2.55, 3.05, {"A": 0.013, "n_rows": 6}),
            ],
        },
        movers=[
            MoverSpec("bottom", 1.07, axis="lateral", amp=0.15, freq=0.45, phase=0.0),
            MoverSpec("bottom", 1.85, axis="lateral", amp=0.16, freq=0.50, phase=1.1),
            MoverSpec("bottom", 2.60, axis="lateral", amp=0.16, freq=0.40, phase=2.3),
            MoverSpec("top", 1.35, axis="lateral", amp=0.16, freq=0.55, phase=0.6),
        ],
        difficulty_note="v2-d7 boss: all terrain classes + 4 moving obstacles + moving target",
    ))
    return scenes


def build_rmuc_scenes() -> list[PhysSceneV2Cfg]:
    """RMUC 2025 official battlefield (composed field, real geometry, HARD contact rule).

    Geometry, contact parameters, ground texture and lights all come from the rebuild
    composer through `rmuc_field.load_parts()` (see `train_runs/rmuc_rebuild/`):
    a SOLID central high-ground platform (8.930 x 7.740 x 0.400 m) with two ramps, both
    trapezoid high grounds, the ground-level road zone with 6 low bumps, the fly ramp,
    bases, outposts, forts, radar bases, dart stations, energy mechanisms, and the
    2.4 m steel fence with red/blue light strips. Official dimensions are taken from the
    RoboMaster 2025 rule manual V2.1.0; every assumption is listed in
    `train_runs/rmuc_rebuild/spec/field_spec_sources.json`.

    NO TUNNEL / NO THROUGH-CORRIDOR (user correction 2026-12-22): the central high ground
    is a solid raised platform, so every task line runs on the GROUND OUTSIDE it - the
    north ground corridor (between the fence and the trapezoid high ground / fly ramp) or
    the south road corridor (through the ground-level road zone with its 6 bumps). No
    line crosses the high ground.

    No artificial walls and no artificial moving props: the task line is a reference line
    on the real field, and `terminate_on_contact=True` means touching any field geometry
    (fence included) fails the episode immediately.
    """
    scenes: list[PhysSceneV2Cfg] = []
    scenes.append(PhysSceneV2Cfg(
        sid=101, key="rmuc_a_north_bypass",
        title="RMUC-2025 官方战场 A：北侧地面绕行线（y=6.95，18 m）",
        L=6.0, R=0.0, width=2.0, v_nom=0.42, segments={}, movers=[],
        track_kind="rect", rect_x0=-6.0, rect_x1=12.0, rect_y0=6.95,
        walls=False, field_obstacles=[], fence=None, terminate_on_contact=True,
        paint_task_line=False, rmuc_field=True,
        difficulty_note="18 m ground line on the north side of the central high ground "
                        "(fence 0.43 m away, fly ramp 0.56 m away); any contact with the "
                        "field = episode failed",
    ))
    scenes.append(PhysSceneV2Cfg(
        sid=102, key="rmuc_b_south_road",
        title="RMUC-2025 官方战场 B：南侧公路区地面线（y=-6.85，11 m，压过 6 处凸起）",
        L=6.0, R=0.0, width=2.0, v_nom=0.42, segments={}, movers=[],
        track_kind="rect", rect_x0=-5.5, rect_x1=5.5, rect_y0=-6.85,
        walls=False, field_obstacles=[], fence=None, terminate_on_contact=True,
        paint_task_line=False, rmuc_field=True,
        difficulty_note="11 m ground line through the ground-level road zone on the south "
                        "side of the central high ground; the robot drives over the 6 "
                        "official 11 mm bumps; any contact with the field = episode failed",
    ))
    scenes.append(PhysSceneV2Cfg(
        sid=103, key="rmuc_c_full_field_north",
        title="RMUC-2025 官方战场 C：全场北线（y=6.95，24 m）",
        L=6.0, R=0.0, width=2.0, v_nom=0.42, segments={}, movers=[],
        track_kind="rect", rect_x0=-12.0, rect_x1=12.0, rect_y0=6.95,
        walls=False, field_obstacles=[], fence=None, terminate_on_contact=True,
        paint_task_line=False, rmuc_field=True,
        difficulty_note="24 m full-field ground line on the north side of the central high "
                        "ground; any contact with the field = episode failed",
    ))
    return scenes


def get_scene_v2(sid: int) -> PhysSceneV2Cfg:
    """Return the scene config for `sid`: 1..7 legacy v2 scenes, 101..103 RMUC field scenes."""
    for s in build_phys_scenes_v2():
        if s.sid == sid:
            return s
    for s in build_rmuc_scenes():
        if s.sid == sid:
            return s
    raise ValueError(f"unknown phys v2 scene id {sid}")


__all__ = [
    "MoverSpec",
    "TargetSpec",
    "PhysSceneV2Cfg",
    "SceneV2Lane",
    "SceneV2VecEnv",
    "build_phys_scenes_v2",
    "build_scene_v2_model",
    "get_scene_v2",
    "PROPRIO_DIM",
    "MotorConfig",
    "CameraConfig",
]
