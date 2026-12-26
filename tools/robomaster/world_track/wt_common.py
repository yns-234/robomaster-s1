"""Common definitions for the world_track scene harness (RoboMaster S1 v4, 20 parallel lanes).

Independent scene-test harness: does NOT modify assets/robomaster/robomaster_s1_v4_cad.xml or any
existing task.  The v4 XML is text-derived at runtime into 20 prefixed copies, each gaining three
extra kinematic-carrier joints (base_z slide, base_pitch hinge, base_roll hinge) so that the robot
follows the terrain height field (v4 has no wheel-ground contact physics; see report notes).
"""
from __future__ import annotations

import colorsys
import math
import pathlib
from dataclasses import dataclass, field

import mujoco
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
S1_XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v4_cad.xml"
MESH_DIR = REPO_ROOT / "assets" / "robomaster" / "meshes_v4"
EXPORTS_ROOT = REPO_ROOT.parent.parent / "exports"

# Same camera mount as tasks/robomaster/common/constants.py (duplicated here to avoid mjlab import)
CAM_POS = (0.068, 0.0, 0.050)
CAM_PITCH_DOWN_DEG = 10.0


def camera_quat_pitch_down(pitch_down_deg: float = CAM_PITCH_DOWN_DEG) -> tuple[float, float, float, float]:
    th = math.radians(pitch_down_deg)
    x_axis = np.array([0.0, -1.0, 0.0])
    y_axis = np.array([math.sin(th), 0.0, math.cos(th)])
    z_axis = np.array([-math.cos(th), 0.0, math.sin(th)])
    rot = np.column_stack([x_axis, y_axis, z_axis])
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot, dtype=np.float64).ravel())
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def camera_fovy_from_diagonal_fov(diagonal_fov_deg: float = 120.0, width: int = 16, height: int = 9) -> float:
    aspect = width / height
    tan_v = math.tan(math.radians(diagonal_fov_deg) / 2.0) / math.sqrt(1.0 + aspect**2)
    return 2.0 * math.degrees(math.atan(tan_v))


CAM_QUAT = camera_quat_pitch_down(CAM_PITCH_DOWN_DEG)
CAM_QUAT_STR = f"{CAM_QUAT[0]:.6f} {CAM_QUAT[1]:.6f} {CAM_QUAT[2]:.6f} {CAM_QUAT[3]:.6f}"
CAM_FOVY_DEG = camera_fovy_from_diagonal_fov(120.0, 16, 9)   # ~80.6 deg vertical (120 deg diag, 16:9)

# Gimbal limits (DJI S1 official, same as tasks/robomaster/common/constants.py)
GIMBAL_YAW_LIMIT = math.radians(250.0)
GIMBAL_PITCH_LIMIT = (math.radians(-20.0), math.radians(35.0))
GIMBAL_MAX_STEP = math.radians(540.0) * 0.05     # 0.4712 rad per 20 Hz control step
CONTROL_DT = 0.05
DECIMATION = 10
TIMESTEP = 0.005


# ───────────────────────────── stadium loop track ─────────────────────────────
class StadiumTrack:
    """Closed stadium loop: two straights along x at y=±R (length L) + two semicircle turns (radius R).

    Travel direction: bottom straight (y=-R) runs +x; right turn at x=+L/2; top straight (y=+R) runs -x;
    left turn at x=-L/2.  delta > 0 means LEFT of travel direction.
    """

    def __init__(self, L: float, R: float, width: float):
        self.L = float(L)
        self.R = float(R)
        self.width = float(width)
        self.P = 2.0 * L + 2.0 * math.pi * R
        self.s_top0 = L + math.pi * R          # arclength where top straight starts
        self.s_left0 = 2.0 * L + math.pi * R   # arclength where left turn starts

    # ---- arclength -> pose ----
    def point(self, s: float):
        L, R = self.L, self.R
        s = s % self.P
        if s < L:                                    # bottom straight, +x
            x = -L / 2 + s
            return x, -R, 1.0, 0.0
        if s < L + math.pi * R:                      # right turn
            th = (s - L) / R
            return L / 2 + R * math.sin(th), -R * math.cos(th), math.cos(th), math.sin(th)
        if s < 2 * L + math.pi * R:                  # top straight, -x
            u = s - (L + math.pi * R)
            return L / 2 - u, R, -1.0, 0.0
        th = (s - 2 * L - math.pi * R) / R           # left turn
        return -L / 2 - R * math.sin(th), R * math.cos(th), -math.cos(th), -math.sin(th)

    # ---- (x, y) -> (s, delta) ----
    def project(self, x: float, y: float):
        L, R = self.L, self.R
        if x > L / 2:                                # right turn
            dx, dy = x - L / 2, y
            r = math.hypot(dx, dy)
            th = math.atan2(dx, -dy)
            if th < 0:
                th += 2 * math.pi
            th = min(max(th, 0.0), math.pi)
            return L + R * th, R - r
        if x < -L / 2:                               # left turn
            dx, dy = x + L / 2, y
            r = math.hypot(dx, dy)
            th = math.atan2(-dx, dy)
            th = min(max(th, 0.0), math.pi)
            return 2 * L + math.pi * R + R * th, R - r
        if y <= 0:                                   # bottom straight
            return min(max(x + L / 2, 0.0), L), y + R
        u = min(max(L / 2 - x, 0.0), L)              # top straight
        return L + math.pi * R + u, R - y

    def straight_uv(self, s: float, delta: float):
        """Return (side, u, delta) if (s) is on a straight, else None."""
        L = self.L
        s = s % self.P
        if s <= L:
            return "bottom", s, delta
        if self.s_top0 <= s <= self.s_top0 + L:
            return "top", s - self.s_top0, delta
        return None

    def uv_to_xy(self, side: str, u: float, delta: float):
        if side == "bottom":
            return -self.L / 2 + u, -self.R + delta
        return self.L / 2 - u, self.R - delta


# ───────────────────────────── target / distractor library ─────────────────────────────
SHAPES = ("sphere", "cube", "cylinder", "cone", "octahedron", "ring", "composite")
TEXTURES = ("solid", "checker", "gradient", "stripe")


def _rand_color(rng, min_sat: float = 0.55, min_val: float = 0.62):
    h = float(rng.uniform(0.0, 1.0))
    s = float(rng.uniform(min_sat, 1.0))
    v = float(rng.uniform(min_val, 1.0))
    return colorsys.hsv_to_rgb(h, s, v)


@dataclass
class ObjSpec:
    shape: str
    r: float                 # characteristic half-size (m)
    texture: str
    color1: tuple
    color2: tuple
    p: dict = field(default_factory=dict)   # shape-specific random params

    def describe(self) -> dict:
        return {
            "shape": self.shape,
            "r_m": round(self.r, 4),
            "diameter_m": round(2 * self.r, 4),
            "texture": self.texture,
            "color1": [round(c, 3) for c in self.color1],
            "color2": [round(c, 3) for c in self.color2],
            "params": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.p.items()},
        }


def sample_object(rng, shape: str | None = None, r_range: tuple[float, float] = (0.075, 0.17)) -> ObjSpec:
    if shape is None:
        shape = str(rng.choice(SHAPES))
    r = float(rng.uniform(*r_range))
    c1 = _rand_color(rng)
    c2 = _rand_color(rng)
    # make sure the two texture colours are visibly different
    while abs(c1[0] - c2[0]) + abs(c1[1] - c2[1]) + abs(c1[2] - c2[2]) < 0.6:
        c2 = _rand_color(rng)
    tex = str(rng.choice(TEXTURES))
    p: dict = {}
    if shape == "cube":
        p = {"sy": float(rng.uniform(0.72, 1.15)), "sz": float(rng.uniform(0.72, 1.15))}
    elif shape in ("cylinder", "cone"):
        p = {"h": float(r * (rng.uniform(0.85, 1.55) if shape == "cylinder" else rng.uniform(1.0, 1.7)))}
    elif shape == "octahedron":
        p = {"sz": float(rng.uniform(0.9, 1.35))}
    elif shape == "ring":
        p = {"tilt_deg": float(rng.uniform(0.0, 25.0))}
    elif shape == "composite":
        p = {"variant": str(rng.choice(["dumbbell", "stack", "orbital"]))}
    return ObjSpec(shape=shape, r=r, texture=tex, color1=tuple(c1), color2=tuple(c2), p=p)


# ── inline meshes (unit size), scaled per instance by writing scaled vertex lists ──
def _octa_mesh():
    verts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    return verts, faces


def _torus_mesh(nu: int = 14, nv: int = 8, R: float = 0.72, r: float = 0.28):
    """Torus in the x-z plane (hole axis = body y) so the ring stands upright facing +x."""
    verts = []
    for i in range(nu):
        u = 2 * math.pi * i / nu
        for j in range(nv):
            v = 2 * math.pi * j / nv
            rad = R + r * math.cos(v)
            verts.append((rad * math.cos(u), r * math.sin(v), rad * math.sin(u)))
    verts = np.array(verts)
    faces = []
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = ((i + 1) % nu) * nv + j
            c = ((i + 1) % nu) * nv + (j + 1) % nv
            d = i * nv + (j + 1) % nv
            for tri in ((a, b, c), (a, c, d)):
                p0, p1, p2 = verts[list(tri)]
                nrm = np.cross(p1 - p0, p2 - p0)
                centre = verts[list(tri)].mean(axis=0)
                ang = math.atan2(centre[2], centre[0])
                tube_c = np.array([R * math.cos(ang), 0.0, R * math.sin(ang)])
                if np.dot(nrm, centre - tube_c) < 0:
                    tri = (tri[0], tri[2], tri[1])
                faces.append(tri)
    return verts, faces


def _cone_mesh(n: int = 18):
    """Cone: apex at (0,0,1), base ring radius 1 at z=-1 (half-height 1)."""
    verts = [(0.0, 0.0, 1.0)] + [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), -1.0) for i in range(n)]
    verts.append((0.0, 0.0, -1.0))
    faces = []
    for i in range(n):
        a = 1 + i
        b = 1 + (i + 1) % n
        faces.append((0, b, a))
        faces.append((n + 1, a, b))
    return np.array(verts), faces


_OCTA_V, _OCTA_F = _octa_mesh()
_TORUS_V, _TORUS_F = _torus_mesh()
_CONE_V, _CONE_F = _cone_mesh()
MESH_DEFS_XML = ""    # meshes are generated per object instance (MuJoCo ignores geom size for mesh geoms)


def _mesh_line(name: str, verts: np.ndarray, faces) -> str:
    v = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts)
    f = " ".join(f"{a} {b} {c}" for a, b, c in faces)
    return f'<mesh name="{name}" vertex="{v}" face="{f}"/>'


def _scaled(verts: np.ndarray, sx: float, sy: float, sz: float) -> np.ndarray:
    return verts * np.array([sx, sy, sz], dtype=float)


def object_assets_xml(tag: str, spec: ObjSpec) -> str:
    """Mesh + texture + material lines for one object instance (tag e.g. 't00')."""
    lines = []
    r = spec.r
    if spec.shape == "octahedron":
        lines.append(_mesh_line(f"{tag}_m", _scaled(_OCTA_V, r, r, r * spec.p["sz"]), _OCTA_F))
    elif spec.shape == "ring":
        lines.append(_mesh_line(f"{tag}_m", _scaled(_TORUS_V, r, r, r), _TORUS_F))
    elif spec.shape == "cone":
        lines.append(_mesh_line(f"{tag}_m", _scaled(_CONE_V, r, r, spec.p["h"]), _CONE_F))
    elif spec.shape == "composite" and spec.p["variant"] == "orbital":
        lines.append(_mesh_line(f"{tag}_m", _scaled(_TORUS_V, r, r, r), _TORUS_F))
    if spec.texture != "solid":
        c1 = f"{spec.color1[0]:.3f} {spec.color1[1]:.3f} {spec.color1[2]:.3f}"
        c2 = f"{spec.color2[0]:.3f} {spec.color2[1]:.3f} {spec.color2[2]:.3f}"
        if spec.texture == "checker":
            tex = f'<texture name="{tag}_tex" type="2d" builtin="checker" rgb1="{c1}" rgb2="{c2}" width="64" height="64"/>'
        elif spec.texture == "gradient":
            tex = f'<texture name="{tag}_tex" type="2d" builtin="gradient" rgb1="{c1}" rgb2="{c2}" width="64" height="64"/>'
        else:  # stripe
            tex = f'<texture name="{tag}_tex" type="2d" builtin="checker" rgb1="{c1}" rgb2="{c2}" width="64" height="8"/>'
        mat = f'<material name="{tag}_mat" texture="{tag}_tex" texrepeat="1 1" texuniform="false" rgba="1 1 1 1"/>'
        lines.extend([tex, mat])
    if not lines:
        return ""
    return "    " + "\n    ".join(lines) + "\n"


def _mat_attr(tag: str, spec: ObjSpec) -> str:
    if spec.texture == "solid":
        return f'rgba="{spec.color1[0]:.3f} {spec.color1[1]:.3f} {spec.color1[2]:.3f} 1"'
    return f'material="{tag}_mat"'


def object_geoms_xml(tag: str, spec: ObjSpec) -> str:
    """Geom elements (no body wrapper) for one object instance."""
    r = spec.r
    ma = _mat_attr(tag, spec)
    if spec.shape == "sphere":
        g = [f'<geom name="{tag}_g0" type="sphere" size="{r:.4f}" {ma}/>']
    elif spec.shape == "cube":
        g = [f'<geom name="{tag}_g0" type="box" size="{r:.4f} {r * spec.p["sy"]:.4f} {r * spec.p["sz"]:.4f}" {ma}/>']
    elif spec.shape == "cylinder":
        g = [f'<geom name="{tag}_g0" type="cylinder" size="{r:.4f} {spec.p["h"]:.4f}" {ma}/>']
    elif spec.shape == "cone":
        g = [f'<geom name="{tag}_g0" type="mesh" mesh="{tag}_m" {ma}/>']
    elif spec.shape == "octahedron":
        g = [f'<geom name="{tag}_g0" type="mesh" mesh="{tag}_m" {ma}/>']
    elif spec.shape == "ring":
        g = [f'<geom name="{tag}_g0" type="mesh" mesh="{tag}_m" {ma}/>']
    elif spec.shape == "composite":
        var = spec.p["variant"]
        if var == "dumbbell":
            g = [
                f'<geom name="{tag}_g0" type="sphere" size="{0.55 * r:.4f}" pos="{0.75 * r:.4f} 0 0" {ma}/>',
                f'<geom name="{tag}_g1" type="sphere" size="{0.55 * r:.4f}" pos="{-0.75 * r:.4f} 0 0" {ma}/>',
                f'<geom name="{tag}_g2" type="cylinder" size="{0.30 * r:.4f} {0.80 * r:.4f}" '
                f'quat="0.707107 0 0.707107 0" {ma}/>',
            ]
        elif var == "stack":
            g = [
                f'<geom name="{tag}_g0" type="box" size="{r:.4f} {r:.4f} {0.55 * r:.4f}" pos="0 0 {-0.45 * r:.4f}" {ma}/>',
                f'<geom name="{tag}_g1" type="sphere" size="{0.62 * r:.4f}" pos="0 0 {0.62 * r:.4f}" {ma}/>',
                f'<geom name="{tag}_g2" type="cylinder" size="{0.22 * r:.4f} {0.30 * r:.4f}" pos="{0.95 * r:.4f} 0 {-0.45 * r:.4f}" {ma}/>',
            ]
        else:  # orbital: ring + centre sphere
            g = [
                f'<geom name="{tag}_g0" type="mesh" mesh="{tag}_m" {ma}/>',
                f'<geom name="{tag}_g1" type="sphere" size="{0.45 * r:.4f}" {ma}/>',
            ]
    else:
        raise ValueError(spec.shape)
    return "".join(g)
