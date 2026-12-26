"""Independent random-target generator for long-range multi-terrain random-motion
gimbal tracking (v3 test battery).

This module is **additive and read-only toward the existing pipeline**:

* It imports only the public dataclasses ``TargetSpec`` / ``MoverSpec`` (and optionally
  ``PhysSceneV2Cfg``) from ``phys_scenes_v2.py``, lazily inside the mapping helpers.
  It does not call any underscore-private function and does not assume internal
  implementation details of that file.
* It does **not** modify ``phys_scenes_v2.py``, ``phys_rl_env.py``, any
  ``assets/robomaster/*.xml``, ``eval_sweep_v2.py`` or any other existing file.
* Compilation is verified offline on CPU with ``mujoco.MjModel.from_xml_string`` only.
  No desktop window, no render, no screenshot, no GPU, no policy evaluation.

Random dimensions
----------------
* Shape: sphere / box / cylinder / cone / polyhedron / torus / composite.
* Size: per-shape metric ranges (metres), see ``sample_target``.
* Colour: main rgba + accent rgba, each sampled uniformly in [0.15, 0.95].
* Texture: solid / checker / gradient / stripe (approx.) / noise (approx.).
* Motion: linear / sine / circle / figure-eight / waypoint polyline / pause-pulse.

Public signatures (final)
-------------------------
* ``sample_target(rng: np.random.Generator) -> TargetV3``
* ``sample_motion(rng: np.random.Generator, length_m: float = 30.0) -> MotionV3``
* ``evaluate_motion(m: MotionV3, t: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray``
* ``to_target_spec(t: TargetV3, motion: MotionV3 | None = None) -> phys_scenes_v2.TargetSpec``
* ``to_mover_spec(m: MotionV3, target: TargetV3 | None = None) -> phys_scenes_v2.MoverSpec``
* ``emit_target_xml(t: TargetV3, m: MotionV3 | None, prefix: str,
                    collision: bool = False) -> EmitXML``
* ``sample_batch(seed: int, n: int, length_m: float = 30.0) -> list[tuple[TargetV3, MotionV3]]``
* ``target_to_dict(t: TargetV3) -> dict`` / ``motion_to_dict(m: MotionV3) -> dict``

MuJoCo 3.11 texture facts (verified offline in this environment)
----------------------------------------------------------------
Native ``<texture builtin=...>`` keywords that compile: ``flat``, ``gradient``,
``checker``. ``stripe``, ``noise`` and ``photo`` are rejected as invalid keywords.
Therefore:

* ``checker`` / ``gradient`` are emitted as real MuJoCo textures + material.
* ``stripe`` is approximated by a contrasting coloured belt geom (multi-geom
  approximation) — it is not a real striped shader.
* ``noise`` is approximated by a single flat rgba colour (no procedural noise
  texture is available in MuJoCo 3.11's builtin set).
* ``cone``, ``polyhedron`` and ``torus`` have no MuJoCo primitive; they are emitted
  as convex/parametric meshes built from explicit vertex/face arrays. For collision
  MuJoCo uses the mesh convex hull; the non-convex torus is therefore a visual ring
  whose collision envelope is its hull.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent

# ───────────────────────────── public constants ─────────────────────────────

SHAPE_SPHERE = "sphere"
SHAPE_BOX = "box"
SHAPE_CYLINDER = "cylinder"
SHAPE_CONE = "cone"
SHAPE_POLYHEDRON = "polyhedron"
SHAPE_TORUS = "torus"
SHAPE_COMPOSITE = "composite"
SHAPES: tuple[str, ...] = (
    SHAPE_SPHERE, SHAPE_BOX, SHAPE_CYLINDER, SHAPE_CONE,
    SHAPE_POLYHEDRON, SHAPE_TORUS, SHAPE_COMPOSITE,
)

TEX_SOLID = "solid"
TEX_CHECKER = "checker"
TEX_GRADIENT = "gradient"
TEX_STRIPE = "stripe"
TEX_NOISE = "noise"
TEXTURES: tuple[str, ...] = (TEX_SOLID, TEX_CHECKER, TEX_GRADIENT, TEX_STRIPE, TEX_NOISE)

MOT_LINEAR = "linear"
MOT_SINE = "sine"
MOT_CIRCLE = "circle"
MOT_FIGURE8 = "figure8"
MOT_WAYPOINT = "waypoint"
MOT_PAUSE = "pause_pulse"
MOTIONS: tuple[str, ...] = (
    MOT_LINEAR, MOT_SINE, MOT_CIRCLE, MOT_FIGURE8, MOT_WAYPOINT, MOT_PAUSE,
)

# Weights (relative probability) for each random dimension.
_SHAPE_WEIGHTS = (0.20, 0.18, 0.16, 0.12, 0.10, 0.10, 0.14)
_TEX_WEIGHTS = (0.35, 0.25, 0.20, 0.10, 0.10)
_MOTION_WEIGHTS = (0.18, 0.22, 0.16, 0.14, 0.16, 0.14)


# ───────────────────────────── data records ───────────────────────────────────

@dataclass
class PartV3:
    """One sub-geom of a composite target, in the parent body local frame."""
    shape: str
    local_pos: tuple[float, float, float]
    dims: dict
    rgba: tuple[float, float, float, float]
    texture: str = TEX_SOLID


@dataclass
class TargetV3:
    shape: str
    dims: dict
    rgba: tuple[float, float, float, float]
    accent: tuple[float, float, float, float]
    texture: str
    radius: float                       # bounding/sphere radius (m), for TargetSpec.radius
    parts: list[PartV3] = field(default_factory=list)


@dataclass
class MotionV3:
    mode: str
    v: float                            # base forward speed (m/s)
    amp: float                          # lateral / orbit amplitude (m)
    freq: float                         # oscillation / orbit frequency (Hz)
    phase: float                        # phase offset (rad)
    z_base: float                       # hover height above floor (m)
    bob_amp: float                      # vertical bob amplitude (m)
    bob_freq: float                     # vertical bob frequency (Hz)
    length_m: float = 30.0              # planned path length (m)
    waypoints: list[list[float]] | None = None   # (dx, dy) relative to origin
    duty: float = 0.55                  # pause_pulse: on-time fraction
    period: float = 2.0                  # pause_pulse: switch period (s)


@dataclass
class EmitXML:
    """Self-contained MuJoCo fragment bundle.

    ``asset``  -> fragment to merge into ``<asset>`` (textures, materials, meshes).
    ``body``   -> ``<body>`` fragment for ``<worldbody>``.
    ``actuator`` -> empty for mocap visual targets (reserved for future movers).
    """
    name: str
    asset: str = ""
    body: str = ""
    actuator: str = ""


# ───────────────────────────── small helpers ──────────────────────────────────

def _sample_color(rng: np.random.Generator, lo: float = 0.15, hi: float = 0.95):
    return tuple(float(x) for x in rng.uniform(lo, hi, size=3)) + (1.0,)


def _choice(rng: np.random.Generator, options: tuple[str, ...], weights: tuple[float, ...]) -> str:
    return str(rng.choice(np.array(options, dtype=object), p=np.array(weights, dtype=float)))


# ───────────────────────────── target sampling ──────────────────────────────

def _composite_parts(rng: np.random.Generator) -> list[PartV3]:
    parts: list[PartV3] = []
    n_parts = int(rng.integers(2, 4))
    part_shapes = (SHAPE_SPHERE, SHAPE_BOX, SHAPE_CYLINDER)
    for i in range(n_parts):
        ps = str(rng.choice(np.array(part_shapes, dtype=object)))
        off = tuple(float(x) for x in rng.uniform(-0.05, 0.05, size=3))
        off = (off[0], off[1], 0.0)
        if ps == SHAPE_SPHERE:
            dims = {"radius": float(rng.uniform(0.035, 0.06))}
        elif ps == SHAPE_BOX:
            dims = {"hx": float(rng.uniform(0.03, 0.055)),
                    "hy": float(rng.uniform(0.03, 0.055)),
                    "hz": float(rng.uniform(0.03, 0.055))}
        else:
            dims = {"radius": float(rng.uniform(0.035, 0.055)),
                    "height": float(rng.uniform(0.06, 0.11))}
        parts.append(PartV3(shape=ps, local_pos=off, dims=dims,
                             rgba=_sample_color(rng), texture=TEX_SOLID))
    return parts


def _bounding_radius(shape: str, dims: dict, parts: list[PartV3]) -> float:
    if shape == SHAPE_SPHERE:
        return float(dims["radius"])
    if shape == SHAPE_BOX:
        return float(math.sqrt(dims["hx"] ** 2 + dims["hy"] ** 2 + dims["hz"] ** 2))
    if shape == SHAPE_CYLINDER:
        return float(math.sqrt(dims["radius"] ** 2 + (dims["height"] / 2.0) ** 2))
    if shape == SHAPE_CONE:
        return float(math.sqrt(dims["radius"] ** 2 + dims["height"] ** 2))
    if shape == SHAPE_POLYHEDRON:
        return float(dims["radius"])
    if shape == SHAPE_TORUS:
        return float(dims["R"] + dims["r"])
    # composite: largest part centre-offset + its own bounding radius
    worst = 0.0
    for p in parts:
        pr = _bounding_radius(p.shape, p.dims, [])
        off = math.sqrt(p.local_pos[0] ** 2 + p.local_pos[1] ** 2 + p.local_pos[2] ** 2)
        worst = max(worst, pr + off)
    return worst


def _sample_dims(rng: np.random.Generator, shape: str) -> dict:
    """Per-shape metric dimensions (metres). Kept separate so coverage harnesses
    can rebuild a correctly paired dims dict for any forced shape."""
    dims: dict = {}
    if shape == SHAPE_SPHERE:
        dims["radius"] = float(rng.uniform(0.05, 0.11))
    elif shape == SHAPE_BOX:
        dims["hx"] = float(rng.uniform(0.04, 0.10))
        dims["hy"] = float(rng.uniform(0.04, 0.10))
        dims["hz"] = float(rng.uniform(0.04, 0.10))
    elif shape == SHAPE_CYLINDER:
        dims["radius"] = float(rng.uniform(0.05, 0.09))
        dims["height"] = float(rng.uniform(0.08, 0.18))
    elif shape == SHAPE_CONE:
        dims["radius"] = float(rng.uniform(0.05, 0.09))
        dims["height"] = float(rng.uniform(0.09, 0.18))
        dims["seg"] = int(rng.integers(7, 12))
    elif shape == SHAPE_POLYHEDRON:
        dims["radius"] = float(rng.uniform(0.06, 0.10))
        dims["seg"] = int(rng.integers(5, 9))
    elif shape == SHAPE_TORUS:
        dims["R"] = float(rng.uniform(0.08, 0.12))
        dims["r"] = float(rng.uniform(0.025, 0.045))
    elif shape == SHAPE_COMPOSITE:
        dims["note"] = "see parts[]"
    return dims


def sample_target(rng: np.random.Generator) -> TargetV3:
    """Sample one random target. All four random dimensions (shape / size / colour /
    texture) are independently randomised; the call is fully reproducible from
    ``rng`` (same seed, same sequence)."""
    shape = _choice(rng, SHAPES, _SHAPE_WEIGHTS)
    dims = _sample_dims(rng, shape)
    parts = _composite_parts(rng) if shape == SHAPE_COMPOSITE else []
    rgba = _sample_color(rng)
    accent = _sample_color(rng)
    texture = _choice(rng, TEXTURES, _TEX_WEIGHTS)
    radius = _bounding_radius(shape, dims, parts)
    return TargetV3(shape=shape, dims=dims, rgba=rgba, accent=accent,
                    texture=texture, radius=radius, parts=parts)


# ───────────────────────────── motion sampling ─────────────────────────────

def sample_motion(rng: np.random.Generator, length_m: float = 30.0) -> MotionV3:
    """Sample one random motion mode with its parameters.

    ``length_m`` is the planned cross-track distance (tens of metres); it sizes
    the waypoint spread. Evaluators are continuous in position over t >= 0; only
    the explicitly designed modes (waypoint vertices, pause-pulse switches) have
    discontinuous velocity, never a teleport.
    """
    mode = _choice(rng, MOTIONS, _MOTION_WEIGHTS)
    v = float(rng.uniform(0.6, 1.8))
    amp = float(rng.uniform(0.10, 0.35))
    freq = float(rng.uniform(0.15, 0.60))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    z_base = float(rng.uniform(0.22, 0.34))
    bob_amp = float(rng.uniform(0.02, 0.06))
    bob_freq = float(rng.uniform(0.30, 0.70))

    waypoints: list[list[float]] | None = None
    duty = 0.55
    period = 2.0

    if mode == MOT_WAYPOINT:
        n = int(rng.integers(4, 8))
        waypoints = [[0.0, 0.0]]
        for i in range(n):
            dx = (i + 1) / n * length_m * float(rng.uniform(0.7, 1.0))
            dy = float(rng.uniform(-0.35, 0.35))
            waypoints.append([round(dx, 4), round(dy, 4)])
    elif mode == MOT_PAUSE:
        duty = float(rng.uniform(0.40, 0.70))
        period = float(rng.uniform(1.5, 3.0))

    return MotionV3(mode=mode, v=v, amp=amp, freq=freq, phase=phase,
                    z_base=z_base, bob_amp=bob_amp, bob_freq=bob_freq,
                    length_m=length_m, waypoints=waypoints, duty=duty, period=period)


def _bob(m: MotionV3, t: float) -> float:
    return m.z_base + m.bob_amp * math.sin(2.0 * math.pi * m.bob_freq * t + 0.5 * m.phase)


def evaluate_motion(m: MotionV3, t: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Evaluate target world position at time ``t`` (seconds).

    Returns a length-3 float64 array ``[x, y, z]`` relative to ``origin``.
    Position is continuous for every mode; see module docstring for the modes
    whose velocity is intentionally piecewise-discontinuous.
    """
    ox, oy, _ = origin
    t = max(0.0, float(t))
    two_pi = 2.0 * math.pi

    if m.mode == MOT_LINEAR:
        x = ox + m.v * t
        y = oy
    elif m.mode == MOT_SINE:
        x = ox + m.v * t
        y = oy + m.amp * math.sin(two_pi * m.freq * t + m.phase)
    elif m.mode == MOT_CIRCLE:
        cx = ox + 0.3 * m.v * t
        theta = two_pi * m.freq * t + m.phase
        x = cx + m.amp * math.cos(theta)
        y = oy + m.amp * math.sin(theta)
    elif m.mode == MOT_FIGURE8:
        cx = ox + 0.3 * m.v * t
        theta = two_pi * m.freq * t + m.phase
        x = cx + m.amp * math.sin(theta)
        y = oy + m.amp * math.sin(2.0 * theta)
    elif m.mode == MOT_WAYPOINT:
        wp = m.waypoints or [[0.0, 0.0], [m.length_m, 0.0]]
        seg_d: list[float] = [0.0]
        for a, b in zip(wp[:-1], wp[1:]):
            seg_d.append(seg_d[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        total = seg_d[-1]
        if total <= 1e-9:
            x, y = ox + wp[-1][0], oy + wp[-1][1]
        else:
            travel = min(m.v * t, total)
            k = 0
            while k < len(seg_d) - 2 and seg_d[k + 1] < travel:
                k += 1
            d0, d1 = seg_d[k], seg_d[k + 1]
            frac = 0.0 if d1 - d0 <= 1e-9 else (travel - d0) / (d1 - d0)
            x = ox + wp[k][0] + frac * (wp[k + 1][0] - wp[k][0])
            y = oy + wp[k][1] + frac * (wp[k + 1][1] - wp[k][1])
    elif m.mode == MOT_PAUSE:
        k = math.floor(t / m.period)
        tau = t - k * m.period
        on = tau < m.duty * m.period
        advance = k * m.v * m.duty * m.period
        advance += m.v * tau if on else m.v * m.duty * m.period
        x = ox + advance
        y = oy
    else:
        raise ValueError(f"unknown motion mode: {m.mode!r}")

    return np.array([x, y, _bob(m, t)], dtype=np.float64)


# ───────────────────────────── mesh builders (asset XML) ────────────────────

def _mesh_cone(radius: float, height: float, seg: int):
    verts: list[tuple[float, float, float]] = [(0.0, 0.0, height)]
    for i in range(seg):
        a = 2.0 * math.pi * i / seg
        verts.append((radius * math.cos(a), radius * math.sin(a), 0.0))
    base_idx = len(verts)
    verts.append((0.0, 0.0, 0.0))
    faces: list[tuple[int, int, int]] = []
    for i in range(seg):
        j = (i + 1) % seg
        faces.append((0, 1 + i, 1 + j))           # side triangle
        faces.append((base_idx, 1 + j, 1 + i))   # base fan triangle
    return verts, faces


def _mesh_polyhedron(radius: float, seg: int):
    verts: list[tuple[float, float, float]] = [(0.0, 0.0, radius), (0.0, 0.0, -radius)]
    ring = radius * 0.8
    for i in range(seg):
        a = 2.0 * math.pi * i / seg
        verts.append((ring * math.cos(a), ring * math.sin(a), 0.0))
    faces: list[tuple[int, int, int]] = []
    for i in range(seg):
        j = (i + 1) % seg
        faces.append((0, 2 + i, 2 + j))   # top fan
        faces.append((1, 2 + j, 2 + i))   # bottom fan
    return verts, faces


def _mesh_torus(R: float, r: float, nu: int = 14, nv: int = 8):
    verts: list[tuple[float, float, float]] = []
    for i in range(nu):
        u = 2.0 * math.pi * i / nu
        for j in range(nv):
            v = 2.0 * math.pi * j / nv
            verts.append(((R + r * math.cos(v)) * math.cos(u),
                          (R + r * math.cos(v)) * math.sin(u),
                          r * math.sin(v)))
    faces: list[tuple[int, int, int, int]] = []
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = ((i + 1) % nu) * nv + j
            c = ((i + 1) % nu) * nv + (j + 1) % nv
            d = i * nv + (j + 1) % nv
            faces.append((a, b, c, d))
    # MuJoCo mesh faces must be triangles (multiple of 3); split every quad.
    tri: list[tuple[int, int, int]] = []
    for a, b, c, d in faces:
        tri.append((a, b, c))
        tri.append((a, c, d))
    return verts, tri


def _fmt_vert(verts: list[tuple[float, float, float]]) -> str:
    return "  ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts)


def _fmt_face(faces) -> str:
    return "  ".join(" ".join(str(k) for k in f) for f in faces)


# ───────────────────────────── XML emitter ──────────────────────────────────

def _rgba_str(c) -> str:
    return f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} {c[3]:.3f}"


def _rgb3_str(c) -> str:
    # MuJoCo texture rgb1/rgb2 are RGB triples (no alpha).
    return f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}"


def _texture_asset(prefix: str, texture: str, rgba, accent) -> str:
    """Native texture + material asset line for checker / gradient; '' otherwise."""
    builtin = {"checker": "checker", "gradient": "gradient"}.get(texture)
    if builtin is None:
        return ""
    return (
        f'    <texture name="{prefix}_tex" type="2d" builtin="{builtin}" '
        f'width="64" height="64" rgb1="{_rgb3_str(rgba)}" rgb2="{_rgb3_str(accent)}"/>\n'
        f'    <material name="{prefix}_mat" texture="{prefix}_tex" texrepeat="3 3" '
        f'rgba="1 1 1 1"/>'
    )


def _geom_for_shape(prefix: str, shape: str, dims: dict, rgba, accent, texture: str,
                    local_pos: tuple[float, float, float], idx: int,
                    collision: bool, asset: list[str]) -> str:
    pos = f'{local_pos[0]:.4f} {local_pos[1]:.4f} {local_pos[2]:.4f}'
    ct = "1" if collision else "0"
    material = f'{prefix}_mat' if texture in (TEX_CHECKER, TEX_GRADIENT) else ""
    mat_attr = f' material="{material}"' if material else ""
    rgba_attr = "" if material else f' rgba="{_rgba_str(rgba)}"'
    gname = f"{prefix}_g{idx}"

    if shape == SHAPE_SPHERE:
        body = (f'      <geom name="{gname}" type="sphere" size="{dims["radius"]:.4f}" '
                f'pos="{pos}" contype="{ct}" conaffinity="{ct}"{mat_attr}{rgba_attr}/>')
    elif shape == SHAPE_BOX:
        body = (f'      <geom name="{gname}" type="box" '
                f'size="{dims["hx"]:.4f} {dims["hy"]:.4f} {dims["hz"]:.4f}" '
                f'pos="{pos}" contype="{ct}" conaffinity="{ct}"{mat_attr}{rgba_attr}/>')
    elif shape == SHAPE_CYLINDER:
        body = (f'      <geom name="{gname}" type="cylinder" '
                f'size="{dims["radius"]:.4f} {dims["height"] / 2.0:.4f}" '
                f'pos="{pos}" contype="{ct}" conaffinity="{ct}"{mat_attr}{rgba_attr}/>')
    elif shape == SHAPE_CONE:
        verts, faces = _mesh_cone(dims["radius"], dims["height"], int(dims["seg"]))
        mname = f"{prefix}_m{idx}"
        asset.append(f'    <mesh name="{mname}" vertex="{_fmt_vert(verts)}" face="{_fmt_face(faces)}"/>')
        body = (f'      <geom name="{gname}" type="mesh" mesh="{mname}" '
                f'pos="{pos}" contype="{ct}" conaffinity="{ct}"{mat_attr}{rgba_attr}/>')
    elif shape == SHAPE_POLYHEDRON:
        verts, faces = _mesh_polyhedron(dims["radius"], int(dims["seg"]))
        mname = f"{prefix}_m{idx}"
        asset.append(f'    <mesh name="{mname}" vertex="{_fmt_vert(verts)}" face="{_fmt_face(faces)}"/>')
        body = (f'      <geom name="{gname}" type="mesh" mesh="{mname}" '
                f'pos="{pos}" contype="{ct}" conaffinity="{ct}"{mat_attr}{rgba_attr}/>')
    elif shape == SHAPE_TORUS:
        verts, faces = _mesh_torus(dims["R"], dims["r"])
        mname = f"{prefix}_m{idx}"
        asset.append(f'    <mesh name="{mname}" vertex="{_fmt_vert(verts)}" face="{_fmt_face(faces)}"/>')
        body = (f'      <geom name="{gname}" type="mesh" mesh="{mname}" '
                f'pos="{pos}" contype="{ct}" conaffinity="{ct}"{mat_attr}{rgba_attr}/>')
    else:
        raise ValueError(f"unsupported composite sub-shape: {shape!r}")

    # Stripe approximation: contrasting equator belt geom (not a real striped shader).
    if texture == TEX_STRIPE and shape in (SHAPE_SPHERE, SHAPE_CYLINDER, SHAPE_BOX,
                                           SHAPE_CONE, SHAPE_POLYHEDRON):
        belt_r = max(0.02, _bounding_radius(shape, dims, []) * 0.95)
        body += (f'\n      <geom name="{gname}_belt" type="cylinder" '
                 f'size="{belt_r:.4f} 0.012" pos="{pos}" contype="{ct}" conaffinity="{ct}" '
                 f'rgba="{_rgba_str(accent)}"/>')
    # Noise approximation: MuJoCo 3.11 has no noise builtin; flat colour only.
    return body


def emit_target_xml(t: TargetV3, m: Optional[MotionV3], prefix: str,
                    collision: bool = False) -> EmitXML:
    """Build a self-contained MuJoCo fragment bundle for one random target.

    The body is a ``mocap="true"`` body (visual tracking marker, non-colliding by
    default, matching ``TargetSpec``'s role). Runtime position is driven through
    ``data.mocap_pos`` exactly like the existing ``target_marker``.
    """
    prefix = "".join(ch if ch.isalnum() else "_" for ch in prefix)
    z_base = m.z_base if m is not None else 0.26
    asset: list[str] = []

    if t.texture in (TEX_CHECKER, TEX_GRADIENT):
        asset.append(_texture_asset(prefix, t.texture, t.rgba, t.accent))

    geoms: list[str] = []
    if t.shape == SHAPE_COMPOSITE:
        for i, p in enumerate(t.parts):
            asset_i: list[str] = []
            if t.texture in (TEX_CHECKER, TEX_GRADIENT):
                asset_i.append(_texture_asset(f"{prefix}_p{i}", t.texture, p.rgba, t.accent))
            g = _geom_for_shape(f"{prefix}_p{i}", p.shape, p.dims, p.rgba, t.accent,
                                t.texture, p.local_pos, i, collision, asset_i)
            asset.extend(asset_i)
            geoms.append(g)
    else:
        geoms.append(_geom_for_shape(prefix, t.shape, t.dims, t.rgba, t.accent,
                                     t.texture, (0.0, 0.0, 0.0), 0, collision, asset))

    body = (f'    <body name="{prefix}_target" mocap="true" pos="0 0 {z_base:.4f}">\n'
            + "\n".join(geoms) + "\n    </body>")
    return EmitXML(name=f"{prefix}_target", asset="\n".join(asset), body=body)


# ───────────────────── mapping to existing public dataclasses ────────────────

def _load_psv():
    """Lazy import of the public scene module. Only dataclasses are referenced."""
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import phys_scenes_v2 as psv  # noqa: E402  (public module, read-only use)
    return psv


def to_target_spec(t: TargetV3, motion: Optional[MotionV3] = None):
    """Map a random target onto the existing ``TargetSpec`` dataclass.

    Directly mappable fields
    ------------------------
    * ``radius``  <- ``t.radius`` (bounding radius)
    * ``rgba``    <- ``t.rgba``
    * ``z_base`` / ``bob_amp`` / ``bob_freq`` <- motion, when provided
    * ``sway_amp`` / ``sway_freq`` <- motion amplitude/freq for the sine-like
      lateral sweep; otherwise TargetSpec defaults.

    Cannot be mapped (emitted instead by ``emit_target_xml``)
    ---------------------------------------------------------
    * Any non-sphere shape: the existing ``TargetSpec`` emitter always builds a
      single ``sphere`` geom; box / cylinder / cone / polyhedron / torus /
      composite have no TargetSpec representation.
    * Texture (checker / gradient / stripe / noise) and the accent colour.
    * Circle / figure-eight / waypoint / pause-pulse motion: ``TargetSpec`` only
      models one lateral sinusoid + vertical bob.
    """
    psv = _load_psv()
    if motion is not None:
        sway_amp = motion.amp if motion.mode in (MOT_SINE, MOT_LINEAR) else 0.20
        sway_freq = motion.freq if motion.mode == MOT_SINE else 0.55
        return psv.TargetSpec(
            radius=round(t.radius, 4),
            lead=1.05,
            sway_amp=round(sway_amp, 4),
            sway_freq=round(sway_freq, 4),
            z_base=round(motion.z_base, 4),
            bob_amp=round(motion.bob_amp, 4),
            bob_freq=round(motion.bob_freq, 4),
            rgba=tuple(round(float(c), 4) for c in t.rgba),
        )
    return psv.TargetSpec(
        radius=round(t.radius, 4),
        rgba=tuple(round(float(c), 4) for c in t.rgba),
    )


def to_mover_spec(m: MotionV3, target: Optional[TargetV3] = None):
    """Map a random motion onto the existing ``MoverSpec`` dataclass.

    Directly mappable fields
    ------------------------
    * ``amp`` / ``freq`` / ``phase`` <- motion oscillation parameters
    * ``half_size`` <- box half-dims when ``target`` is a box; otherwise the
      MoverSpec default envelope
    * ``rgba`` <- target colour (MoverSpec stores it as a string)
    * ``side`` / ``u`` / ``d`` / ``axis`` / ``mass`` get conservative defaults.

    Cannot be mapped (emitted instead by ``emit_target_xml``)
    ---------------------------------------------------------
    * Non-sine motion: ``MoverSpec`` drives one finite-mass box on a single-axis
      slide joint with a sinusoid; circle / figure-eight / waypoint / pause-pulse
      / linear free motion have no MoverSpec representation.
    * Non-box shapes: the MoverSpec geom is always a ``box``.
    * MoverSpec is a collidable obstacle; the v3 tracking target is a mocap
      visual marker, so roles differ by design.
    """
    psv = _load_psv()
    if target is not None and target.shape == SHAPE_BOX:
        half = (target.dims["hx"], target.dims["hy"], target.dims["hz"])
    else:
        half = (0.04, 0.09, 0.05)
    rgba_t = target.rgba if target is not None else (0.90, 0.30, 0.20, 1.0)
    rgba_str = " ".join(f"{float(c):.3f}" for c in rgba_t)
    return psv.MoverSpec(
        side="bottom",
        u=0.0,
        d=0.0,
        axis="lateral",
        amp=round(m.amp, 4),
        freq=round(m.freq, 4),
        phase=round(m.phase, 4),
        half_size=tuple(round(float(x), 4) for x in half),
        mass=0.80,
        rgba=rgba_str,
    )


# ───────────────────────────── batch + serialization ─────────────────────────

def sample_batch(seed: int, n: int, length_m: float = 30.0) -> list[tuple[TargetV3, MotionV3]]:
    """Reproducible batch sampling. Same ``seed`` + same ``n`` => identical list."""
    rng = np.random.default_rng(seed)
    return [(sample_target(rng), sample_motion(rng, length_m)) for _ in range(n)]


def target_to_dict(t: TargetV3) -> dict:
    return {
        "shape": t.shape,
        "dims": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.dims.items()},
        "rgba": [round(float(c), 4) for c in t.rgba],
        "accent": [round(float(c), 4) for c in t.accent],
        "texture": t.texture,
        "radius": round(t.radius, 4),
        "parts": [
            {"shape": p.shape, "local_pos": [round(x, 4) for x in p.local_pos],
             "dims": p.dims, "rgba": [round(float(c), 4) for c in p.rgba]}
            for p in t.parts
        ],
    }


def motion_to_dict(m: MotionV3) -> dict:
    d = {
        "mode": m.mode, "v": round(m.v, 4), "amp": round(m.amp, 4),
        "freq": round(m.freq, 4), "phase": round(m.phase, 4),
        "z_base": round(m.z_base, 4), "bob_amp": round(m.bob_amp, 4),
        "bob_freq": round(m.bob_freq, 4), "length_m": m.length_m,
    }
    if m.mode == MOT_WAYPOINT:
        d["waypoints"] = m.waypoints
    if m.mode == MOT_PAUSE:
        d["duty"] = round(m.duty, 4)
        d["period"] = round(m.period, 4)
    return d


__all__ = [
    "SHAPES", "TEXTURES", "MOTIONS",
    "PartV3", "TargetV3", "MotionV3", "EmitXML",
    "sample_target", "sample_motion", "evaluate_motion",
    "to_target_spec", "to_mover_spec", "emit_target_xml", "sample_batch",
    "target_to_dict", "motion_to_dict",
]
