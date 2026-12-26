"""v3 random long-distance multi-terrain scenes for the RoboMaster S1 tracker task.

Additive, read-only reuse of the v2 public framework. This module does NOT edit
`phys_scenes_v2.py`, `phys_rl_env.py`, `phys_terrain.py` or any asset XML; it
imports the v2 public API and builds five new closed-loop stadium scenes
(ids 201..205, deliberately outside the legacy 1..7 and official-field 101..103
ranges).

What is new in v3 vs v2
-----------------------
* Long circuits: every perimeter is 40..60 m (two straights + two semicircle
  turns), instead of the v2 ~8..10 m loops, so the S1 tracks a moving target
  through a long-distance, multi-terrain run.
* Each straight mixes at least 3 terrain classes (flat / rolling hfield / gentle
  ramp / step terrace / trench / gravel / rough cobbles / ice / bollards / narrow
  corridor). All terrain stays inside the real S1 envelope used by v2:
    - ramp slope <= ~6 deg,
    - step rise 1.2 cm, tread 7 cm,
    - trench gap <= 0.12 m (bridged by the 0.22 m wheelbase),
    - narrow corridor >= 0.40 m,
    - hfield amplitude <= 0.020 m,
    - gravel mu >= 0.30.
* 20 copies: every `PhysSceneV2Cfg` can be handed to the unchanged
  `SceneV2Lane` / `build_scene_v2_model`; the validation script builds 20
  independent lanes per scene, each with one S1.

Target / motion randomization contract (parallel subtask `targets_v3_random.py`)
-------------------------------------------------------------------------------
The parallel module is imported with a protected fallback so this module runs
standalone if that file is missing. Final signatures actually implemented there
(verified by reading `targets_v3_random.py`, not assumed):

    sample_target(rng: np.random.Generator) -> TargetV3
    sample_motion(rng: np.random.Generator, length_m: float = 30.0) -> MotionV3
    to_target_spec(t: TargetV3, motion: MotionV3 | None) -> TargetSpec

TargetV3 fields:  shape, dims(dict), rgba, accent, texture, radius(bounding m),
                  parts[list[PartV3]].
MotionV3 fields:  mode(linear|sine|circle|figure8|waypoint|pause_pulse),
                  v, amp, freq, phase, z_base, bob_amp, bob_freq, length_m,
                  waypoints, duty, period.

Local fallback dataclasses `TargetV3` / `MotionV3` below mirror those fields so
the bridge works with or without the parallel module. `target_spec_from_v3`
delegates to the parallel `to_target_spec` when present, otherwise applies the
same mapping locally. Shape/texture/non-sine motion rendering stays with the env
layer (the v2 builder only emits a sphere marker).

Public API used (read-only imports)
----------------------------------
`PhysSceneV2Cfg`, `MoverSpec`, `TargetSpec`, `build_scene_v2_model`,
`SceneV2Lane` from `phys_scenes_v2`; `PhysSeg` from `phys_terrain`. The v2
builder internally constructs the `StadiumTrack` (wt_common) loop from `L/R/width`.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(REPO_ROOT), str(REPO_ROOT / "tools" / "robomaster" / "world_track")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phys_terrain import PhysSeg  # noqa: E402
from phys_scenes_v2 import (  # noqa: E402
    MoverSpec,
    PhysSceneV2Cfg,
    TargetSpec,
)

# ---------------------------------------------------------------------------
# Protected import of the parallel target/motion randomizer.
# If `targets_v3_random.py` is absent (or fails to import), we fall back to the
# local `TargetV3` / `MotionV3` defaults so this module stays standalone-runnable.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised once the parallel subtask lands
    from targets_v3_random import sample_motion as _v3_sample_motion  # type: ignore
    from targets_v3_random import sample_target as _v3_sample_target  # type: ignore
    from targets_v3_random import to_target_spec as _v3_to_target_spec  # type: ignore

    HAVE_V3_TARGETS = True
except ImportError:
    _v3_sample_target = None
    _v3_sample_motion = None
    _v3_to_target_spec = None
    HAVE_V3_TARGETS = False


# ─────────────────────────── fallback target / motion specs ───────────────────
@dataclass
class TargetV3:
    """Fallback target descriptor; mirrors the parallel subtask's TargetV3."""

    shape: str = "sphere"
    dims: dict = field(default_factory=dict)
    rgba: tuple = (0.98, 0.45, 0.10, 1.0)
    accent: tuple = (0.20, 0.50, 0.90, 1.0)
    texture: str = "solid"
    radius: float = 0.10                        # bounding/sphere radius (m)
    parts: list = field(default_factory=list)


@dataclass
class MotionV3:
    """Fallback motion descriptor; mirrors the parallel subtask's MotionV3."""

    mode: str = "linear"                        # linear|sine|circle|figure8|waypoint|pause_pulse
    v: float = 0.40                              # base forward speed (m/s)
    amp: float = 0.20                           # lateral / orbit amplitude (m)
    freq: float = 0.55                           # oscillation / orbit frequency (Hz)
    phase: float = 0.0                          # phase offset (rad)
    z_base: float = 0.26                         # hover height above floor (m)
    bob_amp: float = 0.05                       # vertical bob amplitude (m)
    bob_freq: float = 0.45                       # vertical bob frequency (Hz)
    length_m: float = 30.0                       # planned path length (m)


def sample_target_v3(rng: np.random.Generator) -> TargetV3:
    """Return a TargetV3; delegates to the parallel module when available."""
    if HAVE_V3_TARGETS:  # pragma: no cover
        return _v3_sample_target(rng)
    return TargetV3()


def sample_motion_v3(rng: np.random.Generator, length_m: float) -> MotionV3:
    """Return a MotionV3 for a track of `length_m`; delegates when available."""
    if HAVE_V3_TARGETS:  # pragma: no cover
        return _v3_sample_motion(rng, length_m)
    return MotionV3(mode="linear", v=0.40, length_m=float(length_m))


def target_spec_from_v3(tgt: TargetV3, motion: MotionV3 | None = None) -> TargetSpec:
    """Map a TargetV3 + MotionV3 onto the v2 `TargetSpec` consumed by the builder.

    Delegates to the parallel module's `to_target_spec` when present; otherwise
    applies the same field mapping locally. The v2 marker is a sphere, so only the
    bounding `radius` and rgba carry over; shape/texture/non-sine motion stay with
    the env layer for richer rendering.
    """
    if HAVE_V3_TARGETS and _v3_to_target_spec is not None:  # pragma: no cover
        return _v3_to_target_spec(tgt, motion)

    radius = float(getattr(tgt, "radius", 0.10) or 0.10)
    rgba = tuple(float(v) for v in getattr(tgt, "rgba", (0.98, 0.45, 0.10, 1.0)))
    if motion is None:
        return TargetSpec(radius=max(0.05, min(radius, 0.18)), rgba=rgba)
    return TargetSpec(
        radius=max(0.05, min(radius, 0.18)),
        lead=1.05,
        sway_amp=float(getattr(motion, "amp", 0.20)),
        sway_freq=float(getattr(motion, "freq", 0.55)),
        z_base=float(getattr(motion, "z_base", 0.26)),
        bob_amp=float(getattr(motion, "bob_amp", 0.05)),
        bob_freq=float(getattr(motion, "bob_freq", 0.45)),
        rgba=rgba,
    )


# ──────────────────────── private layout helpers (copied) ─────────────────────
# The two helpers below are copied verbatim from phys_scenes_v2.py
# (lines 201-215 in the current v2 file). They are pure coordinate math; v2 is
# read-only for this task, so the copy is kept here with source attribution.
def _pillars(u0: float, u1: float, lat_abs: float, rad: float, n: int):
    return [
        (round(u0 + (i + 0.5) * (u1 - u0) / n, 4),
         (lat_abs if i % 2 == 0 else -lat_abs), rad)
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


# ──────────────────────────── scene construction ─────────────────────────────
def _perimeter(L: float, R: float) -> float:
    """Stadium perimeter in metres (2 straights + 2 semicircle turns)."""
    return 2.0 * L + 2.0 * math.pi * R


def _scene_201() -> PhysSceneV2Cfg:
    """201: rolling-hills marathon loop. Introductory long circuit.

    Perimeter ~48.3 m. Terrain: hfield, gentle ramp up/down, gravel, rough
    cobbles, ice, bollards, narrow corridor; one sweeping mover.
    """
    L, R, width = 16.0, 2.6, 1.6
    return PhysSceneV2Cfg(
        sid=201, key="v3_s201_rolling_hills_marathon",
        title="V3 201: long rolling-hills loop, ramp pair, gravel, rough, ice, bollards, narrow, 1 mover",
        L=L, R=R, width=width, v_nom=0.40, n_distractors=1,
        segments={
            "bottom": [
                PhysSeg("flat", 0.00, 1.20, {}),
                PhysSeg("hfield", 1.20, 6.20, {"amp": 0.018, "seed": 201}),
                PhysSeg("ramp_up", 6.20, 7.00, {"H": 0.07}),
                PhysSeg("ramp_down", 7.00, 7.80, {"H": 0.07}),
                PhysSeg("gravel", 7.80, 11.00, {"mu": 0.35, "n_pebbles": 14, "seed": 202}),
                PhysSeg("rough", 11.00, 14.00, {"A": 0.012, "n_rows": 8}),
                PhysSeg("flat", 14.00, 16.00, {}),
            ],
            "top": [
                PhysSeg("flat", 0.00, 1.00, {}),
                PhysSeg("ice", 1.00, 3.00, {}),
                PhysSeg("pillars", 3.00, 6.50,
                        {"pillars": _pillars(3.00, 6.50, 0.26, 0.045, 2)}),
                PhysSeg("hfield", 6.50, 11.00, {"amp": 0.016, "seed": 203}),
                PhysSeg("narrow", 11.50, 14.00, {"width": 0.44}),
                PhysSeg("flat", 14.00, 16.00, {}),
            ],
        },
        movers=[MoverSpec("top", 8.00, axis="lateral", amp=0.20, freq=0.35, phase=0.0)],
        difficulty_note="v3-d1 long 48 m circuit: gentle undulation + traction mix, one sweeping prop",
    )


def _scene_202() -> PhysSceneV2Cfg:
    """202: step-terrace canyon loop.

    Perimeter ~53.6 m. Terrain: step terrace, narrow canyon, hfield, ramp +
    platform + ramp, gravel, trench, rough, ice, staggered bollards; 2 movers.
    """
    L, R, width = 18.0, 2.8, 1.5
    return PhysSceneV2Cfg(
        sid=202, key="v3_s202_step_terrace_canyon",
        title="V3 202: step terrace, narrow canyon, hfield, ramp-platform-ramp, trench, gravel, 2 movers",
        L=L, R=R, width=width, v_nom=0.40, n_distractors=2,
        segments={
            "bottom": [
                PhysSeg("flat", 0.00, 1.20, {}),
                PhysSeg("stairs", 1.20, 2.00, {"n": 3, "rise": 0.012, "tread": 0.07, "plat": 0.14}),
                PhysSeg("narrow", 2.40, 5.20, {"width": 0.42}),
                PhysSeg("hfield", 5.20, 9.50, {"amp": 0.019, "seed": 211}),
                PhysSeg("ramp_up", 9.50, 10.40, {"H": 0.08}),
                PhysSeg("platform", 10.40, 11.20, {"H": 0.08}),
                PhysSeg("ramp_down", 11.20, 12.10, {"H": 0.08}),
                PhysSeg("gravel", 12.10, 15.00, {"mu": 0.34, "n_pebbles": 14, "seed": 212}),
                PhysSeg("flat", 15.00, 18.00, {}),
            ],
            "top": [
                PhysSeg("flat", 0.00, 1.00, {}),
                PhysSeg("trench", 1.00, 1.90, {"gap": 0.12, "lip": 0.015}),
                PhysSeg("rough", 1.90, 4.50, {"A": 0.013, "n_rows": 8}),
                PhysSeg("pillars", 4.50, 8.50,
                        {"pillars": _staggered([5.00, 7.00])}),
                PhysSeg("ice", 8.50, 10.50, {}),
                PhysSeg("gravel", 10.50, 13.50, {"mu": 0.36, "n_pebbles": 12, "seed": 213}),
                PhysSeg("narrow", 13.80, 16.00, {"width": 0.44}),
                PhysSeg("flat", 16.00, 18.00, {}),
            ],
        },
        movers=[
            MoverSpec("bottom", 3.80, axis="lateral", amp=0.18, freq=0.40, phase=0.0),
            MoverSpec("top", 11.00, axis="lateral", amp=0.16, freq=0.50, phase=1.4),
        ],
        difficulty_note="v3-d2 54 m circuit: terrace + canyon + trench, two timed props",
    )


def _scene_203() -> PhysSceneV2Cfg:
    """203: trench-gravel endurance loop.

    Perimeter ~50.1 m. Terrain: trench, gravel, hfield, stairs, rough, ice,
    bollards, narrow; 2 movers.
    """
    L, R, width = 15.0, 3.2, 1.5
    return PhysSceneV2Cfg(
        sid=203, key="v3_s203_trench_gravel_endurance",
        title="V3 203: trench x2, long gravel, hfield, stairs, rough, ice, bollards, narrow, 2 movers",
        L=L, R=R, width=width, v_nom=0.42, n_distractors=2,
        segments={
            "bottom": [
                PhysSeg("flat", 0.00, 1.20, {}),
                PhysSeg("trench", 1.20, 2.10, {"gap": 0.12, "lip": 0.015}),
                PhysSeg("gravel", 2.10, 5.50, {"mu": 0.32, "n_pebbles": 16, "seed": 221}),
                PhysSeg("hfield", 5.50, 9.00, {"amp": 0.018, "seed": 222}),
                PhysSeg("stairs", 9.00, 9.80, {"n": 3, "rise": 0.012, "tread": 0.07, "plat": 0.14}),
                PhysSeg("rough", 9.80, 12.50, {"A": 0.012, "n_rows": 8}),
                PhysSeg("flat", 12.50, 15.00, {}),
            ],
            "top": [
                PhysSeg("flat", 0.00, 1.00, {}),
                PhysSeg("ice", 1.00, 2.80, {}),
                PhysSeg("pillars", 2.80, 6.80,
                        {"pillars": _pillars(2.80, 6.80, 0.25, 0.045, 3)}),
                PhysSeg("trench", 6.80, 7.70, {"gap": 0.11, "lip": 0.015}),
                PhysSeg("hfield", 7.70, 11.50, {"amp": 0.017, "seed": 223}),
                PhysSeg("narrow", 11.80, 14.00, {"width": 0.42}),
                PhysSeg("flat", 14.00, 15.00, {}),
            ],
        },
        movers=[
            MoverSpec("bottom", 4.00, axis="lateral", amp=0.18, freq=0.42, phase=0.3),
            MoverSpec("top", 9.00, axis="lateral", amp=0.16, freq=0.48, phase=1.8),
        ],
        difficulty_note="v3-d3 50 m endurance: low-traction gravel + two trenches, two props",
    )


def _scene_204() -> PhysSceneV2Cfg:
    """204: highland big loop (longest straights).

    Perimeter ~58.9 m. Terrain: hfield, ramp-platform-ramp, stairs, gravel,
    rough, narrow, staggered bollards, ice, trench; 3 movers.
    """
    L, R, width = 20.0, 3.0, 1.6
    return PhysSceneV2Cfg(
        sid=204, key="v3_s204_highland_big_loop",
        title="V3 204: longest 59 m loop, hfield, ramp plateau, stairs, gravel, rough, pillars, trench, 3 movers",
        L=L, R=R, width=width, v_nom=0.42, n_distractors=3,
        segments={
            "bottom": [
                PhysSeg("flat", 0.00, 1.20, {}),
                PhysSeg("hfield", 1.20, 6.00, {"amp": 0.020, "seed": 231}),
                PhysSeg("ramp_up", 6.00, 6.90, {"H": 0.08}),
                PhysSeg("platform", 6.90, 7.70, {"H": 0.08}),
                PhysSeg("ramp_down", 7.70, 8.60, {"H": 0.08}),
                PhysSeg("stairs", 8.60, 9.40, {"n": 3, "rise": 0.012, "tread": 0.07, "plat": 0.14}),
                PhysSeg("gravel", 9.40, 13.00, {"mu": 0.33, "n_pebbles": 16, "seed": 232}),
                PhysSeg("rough", 13.00, 16.50, {"A": 0.013, "n_rows": 10}),
                PhysSeg("flat", 16.50, 20.00, {}),
            ],
            "top": [
                PhysSeg("flat", 0.00, 1.00, {}),
                PhysSeg("narrow", 1.00, 3.80, {"width": 0.40}),
                PhysSeg("pillars", 3.80, 7.80,
                        {"pillars": _staggered([4.50, 6.30])}),
                PhysSeg("ice", 7.80, 10.00, {}),
                PhysSeg("trench", 10.00, 10.90, {"gap": 0.12, "lip": 0.015}),
                PhysSeg("hfield", 10.90, 15.50, {"amp": 0.018, "seed": 233}),
                PhysSeg("gravel", 15.50, 18.50, {"mu": 0.35, "n_pebbles": 12, "seed": 234}),
                PhysSeg("flat", 18.50, 20.00, {}),
            ],
        },
        movers=[
            MoverSpec("bottom", 3.50, axis="lateral", amp=0.18, freq=0.40, phase=0.0),
            MoverSpec("bottom", 10.50, axis="lateral", amp=0.16, freq=0.50, phase=1.2),
            MoverSpec("top", 6.00, axis="lateral", amp=0.16, freq=0.55, phase=2.1),
        ],
        difficulty_note="v3-d4 59 m highland circuit: plateau climb + dense props, three movers",
    )


def _scene_205() -> PhysSceneV2Cfg:
    """205: all-terrain boss loop.

    Perimeter ~56.0 m. Every v2 terrain class appears; 4 movers. Heaviest scene.
    """
    L, R, width = 17.0, 3.5, 1.6
    return PhysSceneV2Cfg(
        sid=205, key="v3_s205_all_terrain_boss",
        title="V3 205 boss: all terrain classes, 56 m loop, hfield, stairs, trench, gravel, ramp, rough, pillars, 4 movers",
        L=L, R=R, width=width, v_nom=0.44, n_distractors=4,
        segments={
            "bottom": [
                PhysSeg("flat", 0.00, 1.20, {}),
                PhysSeg("hfield", 1.20, 4.80, {"amp": 0.020, "seed": 241}),
                PhysSeg("stairs", 4.80, 5.60, {"n": 3, "rise": 0.012, "tread": 0.07, "plat": 0.14}),
                PhysSeg("trench", 5.60, 6.50, {"gap": 0.12, "lip": 0.015}),
                PhysSeg("gravel", 6.50, 9.50, {"mu": 0.30, "n_pebbles": 16, "seed": 242}),
                PhysSeg("ramp_up", 9.50, 10.40, {"H": 0.08}),
                PhysSeg("platform", 10.40, 11.00, {"H": 0.08}),
                PhysSeg("ramp_down", 11.00, 11.90, {"H": 0.08}),
                PhysSeg("rough", 11.90, 14.50, {"A": 0.013, "n_rows": 9}),
                PhysSeg("flat", 14.50, 17.00, {}),
            ],
            "top": [
                PhysSeg("flat", 0.00, 1.00, {}),
                PhysSeg("narrow", 1.00, 3.40, {"width": 0.42}),
                PhysSeg("pillars", 3.40, 7.00,
                        {"pillars": _pillars(3.40, 7.00, 0.25, 0.045, 3)}),
                PhysSeg("ice", 7.00, 9.00, {}),
                PhysSeg("hfield", 9.00, 12.50, {"amp": 0.018, "seed": 243}),
                PhysSeg("gravel", 12.50, 15.00, {"mu": 0.34, "n_pebbles": 12, "seed": 244}),
                PhysSeg("narrow", 15.30, 16.80, {"width": 0.44}),
                PhysSeg("flat", 16.80, 17.00, {}),
            ],
        },
        movers=[
            MoverSpec("bottom", 3.00, axis="lateral", amp=0.16, freq=0.45, phase=0.0),
            MoverSpec("bottom", 7.20, axis="lateral", amp=0.16, freq=0.40, phase=1.1),
            MoverSpec("bottom", 11.20, axis="lateral", amp=0.16, freq=0.50, phase=2.3),
            MoverSpec("top", 5.20, axis="lateral", amp=0.16, freq=0.55, phase=0.6),
        ],
        difficulty_note="v3-d5 boss 56 m loop: all terrain classes + four sweeping props",
    )


def build_random_scenes_v3(seed: int = 2026) -> list[PhysSceneV2Cfg]:
    """Return the five v3 long-distance multi-terrain configs (sids 201..205).

    `seed` is accepted for forward compatibility with per-episode randomization;
    the layouts themselves are deterministic. Target/motion randomization is
    resolved at episode reset through `sample_target_v3` / `sample_motion_v3`.
    """
    del seed  # layouts are fixed; reserved for future per-scene randomization
    return [_scene_201(), _scene_202(), _scene_203(), _scene_204(), _scene_205()]


def get_scene_v3(sid: int) -> PhysSceneV2Cfg:
    """Return the v3 scene config for `sid` (201..205); raise ValueError otherwise."""
    for s in build_random_scenes_v3():
        if s.sid == sid:
            return s
    raise ValueError(f"unknown v3 scene id {sid} (expected 201..205)")


def scene_perimeter_m(cfg: PhysSceneV2Cfg) -> float:
    """Perimeter of a stadium config in metres (helper for reports/validation)."""
    return _perimeter(cfg.L, cfg.R)


__all__ = [
    "TargetV3",
    "MotionV3",
    "sample_target_v3",
    "sample_motion_v3",
    "target_spec_from_v3",
    "build_random_scenes_v3",
    "get_scene_v3",
    "scene_perimeter_m",
    "HAVE_V3_TARGETS",
]
