"""Stage-B hard-course constants for ``robomaster.vision_avoid_hard``.

This package is a self-contained, harder successor to Batch 4a/4b:

* a longer fenced corridor (~8.1 m vs 5.15 m), seven staggered obstacles on
  1.05 m stations, a mix of cylinders / narrow posts / boxes / wide plates;
* two visual "ramp" bands that carry an **equivalent longitudinal uphill drag**
  (the S1 XML is a planar slide/yaw model with no z / pitch DOF, so a real 3D
  climb is impossible -- the ramp is visual + an x-based forward-speed attenuation
  factor in the action term; see ``mdp.py`` and the export README);
* per-env layout randomization (station jitter, side offset, starting side
  pattern) behind a geometric feasibility check that rejects unsolvable layouts.

All numbers here are task-specific; the shared chassis/camera constants live in
``tasks/robomaster/common/constants.py`` and are reused, not duplicated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Stage-B model variants (kept independent of the original robomaster_s1.xml).
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
S1_V2_XML: Path = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v2.xml"
S1_V3_XML: Path = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v3.xml"
S1_V4_XML: Path = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v4_cad.xml"

#: Active model used by the Stage-B distillation / evaluation entry points.
#: Follows ``ROBOMASTER_MODEL`` (v1|v2|v3|v4, default v4 CAD) through the shared
#: asset registry, so a run can be rolled back with ``$env:ROBOMASTER_MODEL='v3'``.

# ── Corridor geometry ──────────────────────────────────────────────────────
HARD_ROBOT_RADIUS_M: float = 0.22
HARD_GOAL_X_M: float = 8.10
HARD_OBSTACLE_COUNT: int = 7
HARD_CORRIDOR_HALF_WIDTH_M: float = 0.66

#: Seven stations along +X (m); 1.05 m spacing keeps the robot-expanded discs
#: far enough apart that every feasible random layout leaves a slalom passage.
HARD_X_STATIONS: tuple[float, ...] = (
    1.05,
    2.10,
    3.15,
    4.20,
    5.25,
    6.30,
    7.35,
)
#: Canonical alternating side (+1 = +Y left, -1 = -Y right).
HARD_CANONICAL_SIDE_SIGNS: tuple[int, ...] = (1, -1, 1, -1, 1, -1, 1)

#: Side-offset randomization range (m) from the corridor centre line.
HARD_SIDE_OFFSET_RANGE: tuple[float, float] = (0.27, 0.33)
#: Station x jitter (+/- m) applied on top of the canonical stations.
HARD_X_JITTER_M: float = 0.05

#: Inner face of the visual side rails = centre limit + robot radius (m).
HARD_WALL_INNER_Y_M: float = HARD_CORRIDOR_HALF_WIDTH_M + HARD_ROBOT_RADIUS_M
HARD_WALL_THICKNESS_M: float = 0.05
HARD_WALL_HALF_HEIGHT_M: float = 0.075
HARD_WALL_X_RANGE: tuple[float, float] = (-0.35, HARD_GOAL_X_M + 0.45)

# ── Obstacle shapes / sizes (baked geometry + analytic collision disc) ──────
# Shapes: "cylinder" (round post / barrel) or "box" (rectangular crate / plate).
# The analytic clearance / collision model treats every obstacle as its
# circumscribed ground-plane disc (conservative, same convention as 4a).
#
# size tuple:
#   cylinder -> (radius, half_height, 0)
#   box      -> (half_x, half_y, half_z)
#: Canonical obstacle template per station (name, shape, size, palette index).
HARD_OBSTACLE_TEMPLATES: tuple[dict, ...] = (
    {"name": "post_orange", "shape": "cylinder", "size": (0.090, 0.300, 0.0), "color": 0},
    {"name": "crate_blue", "shape": "box", "size": (0.110, 0.130, 0.240), "color": 1},
    {"name": "plate_green", "shape": "box", "size": (0.100, 0.200, 0.200), "color": 2},
    {"name": "post_red", "shape": "cylinder", "size": (0.100, 0.280, 0.0), "color": 3},
    {"name": "crate_yellow", "shape": "box", "size": (0.110, 0.130, 0.220), "color": 4},
    {"name": "plate_purple", "shape": "box", "size": (0.100, 0.200, 0.180), "color": 5},
    {"name": "post_cyan", "shape": "cylinder", "size": (0.095, 0.260, 0.0), "color": 6},
)

#: Visible obstacle palette (rgba, alpha=1).  Per-env geom rgba editing is not
#: exposed by the shared warp render context (same limitation as 4b), so the
#: baked scene uses this multi-color palette and the per-env color variation is
#: carried by image-level color DR in the vision observation term (documented
#: honestly in the export README).
HARD_COLOR_PALETTE: tuple[tuple[float, float, float, float], ...] = (
    (0.95, 0.42, 0.10, 1.0),  # 0 orange
    (0.12, 0.42, 0.90, 1.0),  # 1 blue
    (0.12, 0.72, 0.30, 1.0),  # 2 green
    (0.88, 0.14, 0.14, 1.0),  # 3 red
    (0.98, 0.82, 0.10, 1.0),  # 4 yellow
    (0.55, 0.28, 0.80, 1.0),  # 5 purple
    (0.10, 0.78, 0.82, 1.0),  # 6 cyan
    (0.62, 0.42, 0.24, 1.0),  # 7 brown
)

# ── Equivalent ramp / undulation bands ─────────────────────────────────────
# The planar S1 model has no vertical / pitch DOF, so these bands are visual
# floor strips plus an x-smooth forward-speed attenuation ("uphill drag") applied
# in the action term.  They are placed on feasible path sections and kept mild
# enough that the task stays solvable and the timeout rate stays at zero.
#: ``(x_start, x_end, min_drag_factor)`` per band.
HARD_RAMP_BANDS: tuple[tuple[float, float, float], ...] = (
    (2.55, 3.35, 0.80),
    (5.55, 6.35, 0.80),
)
#: Cosine taper half-width at band edges (m) over which the drag ramps up/down.
HARD_RAMP_TAPER_M: float = 0.18

#: Goal strip marker (visual-only) across the corridor at ``HARD_GOAL_X_M``.
HARD_GOAL_LINE_NAME: str = "avoid_hard_goal_line"
HARD_GOAL_LINE_SIZE: tuple[float, float, float] = (
    0.025,
    HARD_WALL_INNER_Y_M,
    0.012,
)
HARD_GOAL_LINE_RGBA: tuple[float, float, float, float] = (0.10, 0.85, 0.35, 1.0)

HARD_COURSE_BODY_NAME: str = "avoid_hard_course"
HARD_COURSE_JOINT_NAMES: tuple[str, str] = ("avoid_hard_course_x", "avoid_hard_course_y")


def obstacle_collision_radius(shape: str, size: tuple[float, ...]) -> float:
    """Circumscribed ground-plane disc radius (m) of an obstacle template."""
    if shape == "cylinder":
        return float(size[0])
    if shape == "box":
        return float((size[0] ** 2 + size[1] ** 2) ** 0.5)
    raise ValueError(f"unsupported obstacle shape: {shape!r}")


HARD_OBSTACLE_RADII: tuple[float, ...] = tuple(
    obstacle_collision_radius(t["shape"], t["size"]) for t in HARD_OBSTACLE_TEMPLATES
)


@dataclass(frozen=True)
class HardObstacleSpec:
    """One baked obstacle template (world frame, +X forward, +Y left, +Z up)."""

    name: str
    shape: str
    pos: tuple[float, float, float]
    size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    collision_radius: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "collision_radius", obstacle_collision_radius(self.shape, self.size)
        )


def hard_obstacle_field() -> tuple[HardObstacleSpec, ...]:
    """Canonical baked obstacle specs on the canonical stations / sides."""
    out: list[HardObstacleSpec] = []
    for i, t in enumerate(HARD_OBSTACLE_TEMPLATES):
        y = HARD_CANONICAL_SIDE_SIGNS[i] * 0.30
        z = t["size"][2] if t["shape"] == "box" else t["size"][1]
        out.append(
            HardObstacleSpec(
                name=t["name"],
                shape=t["shape"],
                pos=(HARD_X_STATIONS[i], y, z),
                size=t["size"],
                rgba=HARD_COLOR_PALETTE[t["color"]],
            )
        )
    return tuple(out)


def canonical_xy() -> tuple[tuple[float, float], ...]:
    """Canonical obstacle centres ``(x, y)`` in the environment-local frame."""
    return tuple((float(ob.pos[0]), float(ob.pos[1])) for ob in hard_obstacle_field())


def obstacle_joint_names(index: int) -> tuple[str, str]:
    return (f"avoid_hard_obstacle_{index}_x", f"avoid_hard_obstacle_{index}_y")


def obstacle_geom_name(index: int) -> str:
    return f"avoid_hard_obstacle_{hard_obstacle_field()[index].name}"


__all__ = [
    "HARD_CANONICAL_SIDE_SIGNS",
    "HARD_COLOR_PALETTE",
    "HARD_CORRIDOR_HALF_WIDTH_M",
    "HARD_COURSE_BODY_NAME",
    "HARD_COURSE_JOINT_NAMES",
    "HARD_GOAL_LINE_NAME",
    "HARD_GOAL_LINE_RGBA",
    "HARD_GOAL_LINE_SIZE",
    "HARD_GOAL_X_M",
    "HARD_OBSTACLE_COUNT",
    "HARD_OBSTACLE_RADII",
    "HARD_OBSTACLE_TEMPLATES",
    "HARD_ROBOT_RADIUS_M",
    "HARD_RAMP_BANDS",
    "HARD_RAMP_TAPER_M",
    "HARD_SIDE_OFFSET_RANGE",
    "HARD_WALL_HALF_HEIGHT_M",
    "HARD_WALL_INNER_Y_M",
    "HARD_WALL_THICKNESS_M",
    "HARD_WALL_X_RANGE",
    "HARD_X_JITTER_M",
    "HARD_X_STATIONS",
    "HardObstacleSpec",
    "canonical_xy",
    "hard_obstacle_field",
    "obstacle_collision_radius",
    "obstacle_geom_name",
    "obstacle_joint_names",
]
