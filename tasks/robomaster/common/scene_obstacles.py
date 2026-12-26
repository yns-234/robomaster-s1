"""Visual-only obstacle field for the Batch-3 camera / vision sandbox.

The field is a deterministic set of static MuJoCo geoms placed around the
single-environment spawn origin (environment 0 sits at ``(0, 0)``).  They are
*visual props only*:

  * ``contype=0 / conaffinity=0`` -- no collisions.  The planar S1 model has no
    wheel-floor contact either, so physics stays identical to the
    obstacle-free task; only the rendered scene changes.
  * geom group 2 -- included in the camera's ``enabled_geom_groups=(0, 1, 2)``
    and separable from robot / terrain geoms in segmentation renders.

The layout is deterministic and documented here so future vision tasks
(Batch 4: visual obstacle avoidance) can reuse the same field for rewards,
label generation or randomization.

Scope note: the field is defined once in world coordinates near the origin,
which matches environment 0 when ``num_envs == 1`` (the preview / replay
path).  With parallel training envs mjlab places robots on a grid via
``env_origins``; per-env obstacle randomization is a Batch-4 topic and is not
handled here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

# Geom group for obstacles (camera sees groups 0, 1, 2).
OBSTACLE_GEOM_GROUP: int = 2

_ORANGE = (0.95, 0.42, 0.10, 1.0)
_BLUE = (0.12, 0.42, 0.90, 1.0)
_GREEN = (0.12, 0.72, 0.30, 1.0)
_YELLOW = (0.98, 0.82, 0.10, 1.0)
_PURPLE = (0.55, 0.28, 0.80, 1.0)
_RED = (0.88, 0.14, 0.14, 1.0)
_CYAN = (0.10, 0.78, 0.82, 1.0)


@dataclass(frozen=True)
class ObstacleSpec:
    """One static visual obstacle (world frame, +X forward, +Y left, +Z up)."""

    name: str
    shape: str  # "box" or "cylinder"
    pos: tuple[float, float, float]  # geom centre
    size: tuple[float, float, float]  # box: half extents; cylinder: (radius, half_height, 0)
    rgba: tuple[float, float, float, float]

    def as_dict(self) -> dict:
        return asdict(self)


# Obstacles sit in a fan inside the camera's horizontal field of view
# (~113 deg at 16:9, i.e. +/-56.5 deg around +X) at distances 1.2-3.0 m.
# Boxes/cylinders rest on the floor (z=0), so centre z equals half height.
OBSTACLE_FIELD: tuple[ObstacleSpec, ...] = (
    ObstacleSpec(
        name="box_orange",
        shape="box",
        pos=(1.80, 0.00, 0.30),
        size=(0.20, 0.24, 0.30),
        rgba=_ORANGE,
    ),
    ObstacleSpec(
        name="cylinder_blue",
        shape="cylinder",
        pos=(1.50, -0.75, 0.28),
        size=(0.15, 0.28, 0.0),
        rgba=_BLUE,
    ),
    ObstacleSpec(
        name="box_green",
        shape="box",
        pos=(1.25, 0.85, 0.22),
        size=(0.16, 0.20, 0.22),
        rgba=_GREEN,
    ),
    ObstacleSpec(
        name="cylinder_yellow",
        shape="cylinder",
        pos=(2.90, 0.75, 0.36),
        size=(0.09, 0.36, 0.0),
        rgba=_YELLOW,
    ),
    ObstacleSpec(
        name="box_purple",
        shape="box",
        pos=(2.70, -0.85, 0.18),
        size=(0.20, 0.20, 0.18),
        rgba=_PURPLE,
    ),
    ObstacleSpec(
        name="cylinder_red",
        shape="cylinder",
        pos=(1.70, -1.45, 0.22),
        size=(0.12, 0.22, 0.0),
        rgba=_RED,
    ),
    ObstacleSpec(
        name="box_cyan",
        shape="box",
        pos=(2.20, 1.55, 0.26),
        size=(0.16, 0.16, 0.26),
        rgba=_CYAN,
    ),
)


def _geom_type(shape: str) -> mujoco.mjtGeom:
    if shape == "box":
        return mujoco.mjtGeom.mjGEOM_BOX
    if shape == "cylinder":
        return mujoco.mjtGeom.mjGEOM_CYLINDER
    raise ValueError(f"unsupported obstacle shape: {shape!r}")


def make_obstacle_spec_fn():
    """Return a ``SceneCfg.spec_fn`` that adds ``OBSTACLE_FIELD`` to the world."""

    def _add_obstacles(spec: mujoco.MjSpec) -> None:
        for ob in OBSTACLE_FIELD:
            spec.worldbody.add_geom(
                name=f"obstacle_{ob.name}",
                type=_geom_type(ob.shape),
                size=ob.size,
                pos=ob.pos,
                rgba=ob.rgba,
                contype=0,
                conaffinity=0,
                condim=1,
                group=OBSTACLE_GEOM_GROUP,
            )

    return _add_obstacles


def obstacle_field_dicts() -> list[dict]:
    """JSON-friendly description of the field (for preview metadata)."""
    return [ob.as_dict() for ob in OBSTACLE_FIELD]


# ---------------------------------------------------------------------------
# Batch-4 obstacle-avoidance field (robomaster.avoid, v2 "slalom corridor")
# ---------------------------------------------------------------------------
# v2 replaces the open scatter field (which allowed a wide detour around every
# obstacle) with a fenced corridor + alternating left/right obstacles:
#
#   * two visual side rails at y = +/- (AVOID_CORRIDOR_HALF_WIDTH_M + R_robot)
#     draw the corridor; the analytic out-of-bounds termination fires when the
#     robot centre leaves |y| <= AVOID_CORRIDOR_HALF_WIDTH_M (i.e. its disc
#     would touch the rail);
#   * five obstacles sit on x stations 0.95 / 1.65 / 2.35 / 3.05 / 3.65 m,
#     alternating at y = +0.28 (blocks the left side, pass on the right) and
#     y = -0.28 (blocks the right side, pass on the left).  For every obstacle
#     the gap between its outer edge and the rail is narrower than the robot
#     diameter, so the only way past is through the free half of the corridor
#     -- a mandatory zig-zag slalom;
#   * the green goal line spans the corridor at x = AVOID_GOAL_X_M (4.10 m).
#
# The canonical layout below is both the deterministic play/demo layout and the
# default spec positions baked into the compiled scene (so the viewer/video
# renders correctly even if the render path ignores per-world geom_pos).  The
# reset event in ``tasks.robomaster.common.mdp.avoid`` overwrites each world's
# ``geom_pos`` with a randomised slalom each episode during training.
#
# Collision / clearance maths treat every obstacle as a disc (circumscribed
# circle for boxes), which is conservative but cheap and vectorised.

AVOID_ROBOT_RADIUS_M: float = 0.22
AVOID_GOAL_X_M: float = 5.15
AVOID_OBSTACLE_COUNT: int = 5

#: Robot-centre lateral limit (m).  Leaving |y| > this is out of bounds.
AVOID_CORRIDOR_HALF_WIDTH_M: float = 0.62
#: Canonical obstacle stations along +X (m).  v2.5: 0.95 m spacing (was 0.70)
#: so adjacent obstacles' robot-expanded discs keep a >= ~0.22 m passage for
#: the slalom -- the old 0.70 m spacing left only 0-1.5 cm, making some
#: randomised layouts physically unsolvable.
AVOID_X_STATIONS: tuple[float, ...] = (0.90, 1.85, 2.80, 3.75, 4.70)
#: Canonical side of each obstacle (+1 = +Y left, -1 = -Y right), alternating.
AVOID_CANONICAL_SIDE_SIGNS: tuple[int, ...] = (1, -1, 1, -1, 1)
#: Canonical |y| offset of every obstacle from the corridor centre line (m).
AVOID_SIDE_OFFSET_M: float = 0.30

#: Inner face of the visual side rails = centre limit + robot radius (m).
AVOID_WALL_INNER_Y_M: float = AVOID_CORRIDOR_HALF_WIDTH_M + AVOID_ROBOT_RADIUS_M
AVOID_WALL_THICKNESS_M: float = 0.05
AVOID_WALL_HALF_HEIGHT_M: float = 0.075
AVOID_WALL_X_RANGE: tuple[float, float] = (-0.35, AVOID_GOAL_X_M + 0.45)
_RAIL_RGBA = (0.82, 0.84, 0.88, 1.0)

AVOID_OBSTACLE_FIELD: tuple[ObstacleSpec, ...] = (
    ObstacleSpec(
        name="box_orange",
        shape="box",
        pos=(AVOID_X_STATIONS[0], +AVOID_SIDE_OFFSET_M, 0.24),
        size=(0.16, 0.18, 0.24),
        rgba=_ORANGE,
    ),
    ObstacleSpec(
        name="cylinder_blue",
        shape="cylinder",
        pos=(AVOID_X_STATIONS[1], -AVOID_SIDE_OFFSET_M, 0.26),
        size=(0.15, 0.26, 0.0),
        rgba=_BLUE,
    ),
    ObstacleSpec(
        name="box_green",
        shape="box",
        pos=(AVOID_X_STATIONS[2], +AVOID_SIDE_OFFSET_M, 0.20),
        size=(0.15, 0.17, 0.20),
        rgba=_GREEN,
    ),
    ObstacleSpec(
        name="cylinder_red",
        shape="cylinder",
        pos=(AVOID_X_STATIONS[3], -AVOID_SIDE_OFFSET_M, 0.24),
        size=(0.16, 0.24, 0.0),
        rgba=_RED,
    ),
    ObstacleSpec(
        name="cylinder_yellow",
        shape="cylinder",
        pos=(AVOID_X_STATIONS[4], +AVOID_SIDE_OFFSET_M, 0.22),
        size=(0.18, 0.22, 0.0),
        rgba=_YELLOW,
    ),
)

#: Goal marker strip (visual-only) drawn across the corridor at ``AVOID_GOAL_X_M``.
AVOID_GOAL_LINE_NAME: str = "avoid_goal_line"
AVOID_GOAL_LINE_SIZE: tuple[float, float, float] = (
    0.025,
    AVOID_WALL_INNER_Y_M,
    0.012,
)
AVOID_GOAL_LINE_RGBA: tuple[float, float, float, float] = (0.10, 0.85, 0.35, 1.0)


def _make_wall_specs() -> tuple[ObstacleSpec, ...]:
    x0, x1 = AVOID_WALL_X_RANGE
    cx = 0.5 * (x0 + x1)
    hx = 0.5 * (x1 - x0)
    cy = AVOID_WALL_INNER_Y_M + 0.5 * AVOID_WALL_THICKNESS_M
    return (
        ObstacleSpec(
            name="wall_left",
            shape="box",
            pos=(cx, +cy, AVOID_WALL_HALF_HEIGHT_M),
            size=(hx, 0.5 * AVOID_WALL_THICKNESS_M, AVOID_WALL_HALF_HEIGHT_M),
            rgba=_RAIL_RGBA,
        ),
        ObstacleSpec(
            name="wall_right",
            shape="box",
            pos=(cx, -cy, AVOID_WALL_HALF_HEIGHT_M),
            size=(hx, 0.5 * AVOID_WALL_THICKNESS_M, AVOID_WALL_HALF_HEIGHT_M),
            rgba=_RAIL_RGBA,
        ),
    )


AVOID_WALL_SPECS: tuple[ObstacleSpec, ...] = _make_wall_specs()


def obstacle_collision_radius(spec: ObstacleSpec) -> float:
    """Circumscribed disc radius of an obstacle in the ground plane (m)."""
    if spec.shape == "box":
        return float((spec.size[0] ** 2 + spec.size[1] ** 2) ** 0.5)
    if spec.shape == "cylinder":
        return float(spec.size[0])
    raise ValueError(f"unsupported obstacle shape: {spec.shape!r}")


AVOID_OBSTACLE_RADII: tuple[float, ...] = tuple(
    obstacle_collision_radius(ob) for ob in AVOID_OBSTACLE_FIELD
)


def avoid_obstacle_geom_name(index: int) -> str:
    return f"avoid_obstacle_{AVOID_OBSTACLE_FIELD[index].name}"


AVOID_COURSE_BODY_NAME: str = "avoid_course"
AVOID_COURSE_JOINT_NAMES: tuple[str, str] = ("avoid_course_x", "avoid_course_y")


def avoid_obstacle_joint_names(index: int) -> tuple[str, str]:
    return (f"avoid_obstacle_{index}_x", f"avoid_obstacle_{index}_y")


def avoid_canonical_xy() -> tuple[tuple[float, float], ...]:
    """Canonical obstacle centres ``(x, y)`` in the environment-local frame."""
    return tuple((float(ob.pos[0]), float(ob.pos[1])) for ob in AVOID_OBSTACLE_FIELD)


def _add_slide_xy_joints(body, names: tuple[str, str]) -> None:
    """Add two passive world-axis slide joints (x, y) to a visual prop body."""
    for axis, name in zip(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), names):
        joint = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE)
        joint.axis = np.asarray(axis, dtype=float).reshape(3, 1)
        joint.limited = False


def make_avoid_spec_fn():
    """Return a ``SceneCfg.spec_fn`` adding obstacles + rails + goal strip.

    Each prop is attached to its own passive slide-joint body instead of the
    static worldbody, so its pose lives in ``qpos``.  That lets every parallel
    environment carry its own randomised slalom course in the live 3D viewer
    (the viewer copies each environment's ``qpos``) without touching the
    viewer library.  The prop geometry is visual-only (``contype=0``).
    """

    def _add_avoid_field(spec: mujoco.MjSpec) -> None:
        course = spec.worldbody.add_body(name=AVOID_COURSE_BODY_NAME)
        _add_slide_xy_joints(course, AVOID_COURSE_JOINT_NAMES)
        for wall in AVOID_WALL_SPECS:
            course.add_geom(
                name=f"avoid_{wall.name}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=wall.size,
                pos=wall.pos,
                rgba=wall.rgba,
                contype=0,
                conaffinity=0,
                condim=1,
                group=OBSTACLE_GEOM_GROUP,
            )
        course.add_geom(
            name=AVOID_GOAL_LINE_NAME,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=AVOID_GOAL_LINE_SIZE,
            pos=(AVOID_GOAL_X_M, 0.0, AVOID_GOAL_LINE_SIZE[2]),
            rgba=AVOID_GOAL_LINE_RGBA,
            contype=0,
            conaffinity=0,
            condim=1,
            group=OBSTACLE_GEOM_GROUP,
        )
        for i, ob in enumerate(AVOID_OBSTACLE_FIELD):
            body = spec.worldbody.add_body(name=f"avoid_obstacle_body_{i}")
            _add_slide_xy_joints(body, avoid_obstacle_joint_names(i))
            body.add_geom(
                name=avoid_obstacle_geom_name(i),
                type=_geom_type(ob.shape),
                size=ob.size,
                pos=(0.0, 0.0, ob.pos[2]),
                rgba=ob.rgba,
                contype=0,
                conaffinity=0,
                condim=1,
                group=OBSTACLE_GEOM_GROUP,
            )

    return _add_avoid_field


def avoid_obstacle_field_dicts() -> list[dict]:
    """JSON-friendly description of the avoid templates (incl. collision radius)."""
    return [
        {**ob.as_dict(), "collision_radius": round(obstacle_collision_radius(ob), 4)}
        for ob in AVOID_OBSTACLE_FIELD
    ]


def avoid_wall_field_dicts() -> list[dict]:
    """JSON-friendly description of the visual corridor rails."""
    return [wall.as_dict() for wall in AVOID_WALL_SPECS]


__all__ = [
    "AVOID_CANONICAL_SIDE_SIGNS",
    "AVOID_CORRIDOR_HALF_WIDTH_M",
    "AVOID_COURSE_BODY_NAME",
    "AVOID_COURSE_JOINT_NAMES",
    "AVOID_GOAL_LINE_NAME",
    "AVOID_GOAL_LINE_RGBA",
    "AVOID_GOAL_LINE_SIZE",
    "AVOID_GOAL_X_M",
    "AVOID_OBSTACLE_COUNT",
    "AVOID_OBSTACLE_FIELD",
    "AVOID_OBSTACLE_RADII",
    "AVOID_ROBOT_RADIUS_M",
    "AVOID_SIDE_OFFSET_M",
    "AVOID_WALL_HALF_HEIGHT_M",
    "AVOID_WALL_INNER_Y_M",
    "AVOID_WALL_SPECS",
    "AVOID_WALL_THICKNESS_M",
    "AVOID_WALL_X_RANGE",
    "AVOID_X_STATIONS",
    "OBSTACLE_FIELD",
    "OBSTACLE_GEOM_GROUP",
    "ObstacleSpec",
    "avoid_canonical_xy",
    "avoid_obstacle_field_dicts",
    "avoid_obstacle_geom_name",
    "avoid_obstacle_joint_names",
    "avoid_wall_field_dicts",
    "make_avoid_spec_fn",
    "make_obstacle_spec_fn",
    "obstacle_collision_radius",
    "obstacle_field_dicts",
]