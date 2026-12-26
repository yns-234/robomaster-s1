"""Scene spec builder for ``robomaster.vision_avoid_hard`` (Stage B hard course).

Builds the fenced corridor, goal strip, two visual ramp bands and the seven
staggered obstacles.  Every prop rides its own passive slide-joint body so its
pose lives in ``qpos``; the reset event in :mod:`mdp` writes each parallel
environment's own randomized slalom course, which the live viewer then draws
per environment.  Props are visual-only (``contype=0 / conaffinity=0``);
collision / clearance / boundary are analytic in the MDP terms.

The ramp bands are visual floor strips.  Their equivalent uphill drag is applied
in the action term (see :mod:`mdp`); this module only draws them.
"""

from __future__ import annotations

import mujoco

from .constants import (
    HARD_GOAL_LINE_NAME,
    HARD_GOAL_LINE_RGBA,
    HARD_GOAL_LINE_SIZE,
    HARD_GOAL_X_M,
    HARD_RAMP_BANDS,
    HARD_WALL_HALF_HEIGHT_M,
    HARD_WALL_INNER_Y_M,
    HARD_WALL_THICKNESS_M,
    HARD_WALL_X_RANGE,
    HARD_COURSE_BODY_NAME,
    HARD_COURSE_JOINT_NAMES,
    hard_obstacle_field,
    obstacle_joint_names,
)

OBSTACLE_GEOM_GROUP: int = 2

_RAIL_RGBA = (0.82, 0.84, 0.88, 1.0)
_RAMP_RGBA = (0.86, 0.62, 0.30, 0.55)
_RAMP_EDGE_RGBA = (0.70, 0.45, 0.18, 0.75)


def _geom_type(shape: str) -> mujoco.mjtGeom:
    if shape == "box":
        return mujoco.mjtGeom.mjGEOM_BOX
    if shape == "cylinder":
        return mujoco.mjtGeom.mjGEOM_CYLINDER
    raise ValueError(f"unsupported obstacle shape: {shape!r}")


def _add_slide_xy_joints(body, names: tuple[str, str]) -> None:
    for axis, name in zip(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), names):
        joint = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE)
        joint.axis = __import__("numpy").asarray(axis, dtype=float).reshape(3, 1)
        joint.limited = False


def make_hard_spec_fn():
    """Return a ``SceneCfg.spec_fn`` adding the hard course to the world."""

    def _add_course(spec: mujoco.MjSpec) -> None:
        course = spec.worldbody.add_body(name=HARD_COURSE_BODY_NAME)
        _add_slide_xy_joints(course, HARD_COURSE_JOINT_NAMES)

        # Side rails (visual).  Analytic out-of-bounds uses the centre limit.
        x0, x1 = HARD_WALL_X_RANGE
        cx = 0.5 * (x0 + x1)
        hx = 0.5 * (x1 - x0)
        cy = HARD_WALL_INNER_Y_M + 0.5 * HARD_WALL_THICKNESS_M
        for side in (+1.0, -1.0):
            course.add_geom(
                name=f"avoid_hard_wall_{'left' if side > 0 else 'right'}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(hx, 0.5 * HARD_WALL_THICKNESS_M, HARD_WALL_HALF_HEIGHT_M),
                pos=(cx, side * cy, HARD_WALL_HALF_HEIGHT_M),
                rgba=_RAIL_RGBA,
                contype=0,
                conaffinity=0,
                condim=1,
                group=OBSTACLE_GEOM_GROUP,
            )

        # Goal strip.
        course.add_geom(
            name=HARD_GOAL_LINE_NAME,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=HARD_GOAL_LINE_SIZE,
            pos=(HARD_GOAL_X_M, 0.0, HARD_GOAL_LINE_SIZE[2]),
            rgba=HARD_GOAL_LINE_RGBA,
            contype=0,
            conaffinity=0,
            condim=1,
            group=OBSTACLE_GEOM_GROUP,
        )

        # Visual ramp / undulation bands on the feasible path (flat tinted
        # strips; no z DOF in this planar model -- see README limitations).
        for bi, (xa, xb, _drag) in enumerate(HARD_RAMP_BANDS):
            mx = 0.5 * (xa + xb)
            hx = 0.5 * (xb - xa)
            course.add_geom(
                name=f"avoid_hard_ramp_{bi}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(hx, HARD_WALL_INNER_Y_M, 0.006),
                pos=(mx, 0.0, 0.006),
                rgba=_RAMP_RGBA,
                contype=0,
                conaffinity=0,
                condim=1,
                group=OBSTACLE_GEOM_GROUP,
            )
            # Two edge stripes suggest a slope crest/valley without 3D geometry.
            for ex, edge in ((xa, _RAMP_EDGE_RGBA), (xb, _RAMP_EDGE_RGBA)):
                course.add_geom(
                    name=f"avoid_hard_ramp_{bi}_edge_{'a' if ex == xa else 'b'}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(0.015, HARD_WALL_INNER_Y_M, 0.008),
                    pos=(ex, 0.0, 0.008),
                    rgba=edge,
                    contype=0,
                    conaffinity=0,
                    condim=1,
                    group=OBSTACLE_GEOM_GROUP,
                )

        # Seven obstacles, each on its own slide-joint body.
        field = hard_obstacle_field()
        for i, ob in enumerate(field):
            body = spec.worldbody.add_body(name=f"avoid_hard_obstacle_body_{i}")
            _add_slide_xy_joints(body, obstacle_joint_names(i))
            body.add_geom(
                name=f"avoid_hard_obstacle_{ob.name}",
                type=_geom_type(ob.shape),
                size=ob.size,
                pos=(0.0, 0.0, ob.pos[2]),
                rgba=ob.rgba,
                contype=0,
                conaffinity=0,
                condim=1,
                group=OBSTACLE_GEOM_GROUP,
            )

    return _add_course


__all__ = ["make_hard_spec_fn", "OBSTACLE_GEOM_GROUP"]
