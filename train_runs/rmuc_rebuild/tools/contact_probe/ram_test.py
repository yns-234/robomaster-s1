"""Ram tests: drive the S1 straight into real field geometry and measure penetration.

For every target the robot is teleported to a start pose facing the obstacle, then driven
at full forward speed. Every physics step the robot<->field contacts are inspected, so the
reported maximum penetration depth is a real measurement (no sampling gaps).

Headless only (no viewer, no GPU). Output: JSON report.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REBUILD = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REBUILD / "tools" / "integrate"))

import contact_probe as cp  # noqa: E402  (reuse bootstrap / robot subtree helpers)

SIM_DT = 0.002
DECIMATION = 25
VX_MAX = 0.50

# (name, start_x, start_y, yaw_rad, expected_obstacle_substring)
RAMS = [
    ("fence_north", 2.0, 6.6, math.pi / 2, "fence"),
    ("fence_east", 12.8, 3.0, 0.0, "fence"),
    ("central_platform", -6.0, 0.0, 0.0, "central_platform"),
    ("central_ramp_pos", 2.0, 5.0, math.pi, "central_ramp_pos"),
    ("flyramp", 0.0, 7.0, -math.pi / 2, "flyramp_body"),
    ("trap_high_red", -9.5, 2.9, math.pi / 2, "trap_red"),
    ("road_bumps", -1.6, -6.85, 0.0, "road_bump"),
    ("fort_red", -8.0, 1.0, math.pi / 2, "fort_red"),
    ("base_red", -12.8, -2.2, math.pi / 2, "base_red"),
    ("radar_column_red", -12.2, 6.4, math.pi, "radar_red"),
]


def build(sid: int):
    cp._bootstrap(cp.DEFAULT_JUMPER_ROOT)
    import phys_scenes_v2 as PS
    cfg = PS.get_scene_v2(sid)
    model, data, track, meta = PS.build_scene_v2_model(cfg, attach_robot=True)
    return cfg, model, data, track, meta


def set_pose(data, meta, x, y, yaw, z=0.0731):
    qa = meta["root_qadr"]
    data.qpos[qa + 0] = x
    data.qpos[qa + 1] = y
    data.qpos[qa + 2] = z
    data.qpos[qa + 3] = math.cos(0.5 * yaw)
    data.qpos[qa + 4] = 0.0
    data.qpos[qa + 5] = 0.0
    data.qpos[qa + 6] = math.sin(0.5 * yaw)
    va = meta["root_vadr"]
    data.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(model_ref[0], data)


model_ref = [None]



def field_bounds(model, data, gid):
    """World-space AABB of a field geom (mesh vertices when it is a mesh)."""
    if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            return None, None
        vadr = int(model.mesh_vertadr[mid]); vnum = int(model.mesh_vertnum[mid])
        V = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=float)
    else:
        hs = np.asarray(model.geom_aabb[gid][3:], dtype=float)
        V = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                     dtype=float) * hs
    R = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
    p = np.asarray(data.geom_xpos[gid], dtype=float)
    W = V @ R.T + p
    return W.min(axis=0), W.max(axis=0)


def run_ram(name, sx, sy, yaw, expect, cfg, model, data, meta, robot_gids, field_gids,
            steps=150, embed_steps=5):
    model_ref[0] = model
    set_pose(data, meta, sx, sy, yaw)
    # settle 50 physics steps without driving
    for _ in range(50):
        mujoco.mj_step(model, data)
    start = (float(data.qpos[meta["root_qadr"]]), float(data.qpos[meta["root_qadr"] + 1]))

    min_dist_obstacle = 0.0
    min_dist_ground = 0.0
    worst_pair = None
    touched = set()
    embed_run: dict[tuple[int, int], int] = {}
    embed_events = 0
    deep_events = 0
    deep_run: dict[tuple[int, int], int] = {}
    deep_persist_events = 0
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    for step in range(steps):
        for _ in range(DECIMATION):
            meta["driver"].apply(data, VX_MAX, 0.0, 0.0)
            mujoco.mj_step(model, data)
            for ci in range(int(data.ncon)):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                r1, r2 = g1 in robot_gids, g2 in robot_gids
                if r1 == r2:
                    continue
                other = g2 if r1 else g1
                if other not in field_gids:
                    continue
                d = float(c.dist)
                oname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or str(other)
                if other == floor_gid:
                    min_dist_ground = min(min_dist_ground, d)
                    continue
                touched.add(oname)
                if d < min_dist_obstacle:
                    min_dist_obstacle = d
                    worst_pair = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM,
                                                    g1 if r1 else g2) or "?", oname)
                key = (g1, g2)
                if d < 0.0:
                    embed_run[key] = embed_run.get(key, 0) + 1
                    if embed_run[key] == embed_steps:
                        embed_events += 1
                    if d < -0.005:
                        deep_events += 1
                else:
                    embed_run[key] = 0
                if d < -0.001:
                    deep_run[key] = deep_run.get(key, 0) + 1
                    if deep_run[key] == embed_steps:
                        deep_persist_events += 1
                else:
                    deep_run[key] = 0
    end = (float(data.qpos[meta["root_qadr"]]), float(data.qpos[meta["root_qadr"] + 1]))
    end_z = float(data.qpos[meta["root_qadr"] + 2])
    # --- tunnel-through / stuck-inside checks against the touched obstacle bounds --- #
    # Bounds come from the real geometry (mesh vertices for mesh geoms, local AABB
    # corners otherwise). A "through" verdict additionally requires lateral overlap
    # with the obstacle and that the robot is still below the obstacle top, so that
    # driving past an obstacle sideways or climbing a ramp is not mis-flagged.
    dirx, diry = math.cos(yaw), math.sin(yaw)
    inside: list[str] = []
    through: list[str] = []
    for oname in sorted(touched):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, oname)
        if gid < 0:
            continue
        lo, hi = field_bounds(model, data, gid)
        if lo is None:
            continue
        if (lo[0] + 0.02 < end[0] < hi[0] - 0.02 and lo[1] + 0.02 < end[1] < hi[1] - 0.02
                and end_z + 0.02 < hi[2]):
            inside.append(oname)
        corners = [(cx, cy) for cx in (lo[0], hi[0]) for cy in (lo[1], hi[1])]
        proj = [cx * dirx + cy * diry for cx, cy in corners]
        perp = [-cx * diry + cy * dirx for cx, cy in corners]
        p0 = start[0] * dirx + start[1] * diry
        p1 = end[0] * dirx + end[1] * diry
        q1 = -end[0] * diry + end[1] * dirx
        lateral_ok = min(perp) - 0.15 <= q1 <= max(perp) + 0.15
        if lateral_ok and p0 < min(proj) - 0.05 and p1 > max(proj) + 0.15 and end_z + 0.05 < hi[2]:
            through.append(oname)
    return {
        "ram": name,
        "start_xy": [round(start[0], 3), round(start[1], 3)],
        "end_xy": [round(end[0], 3), round(end[1], 3)],
        "end_z_m": round(end_z, 4),
        "travel_m": round(math.hypot(end[0] - start[0], end[1] - start[1]), 3),
        "expected_obstacle": expect,
        "obstacles_touched": sorted(touched),
        "hit_expected": any(expect in t for t in touched),
        "max_penetration_obstacle_mm": round(-min_dist_obstacle * 1000.0, 4),
        "max_penetration_ground_mm": round(-min_dist_ground * 1000.0, 4),
        "worst_pair": worst_pair,
        "persistent_embedding_events": embed_events,
        "deep_penetration_events": deep_events,
        "persistent_beyond_1mm_events": deep_persist_events,
        "ended_inside_obstacle": inside,
        "passed_through": through,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=101)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg, model, data, track, meta = build(args.scene)
    root_body, robot_bodies = cp.robot_subtree(model)
    robot_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in robot_bodies}
    field_gids = {g for g in range(model.ngeom) if g not in robot_gids}

    results = []
    for name, sx, sy, yaw, expect in RAMS:
        results.append(run_ram(name, sx, sy, yaw, expect, cfg, model, data, meta,
                               robot_gids, field_gids, steps=args.steps))
        r = results[-1]
        print(f"[ram] {name:20s} hit={r['hit_expected']} "
              f"pen_obstacle={r['max_penetration_obstacle_mm']} mm "
              f"pen_ground={r['max_penetration_ground_mm']} mm "
              f"embed={r['persistent_embedding_events']} deep={r['deep_penetration_events']} through={r['passed_through']} endz={r['end_z_m']:.3f} "
              f"travel={r['travel_m']} m touched={r['obstacles_touched'][:3]}")

    worst = max((r["max_penetration_obstacle_mm"] for r in results), default=0.0)
    verdict = "PASS"
    reasons = []
    if worst >= 1.0:
        verdict = "FAIL"
        reasons.append("obstacle_penetration_ge_1mm")
    if any(r["persistent_beyond_1mm_events"] for r in results):
        verdict = "FAIL"
        reasons.append("persistent_embedding_beyond_1mm")
    if any(r["deep_penetration_events"] for r in results):
        verdict = "FAIL"
        reasons.append("deep_penetration")
    if any(r["passed_through"] for r in results):
        verdict = "FAIL"
        reasons.append("tunnelled_through_obstacle")

    report = {
        "scene": args.scene,
        "steps_per_ram": args.steps,
        "verdict": verdict,
        "fail_reasons": reasons,
        "worst_obstacle_penetration_mm": worst,
        "rams": results,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ram] verdict={verdict} worst_obstacle_penetration={worst} mm reasons={reasons}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

