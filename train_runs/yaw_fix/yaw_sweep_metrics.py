#!/usr/bin/env python3
"""Yaw-sweep clearance / penetration / envelope metrics for an S1 XML (CPU only).

For a full 360 deg yaw sweep (plus the joint's own +-270 deg range) it measures:
  * the yaw axis position and the gimbal centre of mass;
  * the orbit radius of the key material points (seat-ring centre, U-arm AABB
    centre, pitch pivot, gimbal COM);
  * the minimum signed distance between every gimbal geom and every chassis
    geom (visual CAD meshes AND collision primitives) via mj_geomDistance;
  * the swept AABB envelope of the whole gimbal over the sweep;
  * a vertex-to-vertex proximity number (scipy cKDTree) as a non-hull indicator.

Caveat, reported in the JSON: MuJoCo treats mesh geoms as their convex hull for
distance queries, so a negative hull distance is a conservative "possible
interpenetration" flag, not proof that the triangle meshes intersect.

Usage:
  .venv-sim\\Scripts\\python.exe yaw_sweep_metrics.py --xml <path> --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from datetime import datetime

import mujoco
import numpy as np

GIMBAL_BODIES = ("gimbal_yaw_link", "gimbal_pitch_link")
CHASSIS_BODIES = ("base_link", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")


def geom_verts_world(model, data, gid):
    mid = int(model.geom_dataid[gid])
    if mid < 0:
        return None
    adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    v = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    return v @ rot.T + np.asarray(data.geom_xpos[gid], dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--step-deg", type=float, default=2.0)
    ap.add_argument("--distmax", type=float, default=0.25)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)

    yaw_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    pitch_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    yaw_qadr = int(model.jnt_qposadr[yaw_jid])
    pitch_qadr = int(model.jnt_qposadr[pitch_jid])
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    yaw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")
    pitch_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_pitch_link")

    gimbal_geoms, chassis_geoms = [], []
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
        is_visual = int(model.geom_contype[gid]) == 0
        rec = (gid, name, is_visual)
        if bid in (yaw_bid, pitch_bid):
            gimbal_geoms.append(rec)
        elif bid in [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in CHASSIS_BODIES]:
            chassis_geoms.append(rec)

    # material points in the yaw-link frame, measured at the zero pose
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    yaw_o = np.asarray(data.xpos[yaw_bid], dtype=np.float64)
    yaw_r = np.asarray(data.xmat[yaw_bid], dtype=np.float64).reshape(3, 3)

    def local_of(world_pt):
        return yaw_r.T @ (np.asarray(world_pt, dtype=np.float64) - yaw_o)

    uarm_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "uarm_vis")
    uarm_w = geom_verts_world(model, data, uarm_gid)
    uarm_l = (uarm_w - yaw_o) @ yaw_r
    zmin = float(uarm_l[:, 2].min())
    seat_sel = uarm_l[(uarm_l[:, 2] >= zmin + 0.006) & (uarm_l[:, 2] <= zmin + 0.016)]
    a = np.column_stack([seat_sel[:, 0], seat_sel[:, 1], np.ones(len(seat_sel))])
    b = -(seat_sel[:, 0] ** 2 + seat_sel[:, 1] ** 2)
    sol = np.linalg.lstsq(a, b, rcond=None)[0]
    seat_c = np.array([-sol[0] / 2.0, -sol[1] / 2.0, zmin + 0.011])
    uarm_c = 0.5 * (uarm_l.min(axis=0) + uarm_l.max(axis=0))
    pitch_anchor_l = local_of(data.xanchor[pitch_jid])
    com_l = local_of(data.xipos[yaw_bid])
    head_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "turret_shell_vis")
    head_l = (geom_verts_world(model, data, head_gid) - yaw_o) @ yaw_r
    head_c = 0.5 * (head_l.min(axis=0) + head_l.max(axis=0))

    points = {
        "seat_ring_centre": seat_c,
        "uarm_aabb_centre": uarm_c,
        "pitch_pivot": pitch_anchor_l,
        "yaw_link_com": com_l,
        "turret_head_aabb_centre": head_c,
    }

    n_steps = int(round(360.0 / args.step_deg))
    angles = [i * args.step_deg for i in range(n_steps + 1)]
    fromto = np.zeros(6, dtype=np.float64)

    rows = []
    env_min = np.array([1e9, 1e9, 1e9])
    env_max = np.array([-1e9, -1e9, -1e9])
    t0 = time.time()
    for deg in angles:
        data.qpos[:] = model.qpos0
        data.qpos[yaw_qadr] = math.radians(deg)
        mujoco.mj_forward(model, data)
        yo = np.asarray(data.xpos[yaw_bid], dtype=np.float64)
        yr = np.asarray(data.xmat[yaw_bid], dtype=np.float64).reshape(3, 3)
        base_o = np.asarray(data.xpos[base_id], dtype=np.float64)
        base_r = np.asarray(data.xmat[base_id], dtype=np.float64).reshape(3, 3)
        axis_b = base_r.T @ (np.asarray(data.xanchor[yaw_jid], dtype=np.float64) - base_o)
        orbs = {}
        for k, p in points.items():
            w = yo + yr @ p
            pb = base_r.T @ (w - base_o)
            orbs[k] = float(math.hypot(pb[0] - axis_b[0], pb[1] - axis_b[1]))

        # distances
        best = {"visual": (1e9, None, None), "collision": (1e9, None, None)}
        for gid, gname, gvis in gimbal_geoms:
            for cid, cname, cvis in chassis_geoms:
                if gvis != cvis:
                    continue
                d = float(mujoco.mj_geomDistance(model, data, gid, cid, args.distmax, fromto))
                key = "visual" if gvis else "collision"
                if d < best[key][0]:
                    best[key] = (d, gname, cname)

        # envelope of the gimbal over the sweep (base frame)
        for gid, gname, gvis in gimbal_geoms:
            v = geom_verts_world(model, data, gid)
            if v is None:
                continue
            vb = (v - base_o) @ base_r
            env_min = np.minimum(env_min, vb.min(axis=0))
            env_max = np.maximum(env_max, vb.max(axis=0))

        rows.append({
            "yaw_deg": deg,
            "axis_base_xy_mm": [round(float(axis_b[0] * 1000), 3), round(float(axis_b[1] * 1000), 3)],
            "orbit_radius_mm": {k: round(v * 1000, 3) for k, v in orbs.items()},
            "min_dist_visual_m": round(best["visual"][0], 6),
            "min_dist_visual_pair": [best["visual"][1], best["visual"][2]],
            "min_dist_collision_m": round(best["collision"][0], 6),
            "min_dist_collision_pair": [best["collision"][1], best["collision"][2]],
        })
    elapsed = time.time() - t0

    vis = [r["min_dist_visual_m"] for r in rows]
    col = [r["min_dist_collision_m"] for r in rows]
    iv = int(np.argmin(vis))
    ic = int(np.argmin(col))

    # vertex-to-vertex proximity at the worst visual angle (non-hull indicator)
    prox = None
    try:
        from scipy.spatial import cKDTree
        data.qpos[:] = model.qpos0
        data.qpos[yaw_qadr] = math.radians(rows[iv]["yaw_deg"])
        mujoco.mj_forward(model, data)
        gv = np.vstack([geom_verts_world(model, data, g) for g, _, _ in gimbal_geoms
                        if geom_verts_world(model, data, g) is not None])
        cv = np.vstack([geom_verts_world(model, data, g) for g, _, _ in chassis_geoms
                        if geom_verts_world(model, data, g) is not None])
        tree = cKDTree(cv)
        d, _ = tree.query(gv, k=1)
        prox = {"yaw_deg": rows[iv]["yaw_deg"], "min_vertex_gap_m": round(float(d.min()), 6),
                "n_gimbal_verts": int(len(gv)), "n_chassis_verts": int(len(cv))}
    except Exception as e:  # noqa: BLE001
        prox = {"error": repr(e)}

    report = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "xml": str(args.xml),
        "mujoco_version": mujoco.__version__,
        "sweep_deg": [angles[0], angles[-1]],
        "sweep_step_deg": args.step_deg,
        "n_angles": len(angles),
        "sweep_wallclock_s": round(elapsed, 2),
        "yaw_joint_range_deg": [round(math.degrees(float(x)), 3) for x in model.jnt_range[yaw_jid]],
        "note_range": "the joint range is +-270 deg; the sweep is kinematic (qpos set directly), "
                      "so it covers the full 360 deg regardless of the limit",
        "material_points_yaw_link_frame_m": {k: [round(float(x), 6) for x in v] for k, v in points.items()},
        "max_orbit_radius_mm": {k: round(max(r["orbit_radius_mm"][k] for r in rows), 3) for k in points},
        "min_dist_visual": {
            "value_m": vis[iv], "yaw_deg": rows[iv]["yaw_deg"],
            "pair": rows[iv]["min_dist_visual_pair"],
            "penetration": bool(vis[iv] < 0.0),
        },
        "min_dist_collision": {
            "value_m": col[ic], "yaw_deg": rows[ic]["yaw_deg"],
            "pair": rows[ic]["min_dist_collision_pair"],
            "penetration": bool(col[ic] < 0.0),
        },
        "swept_envelope_base_frame_m": {
            "min": [round(float(x), 6) for x in env_min],
            "max": [round(float(x), 6) for x in env_max],
            "extent": [round(float(x), 6) for x in (env_max - env_min)],
        },
        "vertex_proximity_at_worst_visual_angle": prox,
        "caveat": "mj_geomDistance uses the convex hull of mesh geoms; a negative value "
                  "means the hulls overlap, which is a conservative flag, not proof of "
                  "triangle-mesh intersection. Collision geoms are the simplified boxes/"
                  "cylinders of the v5 model, not the CAD shell.",
        "per_angle": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "xml", "sweep_wallclock_s", "max_orbit_radius_mm", "min_dist_visual",
        "min_dist_collision", "swept_envelope_base_frame_m", "vertex_proximity_at_worst_visual_angle")},
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
