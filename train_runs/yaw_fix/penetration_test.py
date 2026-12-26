#!/usr/bin/env python3
"""True mesh-level penetration test of the gimbal against the chassis (CPU only).

MuJoCo's mj_geomDistance treats mesh geoms as convex hulls, which flags the CAD
seat recess as a false overlap.  This script instead works on the real triangle
meshes:

  * watertight chassis meshes are tested with a ray-parity inside test
    (tri_grid.TriGrid) on gimbal sample points (mesh vertices + face centroids);
    a point inside the closed chassis solid is a real interpenetration;
  * the penetration depth of an inside point is its distance to the dense
    chassis surface point cloud (scipy cKDTree, resolution reported);
  * min_surface_gap_m is the closest distance from any gimbal sample point to
    that same surface cloud, i.e. a proximity number that does not depend on
    hulls or on watertightness.

Non-watertight chassis meshes are reported but excluded from the inside test.

Usage:
  .venv-sim\\Scripts\\python.exe penetration_test.py --xml <path> --out <json> [--angles ...]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from datetime import datetime

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tri_grid import TriGrid  # noqa: E402

CHASSIS_BODIES = ("base_link", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")


def mesh_verts_faces(model, gid):
    mid = int(model.geom_dataid[gid])
    adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    fadr, fnum = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
    v = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
    f = np.asarray(model.mesh_face[fadr:fadr + fnum], dtype=np.int64).reshape(-1, 3)
    return v, f


def to_base(points, data, base_id):
    o = np.asarray(data.xpos[base_id], dtype=np.float64)
    r = np.asarray(data.xmat[base_id], dtype=np.float64).reshape(3, 3)
    return (points - o) @ r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--angles", default="0,30,60,90,120,150,180,210,240,270,300,330")
    ap.add_argument("--samples-per-mesh", type=int, default=120000)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    yaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")])
    yaw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")
    pitch_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_pitch_link")
    chassis_ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in CHASSIS_BODIES}

    gimbal, chassis = [], []
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        if int(model.geom_dataid[gid]) < 0 or int(model.geom_contype[gid]) != 0:
            continue  # visual meshes only
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
        if bid in (yaw_bid, pitch_bid):
            gimbal.append((gid, nm))
        elif bid in chassis_ids:
            chassis.append((gid, nm))

    chassis_meshes, cloud_parts = {}, []
    for gid, nm in chassis:
        v, f = mesh_verts_faces(model, gid)
        rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        vb = to_base(v @ rot.T + pos, data, base_id)
        m = trimesh.Trimesh(vertices=vb, faces=f, process=False)
        wt = bool(m.is_watertight)
        rec = {"watertight": wt, "faces": int(len(f))}
        if wt:
            rec["grid"] = TriGrid(vb[f])
        chassis_meshes[nm] = rec
        pts, _ = trimesh.sample.sample_surface(m, args.samples_per_mesh)
        cloud_parts.append(pts)
    cloud = np.vstack(cloud_parts)
    tree = cKDTree(cloud)
    ztop = float(cloud[:, 2].max())
    spacing = float(np.sqrt(0.3 / max(1, len(cloud))))  # rough mean spacing estimate

    # self-check of the inside test on the biggest watertight chassis mesh
    selfcheck = {}
    shell = chassis_meshes.get("base_shell_vis")
    if shell and shell["watertight"]:
        probe = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.12], [0.5, 0.0, 0.0]])
        flags = shell["grid"].inside(probe)
        selfcheck = {"probe_points_base_frame": probe.tolist(),
                     "inside_flags": [bool(x) for x in flags],
                     "expected": [True, False, False]}

    report = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "xml": str(args.xml),
        "chassis_meshes": {k: {"watertight": v["watertight"], "faces": v["faces"]}
                           for k, v in chassis_meshes.items()},
        "chassis_top_z_base_frame_m": round(ztop, 6),
        "surface_samples": int(len(cloud)),
        "surface_sample_mean_spacing_m": round(spacing, 6),
        "inside_test_selfcheck": selfcheck,
        "angles": [],
    }

    for deg in [float(x) for x in args.angles.split(",")]:
        t0 = time.time()
        data.qpos[:] = model.qpos0
        data.qpos[yaw_qadr] = math.radians(deg)
        mujoco.mj_forward(model, data)
        pts = []
        for gid, nm in gimbal:
            v, f = mesh_verts_faces(model, gid)
            rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
            vb = to_base(v @ rot.T + pos, data, base_id)
            pts.append(vb)
            pts.append(vb[f].mean(axis=1))
        P = np.vstack(pts)
        d, _ = tree.query(P, k=1)
        near_idx = np.nonzero(d < 0.06)[0]
        near = P[near_idx]
        per_mesh, inside_total, worst_depth, worst_pair = {}, 0, 0.0, None
        for nm, rec in chassis_meshes.items():
            if not rec["watertight"] or len(near) == 0:
                continue
            ins = rec["grid"].inside(near)
            n_in = int(ins.sum())
            if n_in:
                depth = float(d[near_idx][ins].max())
                per_mesh[nm] = {"n_inside": n_in, "max_depth_m": round(depth, 6)}
                inside_total += n_in
                if depth > worst_depth:
                    worst_depth, worst_pair = depth, nm
        report["angles"].append({
            "yaw_deg": deg,
            "n_gimbal_sample_points": int(len(P)),
            "min_surface_gap_m": round(float(d.min()), 6),
            "n_points_within_60mm": int(len(near)),
            "n_points_inside_chassis": inside_total,
            "max_penetration_depth_m": round(worst_depth, 6),
            "worst_chassis_mesh": worst_pair,
            "per_mesh": per_mesh,
            "wallclock_s": round(time.time() - t0, 2),
        })
        print(f"[pen] yaw {deg:6.1f}  gap={d.min()*1000:8.3f} mm  inside={inside_total:5d}  "
              f"depth={worst_depth*1000:7.3f} mm  ({time.time()-t0:.1f}s)", flush=True)

    worst = max(report["angles"], key=lambda r: r["max_penetration_depth_m"])
    report["summary"] = {
        "worst_penetration_depth_m": worst["max_penetration_depth_m"],
        "worst_yaw_deg": worst["yaw_deg"],
        "worst_chassis_mesh": worst["worst_chassis_mesh"],
        "any_penetration": any(r["n_points_inside_chassis"] > 0 for r in report["angles"]),
        "min_surface_gap_m": min(r["min_surface_gap_m"] for r in report["angles"]),
        "note": "inside test uses only watertight chassis meshes; depth is measured against a "
                "dense surface point cloud (see surface_sample_mean_spacing_m).",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selfcheck": selfcheck, **report["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
