#!/usr/bin/env python3
"""Slice analysis of the U-arm bottom (gimbal seat) and the chassis top seat.

Read-only.  Prints, for a series of z slices (in the gimbal_yaw_link frame and
in the base_link frame), the point-cloud statistics that decide where the yaw
axis should sit.

Usage:
  .venv-sim\\Scripts\\python.exe analyze_seat_slices.py --xml <path> --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import mujoco
import numpy as np


def geom_verts_world(model, data, gid):
    mid = int(model.geom_dataid[gid])
    adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    v = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    return v @ rot.T + np.asarray(data.geom_xpos[gid], dtype=np.float64)


def to_frame(verts, data, bid):
    o = np.asarray(data.xpos[bid], dtype=np.float64)
    r = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
    return (verts - o) @ r


def circle_fit(xy):
    a = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
    b = -(xy[:, 0] ** 2 + xy[:, 1] ** 2)
    sol = np.linalg.lstsq(a, b, rcond=None)[0]
    cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
    rad = math.sqrt(max(0.0, cx * cx + cy * cy - sol[2]))
    resid = np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - rad)
    return float(cx), float(cy), float(rad), float(resid.max())


def slice_stats(v, z_lo, z_hi):
    sel = v[(v[:, 2] >= z_lo) & (v[:, 2] <= z_hi)]
    if len(sel) < 8:
        return None
    cx, cy, rad, resid = circle_fit(sel[:, :2])
    r_axis = np.hypot(sel[:, 0], sel[:, 1])
    return {
        "z_range_m": [round(z_lo, 5), round(z_hi, 5)],
        "nvert": int(len(sel)),
        "centroid_xy_m": [round(float(sel[:, 0].mean()), 5), round(float(sel[:, 1].mean()), 5)],
        "circle_fit_center_xy_m": [round(cx, 5), round(cy, 5)],
        "circle_fit_radius_m": round(rad, 5),
        "circle_fit_max_resid_m": round(resid, 5),
        "radius_from_axis_min_max_m": [round(float(r_axis.min()), 5), round(float(r_axis.max()), 5)],
        "xy_min_m": [round(float(sel[:, 0].min()), 5), round(float(sel[:, 1].min()), 5)],
        "xy_max_m": [round(float(sel[:, 0].max()), 5), round(float(sel[:, 1].max()), 5)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    yaw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")

    def verts(name):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        return geom_verts_world(model, data, gid)

    uarm = to_frame(verts("uarm_vis"), data, yaw_id)          # yaw-link frame
    base_shell = to_frame(verts("base_shell_vis"), data, base_id)
    base_trim = to_frame(verts("base_trim_vis"), data, base_id)

    out = {"xml": str(args.xml)}

    # U-arm bottom slices (yaw-link frame; axis at x=y=0)
    uarm_slices = []
    z0 = float(uarm[:, 2].min())
    for i in range(0, 24):
        lo, hi = z0 + i * 0.002, z0 + (i + 1) * 0.002
        s = slice_stats(uarm, lo, hi)
        if s:
            uarm_slices.append(s)
    out["uarm_slices_yaw_frame"] = uarm_slices

    # chassis top slices near the turntable (base frame)
    base_all = np.vstack([base_shell, base_trim])
    ztop = float(base_all[:, 2].max())
    base_slices = []
    for i in range(0, 12):
        lo, hi = ztop - (i + 1) * 0.002, ztop - i * 0.002
        s = slice_stats(base_all, lo, hi)
        if s:
            base_slices.append(s)
    out["chassis_top_slices_base_frame"] = base_slices
    out["chassis_top_z_base_frame_m"] = round(ztop, 5)
    out["gimbal_yaw_body_origin_in_base_frame_m"] = [0.0, 0.0, 0.035]

    # radial histogram of the lowest 3 mm of the U-arm about the current axis
    low = uarm[uarm[:, 2] <= z0 + 0.003]
    r = np.hypot(low[:, 0], low[:, 1])
    hist, edges = np.histogram(r, bins=12, range=(0.0, 0.06))
    out["uarm_low3mm_radius_hist"] = {
        "bin_edges_m": [round(float(e), 4) for e in edges],
        "counts": [int(h) for h in hist],
    }
    ang = np.degrees(np.arctan2(low[:, 1], low[:, 0]))
    ahist, aedges = np.histogram(ang, bins=12, range=(-180, 180))
    out["uarm_low3mm_angle_hist"] = {
        "bin_edges_deg": [round(float(e), 1) for e in aedges],
        "counts": [int(h) for h in ahist],
    }

    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("== U-arm bottom slices (yaw-link frame, axis at x=y=0) ==")
    for s in uarm_slices[:14]:
        print(f"z {s['z_range_m'][0]*1000:6.1f}-{s['z_range_m'][1]*1000:6.1f} mm  n={s['nvert']:5d}  "
              f"fit_c=({s['circle_fit_center_xy_m'][0]*1000:7.2f},{s['circle_fit_center_xy_m'][1]*1000:7.2f}) mm  "
              f"R={s['circle_fit_radius_m']*1000:6.2f} mm resid={s['circle_fit_max_resid_m']*1000:5.2f}  "
              f"r_axis=[{s['radius_from_axis_min_max_m'][0]*1000:5.1f},{s['radius_from_axis_min_max_m'][1]*1000:5.1f}]")
    print("== chassis top slices (base frame) ==")
    for s in base_slices[:8]:
        print(f"z {s['z_range_m'][0]*1000:7.1f}-{s['z_range_m'][1]*1000:7.1f} mm  n={s['nvert']:5d}  "
              f"fit_c=({s['circle_fit_center_xy_m'][0]*1000:7.2f},{s['circle_fit_center_xy_m'][1]*1000:7.2f}) mm  "
              f"R={s['circle_fit_radius_m']*1000:6.2f} mm resid={s['circle_fit_max_resid_m']*1000:5.2f}")
    print("== uarm lowest-3mm radius hist (about current axis) ==")
    print(out["uarm_low3mm_radius_hist"])
    print("== uarm lowest-3mm angle hist (deg about current axis) ==")
    print(out["uarm_low3mm_angle_hist"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
