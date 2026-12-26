#!/usr/bin/env python3
"""Measure the gimbal yaw axis vs. the gimbal's own geometric centre / COM.

Read-only: loads an S1 XML, never writes to it.  All numbers are measured from
the compiled MuJoCo model (mesh vertices transformed into the gimbal_yaw_link
body frame at the zero pose), not from comments.

Usage:
  .venv-sim\\Scripts\\python.exe measure_yaw_axis.py --xml <path> --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from datetime import datetime

import mujoco
import numpy as np


def geom_verts_world(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> np.ndarray:
    mid = int(model.geom_dataid[gid])
    adr = int(model.mesh_vertadr[mid])
    num = int(model.mesh_vertnum[mid])
    v = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    return v @ rot.T + np.asarray(data.geom_xpos[gid], dtype=np.float64)


def to_body_frame(verts: np.ndarray, data: mujoco.MjData, bid: int) -> np.ndarray:
    o = np.asarray(data.xpos[bid], dtype=np.float64)
    r = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
    return (verts - o) @ r  # == r.T @ (v-o) per row


def circle_fit(xy: np.ndarray) -> tuple[float, float, float]:
    a = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
    b = -(xy[:, 0] ** 2 + xy[:, 1] ** 2)
    sol = np.linalg.lstsq(a, b, rcond=None)[0]
    cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
    rad = math.sqrt(max(0.0, cx * cx + cy * cy - sol[2]))
    return float(cx), float(cy), float(rad)


def aabb(v: np.ndarray) -> dict:
    return {
        "min": v.min(axis=0).round(6).tolist(),
        "max": v.max(axis=0).round(6).tolist(),
        "center": (0.5 * (v.min(axis=0) + v.max(axis=0))).round(6).tolist(),
        "extent": (v.max(axis=0) - v.min(axis=0)).round(6).tolist(),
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
    pitch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_pitch_link")
    yaw_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    pitch_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")

    report: dict = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "xml": str(args.xml),
        "mujoco_version": mujoco.__version__,
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
    }

    # ---- axis / body frames (base frame, zero pose) -------------------------
    base_pos = np.asarray(data.xpos[base_id], dtype=np.float64)
    base_rot = np.asarray(data.xmat[base_id], dtype=np.float64).reshape(3, 3)
    yaw_pos = np.asarray(data.xpos[yaw_id], dtype=np.float64)
    yaw_rot = np.asarray(data.xmat[yaw_id], dtype=np.float64).reshape(3, 3)
    anchor = np.asarray(data.xanchor[yaw_jid], dtype=np.float64)
    axis_w = np.asarray(data.xaxis[yaw_jid], dtype=np.float64)
    anchor_b = base_rot.T @ (anchor - base_pos)
    axis_b = base_rot.T @ axis_w
    report["yaw_axis"] = {
        "anchor_world_m": anchor.round(6).tolist(),
        "anchor_base_frame_m": anchor_b.round(6).tolist(),
        "axis_base_frame": axis_b.round(6).tolist(),
        "yaw_body_origin_base_frame_m": (base_rot.T @ (yaw_pos - base_pos)).round(6).tolist(),
        "joint_range_rad": [float(x) for x in model.jnt_range[yaw_jid]],
        "joint_damping": float(model.dof_damping[model.jnt_dofadr[yaw_jid]]),
        "body_pos_in_parent_m": np.asarray(model.body_pos[yaw_id], dtype=np.float64).round(9).tolist(),
        "joint_pos_in_body_m": np.asarray(model.jnt_pos[yaw_jid], dtype=np.float64).round(9).tolist(),
    }

    # ---- geometry of the yaw-rotating assembly, in the yaw-link frame ------
    yaw_body_geoms, pitch_body_geoms = [], []
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
        if int(model.geom_dataid[gid]) < 0:
            continue  # primitive
        if bid == yaw_id:
            yaw_body_geoms.append((name, gid))
        elif bid == pitch_id:
            pitch_body_geoms.append((name, gid))

    def cloud_in_yaw_frame(gid: int) -> np.ndarray:
        return to_body_frame(geom_verts_world(model, data, gid), data, yaw_id)

    geoms_out = {}
    for name, gid in yaw_body_geoms + pitch_body_geoms:
        v = cloud_in_yaw_frame(gid)
        geoms_out[name] = {
            "body": "gimbal_yaw_link" if gid in [g for _, g in yaw_body_geoms] else "gimbal_pitch_link",
            "nvert": int(len(v)),
            "aabb_yaw_frame_m": aabb(v),
            "vertex_centroid_yaw_frame_m": v.mean(axis=0).round(6).tolist(),
        }
    report["geoms_in_yaw_frame"] = geoms_out

    uarm = cloud_in_yaw_frame(dict(yaw_body_geoms)["uarm_vis"])
    pitch_cloud = np.vstack([cloud_in_yaw_frame(g) for _, g in pitch_body_geoms])
    assembly = np.vstack([uarm, pitch_cloud])

    # bottom seat-ring slice of the U-arm (the part that actually sits on the
    # chassis turntable): vertices within a few mm of the mesh bottom
    zmin = float(uarm[:, 2].min())
    slices = {}
    for tol_mm in (1.0, 2.0, 3.0, 5.0):
        sel = uarm[uarm[:, 2] <= zmin + tol_mm / 1000.0]
        if len(sel) < 8:
            continue
        cx, cy, rad = circle_fit(sel[:, :2])
        r = np.hypot(sel[:, 0] - cx, sel[:, 1] - cy)
        slices[f"{tol_mm:.1f}mm"] = {
            "nvert": int(len(sel)),
            "z_min_m": round(zmin, 6),
            "centroid_xy_m": [round(float(sel[:, 0].mean()), 6), round(float(sel[:, 1].mean()), 6)],
            "circle_fit_center_xy_m": [round(cx, 6), round(cy, 6)],
            "circle_fit_radius_m": round(rad, 6),
            "radius_min_max_m": [round(float(r.min()), 6), round(float(r.max()), 6)],
            "xy_extent_m": [round(float(sel[:, 0].max() - sel[:, 0].min()), 6),
                            round(float(sel[:, 1].max() - sel[:, 1].min()), 6)],
        }
    report["uarm_bottom_slice"] = slices

    def center_summary(v: np.ndarray) -> dict:
        bb = aabb(v)
        c = np.asarray(bb["center"], dtype=np.float64)
        off = np.array([c[0] - anchor_b[0], c[1] - anchor_b[1]])
        return {
            "aabb_yaw_frame_m": bb,
            "vertex_centroid_yaw_frame_m": v.mean(axis=0).round(6).tolist(),
            "aabb_center_minus_axis_xy_m": [round(float(off[0]), 6), round(float(off[1]), 6)],
            "aabb_center_offset_from_axis_mm": round(float(np.hypot(*off) * 1000.0), 3),
        }

    report["uarm_only"] = center_summary(uarm)
    report["pitch_turret_only"] = center_summary(pitch_cloud)
    report["yaw_rotating_assembly"] = center_summary(assembly)

    # ---- centres of mass (base frame) --------------------------------------
    def body_com(bid: int) -> np.ndarray:
        return base_rot.T @ (np.asarray(data.xipos[bid], dtype=np.float64) - base_pos)

    com_yaw = body_com(yaw_id)
    com_pitch = body_com(pitch_id)
    m_yaw = float(model.body_mass[yaw_id])
    m_pitch = float(model.body_mass[pitch_id])
    com_all = (com_yaw * m_yaw + com_pitch * m_pitch) / (m_yaw + m_pitch)
    report["com"] = {
        "yaw_link": {"mass_kg": m_yaw, "com_base_frame_m": com_yaw.round(6).tolist(),
                     "offset_from_axis_xy_mm": round(float(math.hypot(
                         com_yaw[0] - anchor_b[0], com_yaw[1] - anchor_b[1]) * 1000.0), 3)},
        "pitch_link": {"mass_kg": m_pitch, "com_base_frame_m": com_pitch.round(6).tolist(),
                       "offset_from_axis_xy_mm": round(float(math.hypot(
                           com_pitch[0] - anchor_b[0], com_pitch[1] - anchor_b[1]) * 1000.0), 3)},
        "gimbal_combined": {"mass_kg": m_yaw + m_pitch, "com_base_frame_m": com_all.round(6).tolist(),
                            "offset_from_axis_xy_mm": round(float(math.hypot(
                                com_all[0] - anchor_b[0], com_all[1] - anchor_b[1]) * 1000.0), 3)},
        "total_mass_kg": round(float(mujoco.mj_getTotalmass(model)), 6),
    }

    # ---- pitch pivot, for reference ---------------------------------------
    p_anchor = np.asarray(data.xanchor[pitch_jid], dtype=np.float64)
    report["pitch_axis"] = {
        "anchor_base_frame_m": (base_rot.T @ (p_anchor - base_pos)).round(6).tolist(),
        "joint_range_rad": [float(x) for x in model.jnt_range[pitch_jid]],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "axis_anchor_base_m": report["yaw_axis"]["anchor_base_frame_m"],
        "uarm_aabb_center_offset_mm": report["uarm_only"]["aabb_center_offset_from_axis_mm"],
        "turret_aabb_center_offset_mm": report["pitch_turret_only"]["aabb_center_offset_from_axis_mm"],
        "assembly_aabb_center_offset_mm": report["yaw_rotating_assembly"]["aabb_center_offset_from_axis_mm"],
        "uarm_bottom_slice": {k: {"center": v["circle_fit_center_xy_m"], "r": v["circle_fit_radius_m"],
                                  "n": v["nvert"]} for k, v in slices.items()},
        "com_offsets_mm": {k: v["offset_from_axis_xy_mm"] for k, v in report["com"].items()
                           if isinstance(v, dict)},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
