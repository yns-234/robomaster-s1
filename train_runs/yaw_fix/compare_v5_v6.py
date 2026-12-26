#!/usr/bin/env python3
"""Zero-pose equivalence audit of two S1 XMLs (v5 baseline vs v6 yaw-fix variant).

Checks that the ONLY difference is the gimbal_yaw joint anchor: every geom's
zero-pose AABB, every body inertial, every joint range/damping, every actuator
and every sensor must be identical.  Also emits a text diff of the two files.

Usage:
  .venv-sim\\Scripts\\python.exe compare_v5_v6.py --a <v5.xml> --b <v6.xml> --out <json>
"""
from __future__ import annotations

import argparse
import difflib
import json
import pathlib
from datetime import datetime

import mujoco
import numpy as np


def geom_aabb(model, data, gid):
    mid = int(model.geom_dataid[gid])
    if mid < 0:
        pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        size = np.asarray(model.geom_size[gid], dtype=np.float64)
        rot = np.abs(np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3))
        half = rot @ size
        return pos - half, pos + half
    adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    v = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    w = v @ rot.T + np.asarray(data.geom_xpos[gid], dtype=np.float64)
    return w.min(axis=0), w.max(axis=0)


def snapshot(xml: pathlib.Path):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    geoms = {}
    for gid in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
        lo, hi = geom_aabb(model, data, gid)
        geoms[nm] = {"min": lo, "max": hi,
                     "contype": int(model.geom_contype[gid]),
                     "group": int(model.geom_group[gid])}
    bodies = {}
    for bid in range(model.nbody):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body{bid}"
        bodies[nm] = {
            "mass": float(model.body_mass[bid]),
            "ipos": np.asarray(model.body_ipos[bid], dtype=np.float64),
            "inertia": np.asarray(model.body_inertia[bid], dtype=np.float64),
            "pos": np.asarray(model.body_pos[bid], dtype=np.float64),
            "xpos0": np.asarray(data.xpos[bid], dtype=np.float64),
        }
    joints = {}
    for jid in range(model.njnt):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"jnt{jid}"
        joints[nm] = {
            "type": int(model.jnt_type[jid]),
            "axis": np.asarray(model.jnt_axis[jid], dtype=np.float64),
            "pos": np.asarray(model.jnt_pos[jid], dtype=np.float64),
            "anchor0": np.asarray(data.xanchor[jid], dtype=np.float64),
            "range": np.asarray(model.jnt_range[jid], dtype=np.float64),
            "damping": float(model.dof_damping[model.jnt_dofadr[jid]]),
            "armature": float(model.dof_armature[model.jnt_dofadr[jid]]),
            "limited": int(model.jnt_limited[jid]),
        }
    acts = {}
    for aid in range(model.nu):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"act{aid}"
        acts[nm] = {
            "trnid": [int(x) for x in model.actuator_trnid[aid]],
            "gainprm": np.asarray(model.actuator_gainprm[aid], dtype=np.float64),
            "biasprm": np.asarray(model.actuator_biasprm[aid], dtype=np.float64),
            "ctrlrange": np.asarray(model.actuator_ctrlrange[aid], dtype=np.float64),
            "forcerange": np.asarray(model.actuator_forcerange[aid], dtype=np.float64),
        }
    sensors = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) or f"sensor{i}"
               for i in range(model.nsensor)]
    return {
        "model": model, "data": data,
        "counts": {"nbody": int(model.nbody), "ngeom": int(model.ngeom), "njnt": int(model.njnt),
                   "nu": int(model.nu), "nq": int(model.nq), "nv": int(model.nv),
                   "nsensor": int(model.nsensor),
                   "total_mass_kg": float(mujoco.mj_getTotalmass(model))},
        "geoms": geoms, "bodies": bodies, "joints": joints, "actuators": acts,
        "sensors": sensors,
        "geom_names": list(geoms.keys()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=pathlib.Path)
    ap.add_argument("--b", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    A, B = snapshot(args.a), snapshot(args.b)
    rep: dict = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "a": str(args.a), "b": str(args.b),
        "counts_a": A["counts"], "counts_b": B["counts"],
        "counts_identical": A["counts"] == B["counts"],
        "geom_names_identical": A["geom_names"] == B["geom_names"],
        "sensors_identical": A["sensors"] == B["sensors"],
    }

    max_geom = 0.0
    worst_geom = None
    for nm in A["geom_names"]:
        if nm not in B["geoms"]:
            continue
        d = float(max(np.max(np.abs(A["geoms"][nm]["min"] - B["geoms"][nm]["min"])),
                      np.max(np.abs(A["geoms"][nm]["max"] - B["geoms"][nm]["max"]))))
        if d > max_geom:
            max_geom, worst_geom = d, nm
    rep["zero_pose_geom_aabb_max_delta_m"] = max_geom
    rep["zero_pose_geom_aabb_worst"] = worst_geom
    rep["zero_pose_geometry_identical"] = bool(max_geom < 1e-9)

    body_diff = {}
    for nm, ba in A["bodies"].items():
        bb = B["bodies"].get(nm)
        if bb is None:
            body_diff[nm] = "missing in b"
            continue
        for key in ("mass", "ipos", "inertia", "pos", "xpos0"):
            da = float(np.max(np.abs(np.atleast_1d(ba[key]) - np.atleast_1d(bb[key]))))
            if da > 1e-12:
                body_diff.setdefault(nm, {})[key] = da
    rep["body_differences"] = body_diff

    joint_diff = {}
    for nm, ja in A["joints"].items():
        jb = B["joints"].get(nm)
        if jb is None:
            joint_diff[nm] = "missing in b"
            continue
        for key in ("axis", "pos", "anchor0", "range", "damping", "armature", "limited", "type"):
            va, vb = ja[key], jb[key]
            da = float(np.max(np.abs(np.atleast_1d(va) - np.atleast_1d(vb))))
            if da > 1e-12:
                joint_diff.setdefault(nm, {})[key] = {
                    "a": np.atleast_1d(va).tolist(), "b": np.atleast_1d(vb).tolist(), "delta": da}
    rep["joint_differences"] = joint_diff

    act_diff = {}
    for nm, aa in A["actuators"].items():
        ab = B["actuators"].get(nm)
        if ab is None:
            act_diff[nm] = "missing in b"
            continue
        for key in ("trnid", "gainprm", "biasprm", "ctrlrange", "forcerange"):
            da = float(np.max(np.abs(np.atleast_1d(aa[key]) - np.atleast_1d(ab[key]))))
            if da > 1e-12:
                act_diff.setdefault(nm, {})[key] = da
    rep["actuator_differences"] = act_diff

    ta = args.a.read_text(encoding="utf-8").splitlines()
    tb = args.b.read_text(encoding="utf-8").splitlines()
    diff = [l for l in difflib.unified_diff(ta, tb, fromfile=str(args.a), tofile=str(args.b), n=0)]
    rep["text_diff_lines"] = diff

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in (
        "counts_identical", "geom_names_identical", "sensors_identical",
        "zero_pose_geom_aabb_max_delta_m", "zero_pose_geometry_identical",
        "body_differences", "joint_differences", "actuator_differences")},
        ensure_ascii=False, indent=2))
    print("--- text diff (non-comment) ---")
    for l in diff:
        if l.startswith(("+++", "---", "@@")):
            continue
        print(l)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
