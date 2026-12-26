#!/usr/bin/env python3
"""Dump every gimbal-vs-chassis geom distance at a few yaw angles (debug/audit)."""
from __future__ import annotations

import argparse
import math
import pathlib

import mujoco
import numpy as np

CHASSIS = ("base_link", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, type=pathlib.Path)
    ap.add_argument("--angles", default="0,56,216")
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    yaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")])
    yaw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")
    pitch_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_pitch_link")
    chassis_ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in CHASSIS}
    gim, cha = [], []
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
        if bid in (yaw_bid, pitch_bid):
            gim.append((gid, nm, int(model.geom_contype[gid]) == 0))
        elif bid in chassis_ids:
            cha.append((gid, nm, int(model.geom_contype[gid]) == 0))
    fromto = np.zeros(6)
    for deg in [float(x) for x in args.angles.split(",")]:
        data.qpos[:] = model.qpos0
        data.qpos[yaw_qadr] = math.radians(deg)
        mujoco.mj_forward(model, data)
        rows = []
        for gid, gname, gvis in gim:
            for cid, cname, cvis in cha:
                if gvis != cvis:
                    continue
                d = float(mujoco.mj_geomDistance(model, data, gid, cid, 0.25, fromto))
                rows.append((d, gname, cname, "vis" if gvis else "col"))
        rows.sort()
        print(f"--- yaw {deg} deg : {len(rows)} pairs ---")
        for d, g, c, kind in rows[:8]:
            print(f"  {kind} {d*1000:9.3f} mm  {g} <-> {c}")
        print(f"  worst-collision: {[r for r in rows if r[3]=='col'][:3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
