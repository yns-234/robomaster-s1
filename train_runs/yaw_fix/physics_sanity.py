#!/usr/bin/env python3
"""Physics sanity rollout for an S1 XML (CPU only, no window, no rendering).

Checks that the model is still a valid, stable simulation after the yaw-axis
change: it settles on the floor, the yaw/pitch position actuators track a
command, and the state stays finite.

Usage:
  .venv-sim\\Scripts\\python.exe physics_sanity.py --xml <path> --out <json>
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


def add_floor(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    txt = src.read_text(encoding="utf-8")
    mesh_dir = (src.parent / "meshes_v4").as_posix()
    txt = txt.replace('meshdir="meshes_v4"', f'meshdir="{mesh_dir}"', 1)
    floor = ('    <geom name="sanity_floor" type="plane" pos="0 0 0" size="5 5 0.05" '
             'rgba="0.2 0.3 0.4 1" contype="1" conaffinity="1" friction="1.0 0.005 0.0001"/>\n')
    txt = txt.replace("<worldbody>", "<worldbody>\n" + floor, 1)
    dst.write_text(txt, encoding="utf-8")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--settle-steps", type=int, default=600)
    ap.add_argument("--track-steps", type=int, default=900)
    args = ap.parse_args()

    work = args.out.parent / f"_sanity_{args.xml.stem}.xml"
    add_floor(args.xml, work)
    model = mujoco.MjModel.from_xml_path(str(work))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)

    yaw_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    pitch_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    yaw_qadr = int(model.jnt_qposadr[yaw_jid])
    pitch_qadr = int(model.jnt_qposadr[pitch_jid])
    yaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gyaw")
    pitch_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gpitch")
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    yaw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")

    t0 = time.time()
    for _ in range(args.settle_steps):
        mujoco.mj_step(model, data)
    settle = {
        "steps": args.settle_steps,
        "base_height_m": round(float(data.xpos[base_bid][2]), 6),
        "base_tilt_deg": round(float(math.degrees(math.acos(max(-1.0, min(1.0, float(
            data.xmat[base_bid].reshape(3, 3)[2, 2])))))), 4),
        "qpos_finite": bool(np.all(np.isfinite(data.qpos))),
        "qvel_finite": bool(np.all(np.isfinite(data.qvel))),
        "max_abs_qvel": round(float(np.max(np.abs(data.qvel))), 6),
        "ncon": int(data.ncon),
    }

    target_yaw = math.radians(60.0)
    target_pitch = math.radians(10.0)
    errs = []
    for i in range(args.track_steps):
        data.ctrl[yaw_aid] = target_yaw
        data.ctrl[pitch_aid] = target_pitch
        mujoco.mj_step(model, data)
        if i % 100 == 99:
            errs.append({
                "step": i + 1,
                "yaw_deg": round(math.degrees(float(data.qpos[yaw_qadr])), 4),
                "yaw_err_deg": round(math.degrees(target_yaw - float(data.qpos[yaw_qadr])), 4),
                "pitch_deg": round(math.degrees(float(data.qpos[pitch_qadr])), 4),
            })
    track = {
        "steps": args.track_steps,
        "target_yaw_deg": 60.0,
        "target_pitch_deg": 10.0,
        "samples": errs,
        "final_yaw_err_deg": errs[-1]["yaw_err_deg"] if errs else None,
        "qpos_finite": bool(np.all(np.isfinite(data.qpos))),
        "qvel_finite": bool(np.all(np.isfinite(data.qvel))),
        "yaw_within_joint_range": bool(model.jnt_range[yaw_jid][0] <= data.qpos[yaw_qadr]
                                      <= model.jnt_range[yaw_jid][1]),
    }
    rep = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "xml": str(args.xml),
        "mujoco_version": mujoco.__version__,
        "timestep": float(model.opt.timestep),
        "wallclock_s": round(time.time() - t0, 2),
        "settle": settle,
        "track": track,
        "gimbal_yaw_link_world_pos_after_track_m": [round(float(x), 6) for x in data.xpos[yaw_bid]],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
