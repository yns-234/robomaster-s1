#!/usr/bin/env python3
"""Forward-kinematics probe for the RoboMaster S1 gimbal (Stage A/C sign lock).

Loads the S1 XML directly with MuJoCo (no mjlab/torch), sets ``gimbal_yaw`` /
``gimbal_pitch`` qpos to a few combos, runs ``mj_kinematics`` and reports the
gimbal pitch-link body-frame +X axis in world coordinates.

Sign conventions being verified (chassis frame: +X forward, +Y left, +Z up):

* ``gimbal_yaw`` hinge axis +Z: positive angle should turn the head toward +Y
  (left), so the forward vector gains a positive Y component.
* ``gimbal_pitch`` hinge axis +Y: positive angle rotates the head about +Y.
  Per the XML actuator ctrlrange (pitch -20 deg .. +35 deg) and right-hand
  rule, positive pitch should tilt the head *downward*: forward vector Z < 0.

Run (repo root, .venv-sim):
    python tools/robomaster/probe_gimbal_kinematics.py
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1.xml"


def _forward(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> np.ndarray:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise RuntimeError(f"body {body_name!r} not found")
    # body rotation matrix columns are the body axes in world frame.
    return data.xmat[bid].reshape(3, 3)[:, 0].copy()


def _set_joint(model, data, jname: str, value: float) -> None:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid < 0:
        raise RuntimeError(f"joint {jname!r} not found")
    adr = model.jnt_qposadr[jid]
    data.qpos[adr] = value


def main() -> None:
    spec = mujoco.MjSpec.from_file(str(XML))
    model = spec.compile()
    data = mujoco.MjData(model)

    cases = [
        ("yaw=0, pitch=0", 0.0, 0.0),
        ("yaw=+0.6 (left), pitch=0", 0.6, 0.0),
        ("yaw=-0.6 (right), pitch=0", -0.6, 0.0),
        ("yaw=0, pitch=+0.30 (down per +Y)", 0.0, 0.30),
        ("yaw=0, pitch=-0.30 (up per -Y)", 0.0, -0.30),
    ]

    print(f"XML: {XML}")
    print(f"{'case':34s}  forward X (world)        fwd_y   fwd_z   verdict")
    for label, yaw, pitch in cases:
        mujoco.mj_resetData(model, data)
        _set_joint(model, data, "gimbal_yaw", yaw)
        _set_joint(model, data, "gimbal_pitch", pitch)
        mujoco.mj_kinematics(model, data)
        fwd = _forward(model, data, "gimbal_pitch_link")
        fy, fz = float(fwd[1]), float(fwd[2])
        verdict = ""
        if abs(yaw) > 1e-6:
            verdict = "OK left(+Y)" if (yaw > 0 and fy > 0) or (yaw < 0 and fy < 0) else "SIGN MISMATCH"
        else:
            verdict = "OK down(-Z)" if (pitch > 0 and fz < 0) or (pitch < 0 and fz > 0) else "SIGN MISMATCH"
        print(f"{label:34s}  ({fwd[0]:+.3f},{fwd[1]:+.3f},{fwd[2]:+.3f})  {fy:+.3f}  {fz:+.3f}  {verdict}")

    # Pitch joint range from XML / constants sanity printout.
    yaw_mech = math.degrees(model.jnt_range[model.joint("gimbal_yaw").id][1])
    print("\nXML joint ranges (deg):")
    for j in ("gimbal_yaw", "gimbal_pitch"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        lo, hi = model.jnt_range[jid]
        print(f"  {j:14s} [{math.degrees(lo):+7.2f}, {math.degrees(hi):+7.2f}]")
    print("\nActuator ctrlrange (deg):")
    for a in ("act_gyaw", "act_gpitch"):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        lo, hi = model.actuator_ctrlrange[aid]
        print(f"  {a:12s} [{math.degrees(lo):+7.2f}, {math.degrees(hi):+7.2f}]")


if __name__ == "__main__":
    main()
