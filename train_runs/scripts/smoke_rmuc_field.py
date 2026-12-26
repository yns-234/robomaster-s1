"""Smoke test for the official-battlefield (RMUC) scenes + the hard contact rule.

Checks, on real MuJoCo models (no rendering needed):
  1. every RMUC scene compiles and contains the expected obstacle geoms;
  2. an OPEN-LOOP straight drive (no policy, no walls) drifts / hits something, and the
     episode is terminated as FAILED on the first obstacle contact;
  3. the moving props now follow their commanded sinusoid precisely (this is what an
     obstacle predictor needs);
  4. the chassis self-correction layers reduce the drift when enabled.

Run:  python train_runs/scripts/smoke_rmuc_field.py --out train_runs/rmuc_smoke.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
sys.path.insert(0, str(REPO / "tools" / "robomaster" / "world_track_phys"))
sys.path.insert(0, str(REPO / "tools" / "robomaster" / "world_track"))
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import phys_scenes_v2 as ps  # noqa: E402


def mover_tracking(lane, steps=300):
    """RMS / max error between each prop's commanded sinusoid and its real position."""
    out = []
    bodies = [mujoco.mj_name2id(lane.model, mujoco.mjtObj.mjOBJ_BODY, f"mover_{i}")
              for i in range(len(lane.mover_specs))]
    base = [lane.data.xpos[b].copy() for b in bodies]
    errs = [[] for _ in bodies]
    for _ in range(steps):
        lane.step(np.zeros(5, dtype=np.float32))
        for i, b in enumerate(bodies):
            spec = lane.mover_specs[i]
            cmd = spec.amp * math.sin(2 * math.pi * spec.freq * lane.t_sim + spec.phase)
            act = lane.data.qpos[lane.model.jnt_qposadr[
                mujoco.mj_name2id(lane.model, mujoco.mjtObj.mjOBJ_JOINT, f"mover_{i}_j")]]
            errs[i].append(float(act - cmd))
    for i, e in enumerate(errs):
        e = np.asarray(e)
        out.append({"mover": i, "rms_m": float(np.sqrt(np.mean(e ** 2))),
                    "max_m": float(np.abs(e).max()),
                    "amp_m": float(lane.mover_specs[i].amp)})
    return out


def drive(lane, action, steps=300):
    """Open-loop rollout; returns drift / progress / fail info."""
    lane.reset()
    st0 = lane.driver.body_state(lane.data)
    x0, y0, yaw0 = st0["x"], st0["y"], st0["yaw"]
    first_fail = None
    for k in range(steps):
        _, _, done, info = lane.step(np.asarray(action, dtype=np.float32))
        if info.get("failed") and first_fail is None:
            first_fail = k
        if done:
            break
    st = lane.driver.body_state(lane.data)
    return {
        "steps": lane.step_count,
        "failed": bool(first_fail is not None),
        "first_fail_step": first_fail,
        "dx_m": float(st["x"] - x0), "dy_m": float(st["y"] - y0),
        "dyaw_deg": float(math.degrees(ps.SceneV2Lane._wrap(st["yaw"] - yaw0))),
        "progress_m": float(lane.total_progress),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="train_runs/rmuc_smoke.json")
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    report = {"scenes": {}, "layers": {}}
    for sid in (101, 102, 103):
        cfg = ps.get_scene_v2(sid)
        lane = ps.SceneV2Lane(cfg, seed=7, render_camera=False)
        obstacles = [mujoco.mj_id2name(lane.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                     for g in range(lane.model.ngeom)]
        obstacles = [n for n in obstacles if n.startswith("wall_")]
        entry = {
            "key": cfg.key, "title": cfg.title,
            "ngeom": int(lane.model.ngeom), "n_obstacle_geoms": len(obstacles),
            "obstacles": obstacles,
            "terminate_on_contact": bool(cfg.terminate_on_contact),
            "mover_tracking": mover_tracking(lane, steps=args.steps),
        }
        # open-loop straight drive: must fail on the first obstacle contact
        entry["open_loop_straight"] = drive(lane, [0.6, 0.0, 0.0, 0.0, 0.0], args.steps)
        report["scenes"][str(sid)] = entry
        print(f"[scene {sid}] {cfg.key}: {entry['n_obstacle_geoms']} obstacle geoms, "
              f"straight drive -> failed={entry['open_loop_straight']['failed']} "
              f"at step {entry['open_loop_straight']['first_fail_step']}, "
              f"mover rms={[round(m['rms_m'], 4) for m in entry['mover_tracking']]}")

    # chassis layers on the open field (scene 102 has no high ground in the way of y=0)
    for name, guard, hold in (("baseline", "0", "0"), ("guard+hold", "1", "1")):
        os.environ["ROBOMASTER_CHASSIS_GUARD"] = guard
        os.environ["ROBOMASTER_HEADING_HOLD"] = hold
        cfg = ps.get_scene_v2(102)
        lane = ps.SceneV2Lane(cfg, seed=7, render_camera=False)
        res = drive(lane, [0.6, 0.0, 0.0, 0.0, 0.0], args.steps)
        report["layers"][name] = res
        print(f"[layers {name}] dx={res['dx_m']:.3f} dy={res['dy_m']:+.4f} "
              f"dyaw={res['dyaw_deg']:+.3f} failed={res['failed']}")
    os.environ["ROBOMASTER_CHASSIS_GUARD"] = "0"
    os.environ["ROBOMASTER_HEADING_HOLD"] = "0"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
