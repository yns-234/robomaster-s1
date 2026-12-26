"""Verify the two chassis self-correction layers on a CLEAN open field.

Tests (no policy involved - this is the low-level controller only):
  A. weak motor: wheel 0 delivers 15 % less speed than commanded. Does the integral trim
     keep the chassis going straight, or does it pull to one side?
  B. posture: the robot spawns 0.30 m off the line with a 0.50 rad heading error. Does the
     heading-hold layer bring it back (strafe + yaw), or does it drive off diagonally?
  C. slippery floor: mu 0.25 with an aggressive strafe. Does the guard scale the command
     down instead of spinning the wheels?

Run:  python train_runs/scripts/probe_chassis_layers.py --out train_runs/chassis_layers.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
for p in (REPO / "tools" / "robomaster" / "world_track_phys",
          REPO / "tools" / "robomaster" / "world_track", REPO):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import phys_scenes_v2 as ps  # noqa: E402


class WeakWheelMotor:
    """Fake motor model: one wheel delivers `scale` of the commanded speed."""

    def __init__(self, wheel: int = 0, scale: float = 0.85) -> None:
        self.wheel = wheel
        self.scale = scale

    def update(self, w_targets):
        w = np.array(w_targets, dtype=np.float64)
        w[self.wheel] *= self.scale
        return w

    def randomize(self):
        pass


def clean_cfg(sid: int = 102):
    cfg = ps.get_scene_v2(sid)
    cfg.movers = []
    cfg.field_obstacles = [o for o in cfg.field_obstacles if o["name"] == "base_red"]
    cfg.terminate_on_contact = False   # measure the whole rollout, report hits separately
    return cfg


def rollout(lane, action, steps=300, spawn_s=0.3, yaw_off=0.0, d_off=0.0, action_fn=None):
    lane.reset(spawn_s=spawn_s)
    # manual pose override for the posture test
    qa = lane.root_qadr
    if yaw_off or d_off:
        x0, y0, tx, ty = lane.track.point(spawn_s)
        lane.data.qpos[qa + 0] = x0 - ty * d_off
        lane.data.qpos[qa + 1] = y0 + tx * d_off
        lane.data.qpos[qa + 6] = math.sin(0.5 * yaw_off)
        lane.data.qpos[qa + 3] = math.cos(0.5 * yaw_off)
        import mujoco
        mujoco.mj_forward(lane.model, lane.data)
    st0 = lane.driver.body_state(lane.data)
    hits = 0
    err_sq = []
    for k in range(steps):
        a = action_fn(k) if action_fn is not None else action
        _, _, done, info = lane.step(np.asarray(a, dtype=np.float32))
        hits += int(bool(info.get("hit_wall")))
        st_k = lane.driver.body_state(lane.data)
        a_np = np.asarray(a, dtype=np.float64)
        vx_des = a_np[0] * (0.50 if a_np[0] >= 0 else 0.36)
        vy_des = a_np[1] * 0.40
        err_sq.append((st_k["vby"] - vy_des) ** 2)
        if done:
            break
    st = lane.driver.body_state(lane.data)
    s_end, d_end = lane.track.project(st["x"], st["y"])
    return {
        "steps": int(lane.step_count),
        "dx_m": float(st["x"] - st0["x"]),
        "dy_m": float(st["y"] - st0["y"]),
        "d_end_m": float(d_end),
        "yaw_end_deg": float(math.degrees(ps.SceneV2Lane._wrap(st["yaw"]))),
        "yaw_err_end_deg": float(math.degrees(ps.SceneV2Lane._wrap(-st["yaw"]))),
        "progress_m": float(lane.total_progress),
        "wall_hit_steps": hits,
        "vy_track_rms": float(np.sqrt(np.mean(err_sq))) if err_sq else 0.0,
        "guard": dict(getattr(lane, "last_cg", {}) or {}),
        "hold": dict(getattr(lane, "last_hh", {}) or {}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="train_runs/chassis_layers.json")
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    report = {}

    for tag, guard, hold in (("off", "0", "0"), ("on", "1", "1"), ("guard_only", "1", "0")):
        os.environ["ROBOMASTER_CHASSIS_GUARD"] = guard
        os.environ["ROBOMASTER_HEADING_HOLD"] = hold
        entry = {}

        # A) weak motor
        cfg = clean_cfg()
        lane = ps.SceneV2Lane(cfg, seed=7, render_camera=False)
        lane.driver.motor_model = WeakWheelMotor(wheel=0, scale=0.85)
        entry["A_weak_motor"] = rollout(lane, [0.6, 0.0, 0.0, 0.0, 0.0], args.steps)

        # B) posture: 0.30 m off the line, 0.50 rad heading error
        cfg = clean_cfg()
        lane = ps.SceneV2Lane(cfg, seed=7, render_camera=False)
        entry["B_posture"] = rollout(lane, [0.6, 0.0, 0.0, 0.0, 0.0], args.steps,
                                     yaw_off=0.50, d_off=0.30)

        # C) slippery floor + aggressive strafe. MuJoCo takes the MAX of the two geoms'
        #    friction, so the wheel geoms have to be lowered as well, otherwise the floor
        #    change has no effect at all (first run: sat_frac stayed 0).
        cfg = clean_cfg()
        lane = ps.SceneV2Lane(cfg, seed=7, render_camera=False)
        lane.randomize_friction = False
        lane.model.geom_friction[lane.floor_gid, 0] = 0.25
        for gid in lane.driver._geom_to_wheel:
            lane.model.geom_friction[gid, 0] = 0.25
        entry["C_slip"] = rollout(lane, [0.4, 1.0, 0.0, 0.0, 0.0], args.steps)
        entry["C_slip"]["wheel_fn_N"] = {str(k): round(float(v.get("fn", 0.0)), 3)
                                         for k, v in (lane._diag or {}).items()
                                         if isinstance(v, dict)}

        # D) slippery floor + OSCILLATING strafe: the wheels saturate on every reversal, so
        #    this one really exercises the slip branch of the guard.
        cfg = clean_cfg()
        lane = ps.SceneV2Lane(cfg, seed=7, render_camera=False)
        lane.randomize_friction = False
        lane.model.geom_friction[lane.floor_gid, 0] = 0.10
        for gid in lane.driver._geom_to_wheel:
            lane.model.geom_friction[gid, 0] = 0.10
        entry["D_osc_lowmu"] = rollout(
            lane, None, args.steps,
            action_fn=lambda k: [0.2, 1.0 if (k // 10) % 2 == 0 else -1.0, 0.0, 0.0, 0.0])

        report[tag] = entry
        for k, v in entry.items():
            print(f"[{tag}][{k}] dx={v['dx_m']:+.3f} d_end={v['d_end_m']:+.3f} "
                  f"yaw={v['yaw_end_deg']:+.2f} prog={v['progress_m']:.3f} "
                  f"hits={v['wall_hit_steps']} scale={v['guard'].get('scale', 1.0):.2f}")

    os.environ["ROBOMASTER_CHASSIS_GUARD"] = "0"
    os.environ["ROBOMASTER_HEADING_HOLD"] = "0"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
