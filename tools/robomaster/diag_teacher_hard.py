#!/usr/bin/env python3
"""Diagnostic rollout of the Stage-B low-dim hard teacher.

Loads the saved teacher MLP, runs episodes in eval (no DR) on random layouts,
and reports the terminal breakdown, final-x progress, stall fraction, gate
count, clearance and corridor deviation.  Used to decide whether the teacher
is fit to label the vision student or needs resume / reward-shaping retrain.

Usage (repo root, ``.venv-sim``):

    python tools/robomaster/diag_teacher_hard.py --episodes 64
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mjrl.checkpoint import newest_checkpoint
from tasks.robomaster.vision_avoid_hard.constants import S1_ACTIVE_XML, S1_V2_XML
from tasks.robomaster.vision_avoid_hard.mdp import min_obstacle_clearance

TASK_ID = "robomaster.vision_avoid_hard"
TEACHER_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1_v2" / "robomaster.vision_avoid_hard"
TEACHER_OBS_DIM = 33
DIAG_JSON = REPO_ROOT.parent / "exports" / "robomaster_vision_4c_hard" / "diag_teacher.json"


def _resolve(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(TEACHER_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"no teacher checkpoint under {TEACHER_LOG_ROOT}")
        return ckpt
    p = Path(raw)
    if p.is_dir():
        ckpt = newest_checkpoint(p)
        return ckpt
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--asset", choices=("active", "v2"), default="active",
                    help="active = S1_ACTIVE_XML (ROBOMASTER_MODEL, default v4); v2 = legacy v2 model")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    ckpt = _resolve(args.checkpoint).resolve()
    asset_xml = S1_V2_XML if args.asset == "v2" else S1_ACTIVE_XML
    out_path = args.out or DIAG_JSON
    print(f"[diag] teacher {ckpt} device={device} asset={asset_xml.name} out={out_path}")

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards
    import tasks
    from tools.robomaster.vision_models import load_teacher_checkpoint, teacher_forward

    env_cfg = tasks.load_env_cfg(
        TASK_ID,
        asset=asset_xml,
        play=True,
        task_args={"play_random": True, "vision_actor": False},
    )
    env_cfg.scene.num_envs = args.episodes
    env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=None)

    teacher = load_teacher_checkpoint(ckpt, device=device, obs_dim=TEACHER_OBS_DIM)
    teacher.eval()

    robot = env.scene["robot"]
    ix = robot.joint_names.index("base_x")
    iy = robot.joint_names.index("base_y")
    origins = env.scene.env_origins
    n = env.num_envs
    max_steps = env.max_episode_length
    step_dt = float(env.step_dt)

    recorded: list[dict | None] = [None] * n
    done = torch.zeros(n, dtype=torch.bool, device=device)
    steps = torch.zeros(n, dtype=torch.long, device=device)
    min_clear = torch.full((n,), float("inf"), device=device)
    max_abs_y = torch.zeros(n, device=device)
    fwd_vel = torch.zeros(n, device=device)
    fwd_dist = torch.zeros(n, device=device)
    gates = torch.zeros(n, dtype=torch.long, device=device)

    obs, _ = wrapped.reset()
    for _ in range(max_steps):
        jp = robot.data.joint_pos
        x_now = jp[:, ix] - origins[:, 0]
        y_now = jp[:, iy] - origins[:, 1]
        clear = min_obstacle_clearance(env).detach()
        min_clear = torch.minimum(min_clear, clear)
        max_abs_y = torch.maximum(max_abs_y, y_now.abs())
        steps += 1
        vx = robot.data.joint_vel[:, ix]
        fwd_vel += vx.abs()
        fwd_dist += vx * step_dt
        gates = env._hard_gate_passed.sum(dim=1).long()

        with torch.inference_mode():
            actions = teacher_forward(teacher, obs["teacher"])
        obs, _, _, _ = wrapped.step(actions)

        goal = env.termination_manager.get_term("goal").clone()
        coll = env.termination_manager.get_term("collision").clone()
        oob = env.termination_manager.get_term("out_of_bounds").clone()
        timeout = env.reset_time_outs.clone()
        just = env.reset_buf & (~done)
        for idx in just.nonzero(as_tuple=False).flatten().tolist():
            if bool(goal[idx]):
                outcome = "goal"
            elif bool(coll[idx]):
                outcome = "collision"
            elif bool(oob[idx]):
                outcome = "out_of_bounds"
            elif bool(timeout[idx]):
                outcome = "timeout"
            else:
                outcome = "other"
            spd = float(fwd_vel[idx] / max(int(steps[idx]), 1))
            recorded[idx] = {
                "outcome": outcome,
                "success": outcome == "goal",
                "collision": outcome == "collision",
                "out_of_bounds": outcome == "out_of_bounds",
                "timeout": outcome == "timeout",
                "final_x": round(float(x_now[idx]), 4),
                "final_y": round(float(y_now[idx]), 4),
                "min_clearance": round(float(min_clear[idx]), 4),
                "max_abs_y": round(float(max_abs_y[idx]), 4),
                "steps": int(steps[idx]),
                "duration_s": round(int(steps[idx]) * step_dt, 3),
                "mean_fwd_speed": round(spd, 4),
                "fwd_dist": round(float(fwd_dist[idx]), 4),
                "gates_passed": int(gates[idx]),
                "stall": spd < 0.05,
            }
            done[idx] = True

        mask = env.reset_buf
        steps[mask] = 0
        min_clear[mask] = float("inf")
        max_abs_y[mask] = 0.0
        fwd_vel[mask] = 0.0
        fwd_dist[mask] = 0.0
        if bool(done.all()):
            break

    records = [r for r in recorded if r is not None]
    total = len(records)
    succ = [r for r in records if r["success"]]
    coll = sum(r["collision"] for r in records)
    oob = sum(r["out_of_bounds"] for r in records)
    to = sum(r["timeout"] for r in records)
    stall = sum(r["stall"] for r in records)
    summary = {
        "schema": "robomaster_vision_4c_hard/teacher_diag/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(ckpt),
        "asset": str(asset_xml.name),
        "num_episodes": total,
        "success_count": len(succ),
        "collision_count": coll,
        "out_of_bounds_count": oob,
        "timeout_count": to,
        "stall_count": stall,
        "success_rate": round(len(succ) / total, 4),
        "collision_rate": round(coll / total, 4),
        "out_of_bounds_rate": round(oob / total, 4),
        "timeout_rate": round(to / total, 4),
        "stall_rate": round(stall / total, 4),
        "mean_final_x": round(sum(r["final_x"] for r in records) / total, 4),
        "mean_fwd_dist": round(sum(r["fwd_dist"] for r in records) / total, 4),
        "mean_fwd_speed": round(sum(r["mean_fwd_speed"] for r in records) / total, 4),
        "mean_gates": round(sum(r["gates_passed"] for r in records) / total, 3),
        "mean_min_clearance": round(sum(r["min_clearance"] for r in records) / total, 4),
        "mean_max_abs_y": round(sum(r["max_abs_y"] for r in records) / total, 4),
        "final_x_bins": {
            "x<2.0": sum(r["final_x"] < 2.0 for r in records),
            "2.0-4.0": sum(2.0 <= r["final_x"] < 4.0 for r in records),
            "4.0-6.0": sum(4.0 <= r["final_x"] < 6.0 for r in records),
            "6.0-8.1": sum(6.0 <= r["final_x"] < 8.1 for r in records),
            "goal>=8.1": sum(r["final_x"] >= 8.1 for r in records),
        },
        "per_episode": records,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2, ensure_ascii=False))
    print(f"[diag] wrote {out_path}")
    env.close()


if __name__ == "__main__":
    main()

