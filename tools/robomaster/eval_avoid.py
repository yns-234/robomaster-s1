#!/usr/bin/env python3
"""Evaluate a trained ``robomaster.avoid`` (v2 slalom corridor) policy.

Two rollouts are reported:

1. **canonical** -- the deterministic slalom layout (``play=True``,
   ``play_random=False``), one episode from the origin.  This is the same
   layout the play / replay demo video shows.
2. **random_layouts** -- ``--episodes`` freshly sampled slalom layouts run in
   parallel (``play=True, play_random=True``, deterministic robot spawn at the
   origin, no observation noise).  Every env contributes its first episode;
   the 18 s training episode limit is applied.

Success = reaching ``x >= AVOID_GOAL_X_M`` (4.10 m) inside the fenced corridor;
collision = chassis disc touching any obstacle disc; out_of_bounds = robot
centre leaving |y| <= AVOID_CORRIDOR_HALF_WIDTH_M (0.62 m); timeout = 18 s.

Usage (repo root, in .venv-sim):
    python tools/robomaster/eval_avoid.py ^
        --out "exports/robomaster_avoid_v2/eval.json"
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from mjrl.checkpoint import newest_checkpoint
from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.avoid import min_obstacle_clearance
from tasks.robomaster.common.scene_obstacles import (
    AVOID_CORRIDOR_HALF_WIDTH_M,
    AVOID_GOAL_X_M,
    AVOID_ROBOT_RADIUS_M,
    AVOID_WALL_INNER_Y_M,
    avoid_canonical_xy,
    avoid_obstacle_field_dicts,
    avoid_wall_field_dicts,
)

TASK_ID = "robomaster.avoid"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.avoid"
DEFAULT_OUT = (
    REPO_ROOT.parent.parent / "exports" / "robomaster_avoid_v2" / "eval.json"
)

TRAIN_EPISODE_LENGTH_S = 20.0
TARGET_RANDOM_SUCCESS_RATE = 0.80
TARGET_RANDOM_COLLISION_RATE = 0.15
TARGET_RANDOM_OUT_OF_BOUNDS_RATE = 0.10


def _resolve_ckpt(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(DEFAULT_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[eval] no checkpoint under {DEFAULT_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[eval] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[eval] checkpoint does not exist: {path}")
    return path


def _rollout_first_episodes(policy, env, wrapped, record_trajectory: bool = False):
    """Run until every env finished its first episode; return per-env records.

    Works with ``auto_reset=True``: termination flags are read right after
    ``wrapped.step`` (they still describe the terminal step), while the robot
    position / min clearance / max |y| are snapshotted *before* the step (the
    terminal state is reset in-place inside ``env.step``).  ``final_x`` is
    therefore the last pre-reset control-step position (within one 0.05 s step
    of the exact terminal position).
    """
    robot = env.scene["robot"]
    ix, iy, _ = (
        robot.joint_names.index("base_x"),
        robot.joint_names.index("base_y"),
        robot.joint_names.index("base_yaw"),
    )
    device = env.device
    n = env.num_envs
    max_steps = env.max_episode_length
    step_dt = float(env.step_dt)

    recorded = [None] * n
    done_recorded = torch.zeros(n, dtype=torch.bool, device=device)
    ep_steps = torch.zeros(n, dtype=torch.long, device=device)
    ep_min_clear = torch.full((n,), float("inf"), device=device)
    ep_max_abs_y = torch.zeros(n, device=device)
    trajectory: list[list[float]] = []

    obs, _ = wrapped.reset()
    for _ in range(max_steps):
        jp = robot.data.joint_pos
        origins = env.scene.env_origins
        x_now = (jp[:, ix] - origins[:, 0]).detach().clone()
        y_now = (jp[:, iy] - origins[:, 1]).detach().clone()
        clear_now = min_obstacle_clearance(env).detach()
        ep_min_clear = torch.minimum(ep_min_clear, clear_now)
        ep_max_abs_y = torch.maximum(ep_max_abs_y, y_now.abs())
        ep_steps += 1
        if record_trajectory:
            trajectory.append(
                [round(float(x_now[0]), 4), round(float(y_now[0]), 4)]
            )

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = wrapped.step(actions)

        goal_term = env.termination_manager.get_term("goal").clone()
        coll_term = env.termination_manager.get_term("collision").clone()
        oob_term = env.termination_manager.get_term("out_of_bounds").clone()
        timeout_buf = env.reset_time_outs.clone()
        just_done = env.reset_buf & (~done_recorded)

        for idx in just_done.nonzero(as_tuple=False).flatten().tolist():
            if bool(goal_term[idx]):
                outcome = "goal"
            elif bool(coll_term[idx]):
                outcome = "collision"
            elif bool(oob_term[idx]):
                outcome = "out_of_bounds"
            elif bool(timeout_buf[idx]):
                outcome = "timeout"
            else:
                outcome = "terminated_other"
            steps = int(ep_steps[idx].item())
            recorded[idx] = {
                "outcome": outcome,
                "success": outcome == "goal",
                "collision": outcome == "collision",
                "out_of_bounds": outcome == "out_of_bounds",
                "timeout": outcome == "timeout",
                "final_x": round(float(x_now[idx]), 4),
                "final_y": round(float(y_now[idx]), 4),
                "min_clearance": round(float(ep_min_clear[idx]), 4),
                "max_abs_y": round(float(ep_max_abs_y[idx]), 4),
                "steps": steps,
                "duration_s": round(steps * step_dt, 3),
            }
            done_recorded[idx] = True

        reset_mask = env.reset_buf
        ep_steps[reset_mask] = 0
        ep_min_clear[reset_mask] = float("inf")
        ep_max_abs_y[reset_mask] = 0.0
        if bool(done_recorded.all()):
            break

    if not bool(done_recorded.all()):
        raise RuntimeError(
            "[eval] not all environments finished within max_episode_length"
        )
    return recorded, trajectory


def _summarise(records: list[dict], key: str) -> dict:
    total = len(records)
    successes = [r for r in records if r["success"]]
    collisions = sum(1 for r in records if r["collision"])
    oobs = sum(1 for r in records if r["out_of_bounds"])
    timeouts = sum(1 for r in records if r["timeout"])
    return {
        "num_episodes": total,
        "success_count": len(successes),
        "collision_count": collisions,
        "out_of_bounds_count": oobs,
        "timeout_count": timeouts,
        "other_count": sum(1 for r in records if r["outcome"] == "terminated_other"),
        "success_rate": round(len(successes) / total, 4),
        "collision_rate": round(collisions / total, 4),
        "out_of_bounds_rate": round(oobs / total, 4),
        "timeout_rate": round(timeouts / total, 4),
        "mean_final_x": round(sum(r["final_x"] for r in records) / total, 4),
        "mean_min_clearance": round(
            sum(r["min_clearance"] for r in records) / total, 4
        ),
        "mean_max_abs_y": round(sum(r["max_abs_y"] for r in records) / total, 4),
        "mean_steps": round(sum(r["steps"] for r in records) / total, 2),
        "mean_duration_s": round(
            sum(r["duration_s"] for r in records) / total, 3
        ),
        "success_mean_min_clearance": (
            round(sum(r["min_clearance"] for r in successes) / len(successes), 4)
            if successes
            else None
        ),
        "success_max_abs_y": (
            round(max(r["max_abs_y"] for r in successes), 4) if successes else None
        ),
        "success_mean_steps": (
            round(sum(r["steps"] for r in successes) / len(successes), 2)
            if successes
            else None
        ),
    }


def _make_env(tasks_mod, res, play_random: bool, num_envs: int):
    from mjlab.envs import ManagerBasedRlEnv

    env_cfg = tasks_mod.load_env_cfg(
        TASK_ID,
        asset=S1_XML,
        play=True,
        task_args={"play_random": play_random},
    )
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = TRAIN_EPISODE_LENGTH_S
    return ManagerBasedRlEnv(cfg=env_cfg, device=res.device)


def _load_policy(tasks_mod, env, agent_cfg, ckpt: Path, device: str):
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjrl.replay import skip_rewards

    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = tasks_mod.load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    return wrapped, runner.get_inference_policy(device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="model_*.pt (default: newest run)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    parser.add_argument(
        "--episodes",
        type=int,
        default=64,
        help="parallel random-layout evaluation episodes (one layout per env)",
    )
    parser.add_argument("--seed", type=int, default=1234, help="torch seed for layouts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()

    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    print(f"[eval] checkpoint {ckpt}")

    torch.manual_seed(args.seed)

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(
        backend=args.backend, device=args.device, num_envs=1, training=False
    )
    use_backend(res)

    import tasks

    agent_cfg = tasks.load_agent_cfg(TASK_ID)

    # ---- 1) canonical layout (deterministic demo layout) ------------------
    env_c = _make_env(tasks, res, play_random=False, num_envs=1)
    try:
        wrapped_c, policy_c = _load_policy(tasks, env_c, agent_cfg, ckpt, res.device)
        step_dt = float(env_c.step_dt)
        rel_c, traj_c = _rollout_first_episodes(
            policy_c, env_c, wrapped_c, record_trajectory=True
        )
        canonical = {
            **rel_c[0],
            "layout_xy": [[round(x, 3), round(y, 3)] for x, y in avoid_canonical_xy()],
            "obstacle_radii": [r["collision_radius"] for r in avoid_obstacle_field_dicts()],
            "trajectory_xy": traj_c,
        }
        print(
            "[eval] canonical "
            + json.dumps(
                {
                    k: canonical[k]
                    for k in (
                        "outcome",
                        "final_x",
                        "final_y",
                        "min_clearance",
                        "max_abs_y",
                        "steps",
                        "duration_s",
                    )
                }
            )
        )
    finally:
        env_c.close()

    # ---- 2) random layouts (parallel) ------------------------------------
    env_r = _make_env(tasks, res, play_random=True, num_envs=args.episodes)
    try:
        wrapped_r, policy_r = _load_policy(tasks, env_r, agent_cfg, ckpt, res.device)
        records_r, _ = _rollout_first_episodes(policy_r, env_r, wrapped_r)
        random_summary = _summarise(records_r, "random")
        print(f"[eval] random_layouts {json.dumps(random_summary)}")
    finally:
        env_r.close()

    meets_target = (
        random_summary["success_rate"] >= TARGET_RANDOM_SUCCESS_RATE
        and random_summary["collision_rate"] <= TARGET_RANDOM_COLLISION_RATE
        and random_summary["out_of_bounds_rate"] <= TARGET_RANDOM_OUT_OF_BOUNDS_RATE
    )

    report = {
        "schema": "robomaster_avoid_eval/2",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "model": "robomaster_s1",
        "task_variant": "batch4a_v2_slalom_corridor",
        "checkpoint": str(ckpt),
        "control_hz": round(1.0 / step_dt, 6),
        "step_dt": step_dt,
        "goal_x": AVOID_GOAL_X_M,
        "robot_radius": AVOID_ROBOT_RADIUS_M,
        "episode_length_s": TRAIN_EPISODE_LENGTH_S,
        "corridor": {
            "half_width_center": AVOID_CORRIDOR_HALF_WIDTH_M,
            "visual_wall_inner_y": AVOID_WALL_INNER_Y_M,
            "rails": avoid_wall_field_dicts(),
            "note": "robot centre leaving |y| > half_width_center terminates as "
            "out_of_bounds; rail inner face = centre limit + robot radius",
        },
        "obstacles": avoid_obstacle_field_dicts(),
        "observation": {
            "actor": "chassis_ang_vel(3) + 5x(obstacle rel x,y + radius)(15) + "
            "goal rel(3) + corridor(y/0.62, sin yaw, cos yaw)(3) + "
            "last_action(3) = 27",
            "critic": "base_lin_vel(3) + actor terms = 30",
            "note": "low-dimensional teacher; uses ground-truth obstacle "
            "coordinates, not camera pixels",
        },
        "canonical": canonical,
        "random_layouts": random_summary,
        "random_layouts_per_episode": records_r,
        "targets": {
            "random_success_rate_min": TARGET_RANDOM_SUCCESS_RATE,
            "random_collision_rate_max": TARGET_RANDOM_COLLISION_RATE,
            "random_out_of_bounds_rate_max": TARGET_RANDOM_OUT_OF_BOUNDS_RATE,
        },
        "summary": {
            "canonical_success": canonical["success"],
            "canonical_max_abs_y": canonical["max_abs_y"],
            "random_success_rate": random_summary["success_rate"],
            "random_collision_rate": random_summary["collision_rate"],
            "random_out_of_bounds_rate": random_summary["out_of_bounds_rate"],
            "random_timeout_rate": random_summary["timeout_rate"],
            "random_mean_final_x": random_summary["mean_final_x"],
            "random_success_max_abs_y": random_summary["success_max_abs_y"],
            "meets_target": bool(meets_target),
        },
        "limitations": [
            "4a observes ground-truth obstacle relative positions and corridor state; "
            "NOT deployable on the real S1",
            "camera-based perception is Batch 4b",
            "disc approximation of box obstacles is conservative",
            "side rails are visual-only geoms; out-of-bounds is checked analytically",
            "kinematic slide/yaw chassis with Batch-2 realism parameters, not a full S1 sysid",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[eval] summary {json.dumps(report['summary'])}")
    print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()