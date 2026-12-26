#!/usr/bin/env python3
"""Step-response evaluation for a trained `robomaster.flat` policy (simulation only).

Why not `scripts/play.py --command ... --evaluation-out`?
  That evaluator (`mjrl.replay.FixedCommandEvaluation`) reads
  `robot.data.root_link_lin_vel_b` / `root_link_ang_vel_b`.  On the S1 model
  (planar slide + yaw joints under a stationary mocap root) those are always
  zero, so it would report 0 m/s achieved velocity no matter what the policy
  does.  This script reads the chassis velocity straight from the joint states
  with the same helpers the rewards use (`chassis_lin_vel_b` /
  `chassis_ang_vel_b`), holds a scripted body-frame command for a fixed
  duration per test case and writes per-command statistics to JSON.

Usage (repo root, in .venv-sim):
    python tools/robomaster/eval_flat.py ^
        --checkpoint logs/robomaster_s1/robomaster.flat/<run>/model_299.pt ^
        --out "exports/robomaster_flat_v1/eval.json"
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from mjrl.checkpoint import newest_checkpoint
from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.observations import (
    chassis_ang_vel_b,
    chassis_lin_vel_b,
)

TASK_ID = "robomaster.flat"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.flat"
DEFAULT_OUT = REPO_ROOT.parent.parent / "exports" / "robomaster_flat_v1" / "eval.json"

# Body-frame commands (vx m/s, vy m/s, wz rad/s), all inside the trained
# ranges (+/-0.3 m/s, +/-1.0 rad/s).  x forward, y left, yaw CCW positive.
TEST_COMMANDS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("forward_0.20", (0.20, 0.0, 0.0)),
    ("backward_0.20", (-0.20, 0.0, 0.0)),
    ("left_0.20", (0.0, 0.20, 0.0)),
    ("right_0.20", (0.0, -0.20, 0.0)),
    ("yaw_left_0.50", (0.0, 0.0, 0.50)),
    ("yaw_right_0.50", (0.0, 0.0, -0.50)),
    ("diag_fwd_left_0.20", (0.20, 0.20, 0.0)),
    ("combined_0.20_yaw_0.40", (0.20, 0.0, 0.40)),
    ("stand_0", (0.0, 0.0, 0.0)),
)

# Steady-state acceptance thresholds (rough; the point is the numbers, not the
# badge): 15% of a 0.20 m/s linear command, 15% of a 0.50 rad/s yaw command.
SS_TOL_LIN = 0.03
SS_TOL_YAW = 0.08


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


def _make_script(commands, duration_s: float):
    """Command schedule as `{term: values}` for `mjrl.replay.script_commands`."""
    n = len(commands)

    def script(t_s: float) -> dict[str, list[float]]:
        idx = int(min(max(t_s, 0.0) // duration_s, n - 1))
        return {"twist": list(commands[idx][1])}

    return script


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="model_*.pt (default: newest run)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    parser.add_argument("--duration", type=float, default=3.0, help="seconds per test command")
    parser.add_argument("--warmup", type=float, default=0.5, help="transient seconds excluded")
    parser.add_argument(
        "--legacy-env",
        action="store_true",
        help="evaluate on the pre-Batch-2 idealised env (realism=False) for A/B comparison",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()

    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    print(f"[eval] checkpoint {ckpt}")

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend=args.backend, device=args.device, num_envs=1, training=False)
    use_backend(res)

    import tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjrl.replay import script_commands, skip_rewards

    env_mode = "legacy" if args.legacy_env else "realistic_nominal"
    task_args = {"realism": False} if args.legacy_env else None
    env_cfg = tasks.load_env_cfg(TASK_ID, asset=S1_XML, play=True, task_args=task_args)
    env_cfg.scene.num_envs = 1
    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    print(f"[eval] env_mode {env_mode}")

    env = ManagerBasedRlEnv(cfg=env_cfg, device=res.device)
    try:
        skip_rewards(env)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = tasks.load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=res.device)
        runner.load(
            str(ckpt), load_cfg={"actor": True}, strict=True, map_location=res.device
        )
        policy = runner.get_inference_policy(device=res.device)

        step_dt = float(env.step_dt)
        steps_per_cmd = int(round(args.duration / step_dt))
        warmup_steps = int(round(args.warmup / step_dt))
        if not 0 <= warmup_steps < steps_per_cmd:
            raise SystemExit("[eval] --warmup must be smaller than --duration")

        script_commands(env, _make_script(TEST_COMMANDS, args.duration))

        obs, _ = wrapped.reset()
        # Make the very first observation carry the first test command instead of
        # the random one sampled at reset (script_commands only takes effect from
        # the first env.step's command update onward).
        term = env.command_manager.get_term("twist")
        term.vel_command_b[0] = term.vel_command_b.new_tensor(TEST_COMMANDS[0][1])
        term.vel_command_w[0] = term.vel_command_b[0]
        obs = wrapped.get_observations()

        results = []
        root_vel_max = 0.0
        for name, cmd in TEST_COMMANDS:
            cmd_t = torch.tensor(cmd, dtype=torch.float64)
            actual = torch.zeros((steps_per_cmd, 3), dtype=torch.float64)
            seen_cmd = torch.zeros((steps_per_cmd, 3), dtype=torch.float64)
            for k in range(steps_per_cmd):
                # Command that the policy's current observation was built with
                # (the step applies the action computed from it).
                seen_cmd[k] = env.command_manager.get_command("twist")[0].detach().cpu()
                with torch.inference_mode():
                    actions = policy(obs)
                    obs, _, _, _ = wrapped.step(actions)
                lin = chassis_lin_vel_b(env)[0].detach().cpu()
                ang = chassis_ang_vel_b(env)[0].detach().cpu()
                actual[k, 0] = lin[0]
                actual[k, 1] = lin[1]
                actual[k, 2] = ang[2]
                root_norm = env.scene["robot"].data.root_link_lin_vel_b[0].detach().cpu()
                root_vel_max = max(root_vel_max, float(root_norm.norm()))

            window = actual[warmup_steps:]
            mean = window.mean(dim=0)
            err = mean - cmd_t
            rmse = torch.sqrt(torch.mean((window - cmd_t) ** 2, dim=0))
            xy_track_err = torch.linalg.vector_norm(window[:, :2] - cmd_t[:2], dim=-1)
            cmd_norm = float(torch.linalg.vector_norm(cmd_t))
            rise_time_s = None
            overshoot_pct = None
            if cmd_norm > 1e-9:
                proj = (actual @ cmd_t) / (cmd_norm**2)
                overshoot_pct = max(0.0, (float(proj.max()) - 1.0) * 100.0)
                hold = max(1, int(round(0.2 / step_dt)))
                for i in range(0, steps_per_cmd - hold + 1):
                    if bool((proj[i : i + hold] >= 0.9).all()):
                        rise_time_s = round(i * step_dt, 3)
                        break
            passed = (
                abs(float(err[0])) <= SS_TOL_LIN
                and abs(float(err[1])) <= SS_TOL_LIN
                and abs(float(err[2])) <= SS_TOL_YAW
            )
            entry = {
                "name": name,
                "command": {"vx": cmd[0], "vy": cmd[1], "wz": cmd[2]},
                "achieved_steady_mean": {
                    "vx": round(float(mean[0]), 4),
                    "vy": round(float(mean[1]), 4),
                    "wz": round(float(mean[2]), 4),
                    "wz_deg_s": round(float(mean[2] * 180.0 / math.pi), 2),
                },
                "steady_state_error": {
                    "vx": round(float(err[0]), 4),
                    "vy": round(float(err[1]), 4),
                    "wz": round(float(err[2]), 4),
                },
                "rmse": {
                    "vx": round(float(rmse[0]), 4),
                    "vy": round(float(rmse[1]), 4),
                    "wz": round(float(rmse[2]), 4),
                    "xy_norm": round(float(torch.sqrt(torch.mean(xy_track_err**2))), 4),
                },
                "mean_xy_tracking_error": round(float(xy_track_err.mean()), 4),
                "rise_time_90_s": rise_time_s,
                "overshoot_pct": None if overshoot_pct is None else round(overshoot_pct, 2),
                "command_held_exactly": bool(
                    torch.allclose(seen_cmd[warmup_steps:], cmd_t, atol=1e-5)
                ),
                "steady_pass": passed,
            }
            results.append(entry)
            print(
                f"[eval] {name:<24} cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}) "
                f"steady=({float(mean[0]):+.3f},{float(mean[1]):+.3f},{float(mean[2]):+.3f}) "
                f"ss_err=({float(err[0]):+.3f},{float(err[1]):+.3f},{float(err[2]):+.3f}) "
                f"rmse_xy={float(entry['rmse']['xy_norm']):.3f} "
                f"rise={rise_time_s} pass={passed}"
            )

        summary = {
            "max_abs_ss_error_vx": round(max(abs(r["steady_state_error"]["vx"]) for r in results), 4),
            "max_abs_ss_error_vy": round(max(abs(r["steady_state_error"]["vy"]) for r in results), 4),
            "max_abs_ss_error_wz": round(max(abs(r["steady_state_error"]["wz"]) for r in results), 4),
            "mean_rmse_xy_norm": round(sum(r["rmse"]["xy_norm"] for r in results) / len(results), 4),
            "mean_rmse_wz": round(sum(r["rmse"]["wz"] for r in results) / len(results), 4),
            "all_steady_pass": all(r["steady_pass"] for r in results),
        }
        # Batch-2: forward vs lateral comparison (mecanum lateral is weaker in
        # the realistic env; a policy that compensated should still track).
        by_name = {r["name"]: r for r in results}
        fwd_vx = by_name["forward_0.20"]["achieved_steady_mean"]["vx"]
        left_vy = by_name["left_0.20"]["achieved_steady_mean"]["vy"]
        right_vy = by_name["right_0.20"]["achieved_steady_mean"]["vy"]
        lat_mean = (abs(left_vy) + abs(right_vy)) / 2.0
        summary["lateral_vs_forward"] = {
            "forward_cmd_vx": 0.20,
            "forward_achieved_vx": round(fwd_vx, 4),
            "lateral_cmd_vy": 0.20,
            "lateral_achieved_mean_speed": round(lat_mean, 4),
            "lateral_deficit_mps": round(0.20 - lat_mean, 4),
            "lateral_deficit_pct": round((0.20 - lat_mean) / 0.20 * 100.0, 2),
        }
        report = {
            "schema": "robomaster_flat_eval/1",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task": TASK_ID,
            "model": "robomaster_s1",
            "env_mode": env_mode,
            "checkpoint": str(ckpt),
            "control_hz": round(1.0 / step_dt, 6),
            "step_dt": step_dt,
            "duration_s": args.duration,
            "warmup_s": args.warmup,
            "command_frame": "body (x forward, y left, yaw CCW positive; rad/s)",
            "velocity_source": "chassis joint states (chassis_lin_vel_b / chassis_ang_vel_b)",
            "root_link_vel_degenerate": {
                "max_norm_mps_or_radps": round(root_vel_max, 6),
                "note": "root_link_lin_vel_b is always 0 on the fixed-base S1 model; "
                        "that is why this script does not use scripts/play.py's evaluator",
            },
            "steady_pass_thresholds": {"lin_mps": SS_TOL_LIN, "yaw_rad_s": SS_TOL_YAW},
            "summary": summary,
            "commands": results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[eval] summary {json.dumps(summary)}")
        print(f"[eval] wrote {args.out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()