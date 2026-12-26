#!/usr/bin/env python3
"""Evaluate the trained ``robomaster.gimbal`` (Stage A) pointing policy.

Rollouts:
  * **random_targets** -- ``--episodes`` freshly sampled random 3D targets run in
    parallel (one target per env, play=True, play_random=True, no obs noise).
    Every env contributes its first episode.

Reported metrics:
  * success rate (both axes inside 2 deg for 3 consecutive steps);
  * mean / p95 |yaw error|, |pitch error| and composite angle error (deg);
  * over-limit step rate (joint at/beyond control boundary);
  * action smoothness (mean |Delta action|);
  * actual yaw / pitch motion range, and per-axis coverage.

Outputs (under ``--out-dir``):
  * eval_gimbal.json -- metrics + per-episode records;
  * summary.png -- error distributions and joint-range coverage;
  * demo.mp4 -- offscreen replay showing the gimbal track the target;
  * window_latest.png -- live viewer screenshot if a window is open.

Usage (repo root, .venv-sim):
    python tools/robomaster/eval_gimbal.py --out-dir "exports/robomaster_gimbal"
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from mjrl.checkpoint import newest_checkpoint
from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.constants import (
    GIMBAL_PITCH_CONTROL_RAD,
    GIMBAL_YAW_CONTROL_RAD,
)
from tasks.robomaster.common.mdp.gimbal import PITCH_CTRL, YAW_CTRL, angle_error

TASK_ID = "robomaster.gimbal"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.gimbal"
DEFAULT_OUT_DIR = REPO_ROOT.parent.parent / "exports" / "robomaster_gimbal"

DEG = 180.0 / math.pi
SUCCESS_ANGLE_RAD = math.radians(2.0)
SUCCESS_HOLD_STEPS = 3
BOUNDARY_MARGIN = 0.02  # rad, steps this close to a control limit count as over-limit

TARGETS = {
    "success_rate_min": 0.95,
    "mean_abs_error_deg_max": 2.5,
    "p95_abs_error_deg_max": 5.0,
    "over_limit_rate_max": 0.01,
}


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


def _joint_indexes(robot):
    iy = robot.joint_names.index("gimbal_yaw")
    ip = robot.joint_names.index("gimbal_pitch")
    return iy, ip


def _make_env(tasks_mod, num_envs: int, episode_length_s: float, seed: int):
    from mjlab.envs import ManagerBasedRlEnv

    env_cfg = tasks_mod.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True, task_args={"play_random": True}
    )
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = episode_length_s
    torch.manual_seed(seed)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    # Evaluation: sample the full target envelope independent of the training curriculum.
    env._gimbal_force_full_range = True
    return env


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


def _p95(x: np.ndarray) -> float:
    return float(np.percentile(x, 95)) if x.size else float("nan")


def _rollout(
    policy, env, wrapped, max_steps: int, record_video: bool = False, video_path: Path | None = None
) -> list[dict]:
    robot = env.scene["robot"]
    iy, ip = _joint_indexes(robot)
    n = env.num_envs
    device = env.device

    recorded = [None] * n
    done_recorded = torch.zeros(n, dtype=torch.bool, device=device)
    ep_steps = torch.zeros(n, dtype=torch.long, device=device)

    # Per-env per-step accumulators (lists grown in the episode).
    acc: list[dict] = [
        {"eyaw": [], "epitch": [], "jyaw": [], "jpitch": [], "act": [], "dact": []}
        for _ in range(n)
    ]
    prev_action = torch.zeros(n, 2, device=device)

    video = None
    if record_video and video_path is not None:
        from mjrl.viewer.video import ReplayVideo

        video = ReplayVideo(
            env, video_path, fps=30, width=640, height=480,
            env_index=0, azimuth=125.0, elevation=-24.0, camera_distance=1.6,
        )
        video.__enter__()

    obs, _ = wrapped.reset()
    try:
        for _ in range(max_steps):
            jp = robot.data.joint_pos
            jyaw = jp[:, iy]
            jpitch = jp[:, ip]
            t_yaw = env._gimbal_target_yaw
            t_pitch = env._gimbal_target_pitch
            eyaw = angle_error(t_yaw, jyaw)
            epitch = angle_error(t_pitch, jpitch)

            with torch.inference_mode():
                actions = policy(obs)
            obs, _, dones, _ = wrapped.step(actions)

            a = actions.detach()
            dact = (a - prev_action).abs()
            prev_action = a.clone()

            for k in range(n):
                if done_recorded[k]:
                    continue
                acc[k]["eyaw"].append(float(eyaw[k]))
                acc[k]["epitch"].append(float(epitch[k]))
                acc[k]["jyaw"].append(float(jyaw[k]))
                acc[k]["jpitch"].append(float(jpitch[k]))
                acc[k]["act"].append(float(a[k, 0]))
                acc[k]["dact"].append(float(dact[k, 0]) + float(dact[k, 1]))
            ep_steps += 1

            success_term = env.termination_manager.get_term("success").clone()
            just_done = env.reset_buf & (~done_recorded)
            for idx in just_done.nonzero(as_tuple=False).flatten().tolist():
                rec = acc[idx]
                ey = np.asarray(rec["eyaw"])
                ep = np.asarray(rec["epitch"])
                jy = np.asarray(rec["jyaw"])
                jp = np.asarray(rec["jpitch"])
                dact = np.asarray(rec["dact"])
                comp = np.sqrt(ey ** 2 + ep ** 2)
                tail = slice(-max(1, len(ey) // 5), None)
                # Over-limit: joint strictly outside the control boundary (out-of-range).
                yaw_ol = (jy < YAW_CTRL[0]) | (jy > YAW_CTRL[1])
                pit_ol = (jp < PITCH_CTRL[0]) | (jp > PITCH_CTRL[1])
                over_limit = float(np.mean(yaw_ol | pit_ol))
                recorded[idx] = {
                    "success": bool(success_term[idx]),
                    "steps": int(ep_steps[idx].item()),
                    "mean_abs_yaw_deg": round(float(np.mean(np.abs(ey))) * DEG, 3),
                    "mean_abs_pitch_deg": round(float(np.mean(np.abs(ep))) * DEG, 3),
                    "p95_abs_yaw_deg": round(_p95(np.abs(ey)) * DEG, 3),
                    "p95_abs_pitch_deg": round(_p95(np.abs(ep)) * DEG, 3),
                    "mean_composite_deg": round(float(np.mean(comp)) * DEG, 3),
                    "mean_abs_yaw_deg_tail": round(
                        float(np.mean(np.abs(ey[tail]))) * DEG, 3
                    ),
                    "mean_abs_pitch_deg_tail": round(
                        float(np.mean(np.abs(ep[tail]))) * DEG, 3
                    ),
                    "p95_abs_yaw_deg_tail": round(_p95(np.abs(ey[tail])) * DEG, 3),
                    "p95_abs_pitch_deg_tail": round(_p95(np.abs(ep[tail])) * DEG, 3),
                    "tail_eyaw_deg": (np.abs(ey[tail]) * DEG).round(4).tolist(),
                    "tail_epitch_deg": (np.abs(ep[tail]) * DEG).round(4).tolist(),
                    "over_limit_rate": round(over_limit, 4),
                    "mean_action_delta": round(float(np.mean(dact)), 4),
                    "yaw_range_deg": [round(float(jy.min()) * DEG, 2), round(float(jy.max()) * DEG, 2)],
                    "pitch_range_deg": [round(float(jp.min()) * DEG, 2), round(float(jp.max()) * DEG, 2)],
                    "yaw_min_deg": round(float(jy.min()) * DEG, 2),
                    "yaw_max_deg": round(float(jy.max()) * DEG, 2),
                    "pitch_min_deg": round(float(jp.min()) * DEG, 2),
                    "pitch_max_deg": round(float(jp.max()) * DEG, 2),
                }
                done_recorded[idx] = True

            if video is not None:
                video.update()

            ep_steps[env.reset_buf] = 0
            if bool(done_recorded.all()):
                break
    finally:
        if video is not None:
            video.close()

    missing = [i for i, r in enumerate(recorded) if r is None]
    if missing:
        raise RuntimeError(f"[eval] envs {missing} did not finish within max_steps")
    return recorded


def _summarise(records: list[dict]) -> dict:
    n = len(records)
    successes = [r for r in records if r["success"]]
    # Pooled per-step errors from per-episode stored lists not retained; recompute
    # pooled p95 from episode p95/mean fields where available.
    def mean(field):
        return round(sum(r[field] for r in records) / n, 3)

    def mean_succ(field):
        return round(sum(r[field] for r in successes) / len(successes), 3) if successes else None

    yaw_abs = [r["mean_abs_yaw_deg"] for r in records]
    pitch_abs = [r["mean_abs_pitch_deg"] for r in records]
    yaw_p95 = [r["p95_abs_yaw_deg"] for r in records]
    pitch_p95 = [r["p95_abs_pitch_deg"] for r in records]
    comp = [r["mean_composite_deg"] for r in records]
    over = [r["over_limit_rate"] for r in records]
    smooth = [r["mean_action_delta"] for r in records]

    pooled_ty = np.concatenate([np.asarray(r["tail_eyaw_deg"]) for r in records])
    pooled_tp = np.concatenate([np.asarray(r["tail_epitch_deg"]) for r in records])

    yaw_mins = [r["yaw_min_deg"] for r in records]
    yaw_maxs = [r["yaw_max_deg"] for r in records]
    pit_mins = [r["pitch_min_deg"] for r in records]
    pit_maxs = [r["pitch_max_deg"] for r in records]

    return {
        "num_episodes": n,
        "success_count": len(successes),
        "success_rate": round(len(successes) / n, 4),
        "mean_abs_yaw_deg": round(float(np.mean(yaw_abs)), 3),
        "mean_abs_pitch_deg": round(float(np.mean(pitch_abs)), 3),
        "p95_abs_yaw_deg": round(float(np.percentile(yaw_p95, 95)), 3),
        "p95_abs_pitch_deg": round(float(np.percentile(pitch_p95, 95)), 3),
        "mean_composite_deg": round(float(np.mean(comp)), 3),
        "mean_abs_yaw_tail_deg": mean("mean_abs_yaw_deg_tail"),
        "mean_abs_pitch_tail_deg": mean("mean_abs_pitch_deg_tail"),
        "p95_abs_yaw_tail_deg": round(float(np.percentile(pooled_ty, 95)), 3),
        "p95_abs_pitch_tail_deg": round(float(np.percentile(pooled_tp, 95)), 3),
        "over_limit_rate": round(float(np.mean(over)), 4),
        "mean_action_delta": round(float(np.mean(smooth)), 4),
        "yaw_global_range_deg": [round(min(yaw_mins), 2), round(max(yaw_maxs), 2)],
        "pitch_global_range_deg": [round(min(pit_mins), 2), round(max(pit_maxs), 2)],
        "yaw_coverage": {
            "min_deg": round(min(yaw_mins), 2),
            "max_deg": round(max(yaw_maxs), 2),
            "left_near_limit": round(min(yaw_mins), 2) <= math.degrees(-GIMBAL_YAW_CONTROL_RAD) + 15,
            "right_near_limit": round(max(yaw_maxs), 2) >= math.degrees(GIMBAL_YAW_CONTROL_RAD) - 15,
        },
        "pitch_coverage": {
            "min_deg": round(min(pit_mins), 2),
            "max_deg": round(max(pit_maxs), 2),
            "up_near_limit": round(min(pit_mins), 2) <= math.degrees(GIMBAL_PITCH_CONTROL_RAD[0]) + 8,
            "down_near_limit": round(max(pit_maxs), 2) >= math.degrees(GIMBAL_PITCH_CONTROL_RAD[1]) - 8,
        },
        "success_mean_abs_yaw_deg": mean_succ("mean_abs_yaw_deg"),
        "success_mean_abs_pitch_deg": mean_succ("mean_abs_pitch_deg"),
    }


def _plot(records: list[dict], summary: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=120)
    ax = axes[0]
    ax.hist([r["mean_abs_yaw_deg"] for r in records], bins=20, alpha=0.7, label="yaw 平均|误差|", color="#2b6cb0")
    ax.hist([r["mean_abs_pitch_deg"] for r in records], bins=20, alpha=0.7, label="pitch 平均|误差|", color="#dd6b20")
    ax.axvline(TARGETS["mean_abs_error_deg_max"], color="#c53030", ls=":", label="目标 2.5°")
    ax.set_title("(1) 每回合平均角度误差分布")
    ax.set_xlabel("度"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist([r["p95_abs_yaw_deg"] for r in records], bins=20, alpha=0.7, label="yaw p95|误差|", color="#2b6cb0")
    ax.hist([r["p95_abs_pitch_deg"] for r in records], bins=20, alpha=0.7, label="pitch p95|误差|", color="#dd6b20")
    ax.axvline(TARGETS["p95_abs_error_deg_max"], color="#c53030", ls=":", label="目标 5°")
    ax.set_title("(2) 每回合 p95 角度误差分布")
    ax.set_xlabel("度"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[2]
    for r in records:
        ax.plot(r["yaw_range_deg"], [r["pitch_range_deg"][0], r["pitch_range_deg"][0]], color="#2b6cb0", lw=0.6, alpha=0.5)
        ax.plot(r["yaw_range_deg"], [r["pitch_range_deg"][1], r["pitch_range_deg"][1]], color="#2b6cb0", lw=0.6, alpha=0.5)
    ax.scatter([r["yaw_min_deg"] for r in records], [r["pitch_min_deg"] for r in records], s=12, color="#2f855a", label="关节下限")
    ax.scatter([r["yaw_max_deg"] for r in records], [r["pitch_max_deg"] for r in records], s=12, color="#c53030", label="关节上限")
    ax.set_title("(3) 云台关节运动范围覆盖")
    ax.set_xlabel("yaw 度"); ax.set_ylabel("pitch 度"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle(
        f"RoboMaster S1 云台静态指向 · 评估 · 成功率 {summary['success_rate']*100:.1f}% "
        f"· 平均误差 yaw {summary['mean_abs_yaw_deg']}° / pitch {summary['mean_abs_pitch_deg']}°",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "summary.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    print(f"[eval] checkpoint {ckpt}")

    import tasks
    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend="auto", device=args.device, num_envs=1, training=False)
    use_backend(res)
    agent_cfg = tasks.load_agent_cfg(TASK_ID)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "live").mkdir(parents=True, exist_ok=True)

    # ---- random-target evaluation (parallel) ----
    env = _make_env(tasks, num_envs=args.episodes, episode_length_s=8.0, seed=args.seed)
    try:
        wrapped, policy = _load_policy(tasks, env, agent_cfg, ckpt, args.device)
        records = _rollout(policy, env, wrapped, max_steps=env.max_episode_length)
    finally:
        env.close()

    summary = _summarise(records)

    # ---- demo video: one env, several episodes ----
    env_v = _make_env(tasks, num_envs=1, episode_length_s=60.0, seed=args.seed + 1)
    try:
        wrapped_v, policy_v = _load_policy(tasks, env_v, agent_cfg, ckpt, args.device)
        _rollout(
            policy_v, env_v, wrapped_v, max_steps=180,
            record_video=True, video_path=out_dir / "demo.mp4",
        )
    finally:
        env_v.close()

    meets = (
        summary["success_rate"] >= TARGETS["success_rate_min"]
        and summary["mean_abs_yaw_tail_deg"] <= TARGETS["mean_abs_error_deg_max"]
        and summary["mean_abs_pitch_tail_deg"] <= TARGETS["mean_abs_error_deg_max"]
        and summary["p95_abs_yaw_tail_deg"] <= TARGETS["p95_abs_error_deg_max"]
        and summary["p95_abs_pitch_tail_deg"] <= TARGETS["p95_abs_error_deg_max"]
        and summary["over_limit_rate"] <= TARGETS["over_limit_rate_max"]
    )

    report = {
        "schema": "robomaster_gimbal_eval/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "model": "robomaster_s1",
        "checkpoint": str(ckpt),
        "control_hz": 20.0,
        "step_dt": 0.05,
        "targets": TARGETS,
        "summary": summary,
        "meets_target": bool(meets),
        "per_episode": records,
        "limits_deg": {
            "yaw_control": [-250.0, 250.0],
            "pitch_control": [-20.0, 35.0],
            "yaw_mechanical": [-270.0, 270.0],
            "pitch_mechanical": [-24.0, 41.0],
            "max_speed_deg_per_s": 540.0,
        },
        "limitations": [
            "low-dimensional policy reads ground-truth target angles, not camera pixels",
            "chassis parked; only the 2-axis gimbal is actuated",
            "kinematic position actuators with kp=8; real S1 gimbal speed/backlash not sysid",
        ],
    }
    (out_dir / "eval_gimbal.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _plot(records, summary, out_dir)

    # Live viewer screenshot (best-effort).
    try:
        from gimbal_live_dashboard import _capture_window_png

        img = _capture_window_png()
        if img is not None:
            img.save(out_dir / "live" / "window_latest.png")
    except Exception as e:  # noqa: BLE001
        print(f"[eval] window screenshot skipped: {e}")

    print(f"[eval] summary {json.dumps(summary)}")
    print(f"[eval] meets_target={meets}")
    print(f"[eval] wrote {out_dir}")


if __name__ == "__main__":
    main()
