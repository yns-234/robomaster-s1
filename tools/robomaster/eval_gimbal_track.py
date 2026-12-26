#!/usr/bin/env python3
"""Stage C evaluation: privileged teacher or vision student on moving targets.

Rolls out ``robomaster.gimbal_track`` with a deterministic policy and reports:
  * whole-episode and tail (last 20%) mean / median / p95 |yaw|, |pitch|,
    composite tracking error (deg);
  * fraction of steps in camera FOV (in-view), fraction within the 3 deg gate;
  * joint over-limit rate; yaw / pitch joint reachable range; action smoothness.

Writes ``eval_track_<role>.json``, ``summary_<role>.png`` and optionally a
``demo_<role>.mp4`` offscreen replay.

Usage:
    python tools/robomaster/eval_gimbal_track.py --role teacher --checkpoint logs/.../teacher_best.pt
    python tools/robomaster/eval_gimbal_track.py --role student --checkpoint exports/.../student_best.pt --video
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsl_rl.models import MLPModel
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.gimbal import (
    PITCH_CTRL,
    YAW_CTRL,
    angle_error,
)
from tools.robomaster.vision_models import load_student_checkpoint

TASK_ID = "robomaster.gimbal_track"
DEG = 180.0 / math.pi
INVIEW_YAW = math.radians(40.0)
INVIEW_PITCH = math.radians(25.0)
GATE = math.radians(3.0)


def _frame_stack_input(img: torch.Tensor, history: list, frame_stack: int) -> torch.Tensor:
    """[current, previous, ...] channel stack (history padded with current at start)."""
    if frame_stack <= 1:
        return img
    tail = history[-(frame_stack - 1):]
    parts = [img] + [tail[i] for i in range(len(tail) - 1, -1, -1)]
    while len(parts) < frame_stack:
        parts.append(img)
    return torch.cat(parts, dim=1)


def _build_teacher(obs_dim: int, action_dim: int, device: str) -> MLPModel:
    obs = TensorDict({"teacher": torch.zeros(1, obs_dim)})
    obs_groups = {"teacher": ("teacher",)}
    dist = {
        "class_name": "GaussianDistribution", "init_std": 0.1,
        "std_type": "scalar", "std_range": (0.03, 0.30),
    }
    return MLPModel(
        obs, obs_groups, "teacher", action_dim,
        hidden_dims=[128, 128, 64], activation="elu",
        obs_normalization=True, distribution_cfg=dist,
    ).to(device)


def _load_teacher(path: str, device: str) -> MLPModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    teacher = _build_teacher(10, 2, device)
    teacher.load_state_dict(ckpt["actor_state_dict"], strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _stats(x: torch.Tensor) -> dict:
    a = x.detach().abs().flatten().cpu().numpy()
    if a.size == 0:
        return {"mean": None, "median": None, "p95": None}
    return {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["teacher", "student"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--export-dir", type=Path,
                    default=REPO_ROOT.parent / "exports" / "robomaster_gimbal_track")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-live-viewer", action="store_true",
                    help="disable the real MuJoCo desktop window (not recommended)")
    ap.add_argument("--viewer-fps", type=float, default=30.0)
    ap.add_argument("--viewer-env", type=int, default=0)
    ap.add_argument("--viewer-env-num", type=int, default=20)
    ap.add_argument("--step-delay", type=float, default=0.08,
                    help="seconds per eval step so the real window motion is visible")
    ap.add_argument("--hold-seconds", type=float, default=10.0,
                    help="keep the real MuJoCo window open after rollout")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device
    vision = args.role == "student"

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards
    import tasks

    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True,
        task_args={"play_random": True, "vision_actor": vision},
    )
    env_cfg.scene.num_envs = args.episodes
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=None)

    if args.role == "teacher":
        policy = _load_teacher(args.checkpoint, device)
    else:
        policy = load_student_checkpoint(args.checkpoint, device)

    robot = env.scene["robot"]
    iy = robot.joint_names.index("gimbal_yaw")
    ip = robot.joint_names.index("gimbal_pitch")

    viewer = None
    if not args.no_live_viewer:
        # HARD REQUIREMENT: evaluation must show the same separated multi-env
        # grid as training (20 S1 robots), not a single tracked robot.  Stage C
        # writes robot/target states in each env's local frame, so use the same
        # display-only offset viewer as train_gimbal_track_distill.py.
        from tools.robomaster.train_gimbal_track_distill import OffsetDisplayLiveViewer
        try:
            n_draw = max(1, min(int(args.viewer_env_num), int(env.sim.num_envs)))
            grid_cols = min(5, n_draw)
            grid_rows = int(math.ceil(n_draw / grid_cols))
            sx, sy = 2.2, 1.45
            display_origins = np.full((int(env.sim.num_envs), 3), 1.0e4, dtype=np.float32)
            for i in range(n_draw):
                r, c = divmod(i, grid_cols)
                display_origins[i] = (float(r) * sx, float(c) * sy, 0.0)
            center = np.array(
                [((grid_rows - 1) * sx) / 2.0, ((grid_cols - 1) * sy) / 2.0, 0.18],
                dtype=np.float64,
            )
            viewer = OffsetDisplayLiveViewer(
                env.sim,
                env_index=args.viewer_env,
                fps=args.viewer_fps,
                env_origins=display_origins,
                max_draw_envs=n_draw,
                show_ui=False,
            ).start()
        except Exception as e:  # noqa: BLE001
            wrapped.close()
            env.close()
            raise RuntimeError(
                "real MuJoCo viewer failed to open; refusing headless fallback: "
                f"{type(e).__name__}: {e}"
            ) from e
        if not viewer.is_running:
            viewer.stop()
            wrapped.close()
            env.close()
            raise RuntimeError(
                "real MuJoCo viewer opened but is not running; refusing headless fallback"
            )
        try:
            import mujoco
            cam = viewer._handle.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = center
            cam.distance = max(9.0, math.hypot(grid_rows * sx, grid_cols * sy) * 1.12)
            cam.azimuth = 135.0
            cam.elevation = -36.0
            print(
                f"[eval-live] camera FREE lookat={tuple(round(float(x), 2) for x in center)} "
                f"distance={cam.distance:.2f} draw_envs={n_draw}/{int(env.sim.num_envs)} "
                f"grid={grid_rows}x{grid_cols}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            viewer.stop()
            wrapped.close()
            env.close()
            raise RuntimeError(f"failed to frame the real MuJoCo camera: {e}") from e
        print(
            f"[eval-live] REAL MuJoCo window opened pid={__import__('os').getpid()} "
            f"env={args.viewer_env} draw_envs={n_draw}/{int(env.sim.num_envs)} "
            f"fps={args.viewer_fps} step_delay={args.step_delay}s",
            flush=True,
        )

    obs, _ = wrapped.reset()
    max_len = int(env.max_episode_length)
    _fs = int(getattr(policy, "frame_stack", 1) or 1) if args.role == "student" else 1
    _hist: list[torch.Tensor] = []

    ey_w, ep_w, comp_w = [], [], []
    ey_t, ep_t = [], []
    inview, gated, overlimit = [], [], []
    jyaw, jpitch, action_smooth = [], [], []
    prev_act = None

    frames = []
    from mjrl.viewer.video import ReplayVideo

    video = None
    if args.video:
        video = ReplayVideo(
            env, str(args.export_dir / f"demo_{args.role}.mp4"),
            fps=20, width=640, height=360, env_index=0,
            camera_distance=3.6, azimuth=135.0, elevation=-32.0, follow=True,
        )
        video.__enter__()

    try:
        for step in range(max_len):
            with torch.inference_mode():
                if args.role == "teacher":
                    act = policy(TensorDict({"teacher": obs["actor"]}), stochastic_output=False)
                else:
                    prop = obs["proprio"] if "proprio" in obs.keys() else None
                    _pd = int(getattr(policy, "proprio_dim", 0) or 0)
                    if prop is not None and _pd and prop.shape[-1] > _pd:
                        prop = prop[..., :_pd]
                    _img_now = obs["actor"]
                    act = policy.act(_frame_stack_input(_img_now, _hist, _fs), prop)

            jp = robot.data.joint_pos
            ey = angle_error(env._track_target_yaw, jp[:, iy]) * DEG
            ep = angle_error(env._track_target_pitch, jp[:, ip]) * DEG
            comp = torch.sqrt(ey ** 2 + ep ** 2)
            inv = ((ey.abs() <= math.degrees(INVIEW_YAW)) & (ep.abs() <= math.degrees(INVIEW_PITCH))).float()
            gate = ((ey.abs() <= math.degrees(GATE)) & (ep.abs() <= math.degrees(GATE))).float()
            ol = (
                (jp[:, iy] < YAW_CTRL[0]) | (jp[:, iy] > YAW_CTRL[1]) |
                (jp[:, ip] < PITCH_CTRL[0]) | (jp[:, ip] > PITCH_CTRL[1])
            ).float()

            ey_w.append(ey); ep_w.append(ep); comp_w.append(comp)
            inview.append(inv); gated.append(gate); overlimit.append(ol)
            jyaw.append(jp[:, iy] * DEG); jpitch.append(jp[:, ip] * DEG)
            if prev_act is not None:
                action_smooth.append((act - prev_act).abs().mean())
            prev_act = act.detach().clone()

            obs, _, _, _ = wrapped.step(act)
            if args.role == "student" and _fs > 1:
                _hist.append(_img_now.detach().clone())
                if len(_hist) > _fs - 1:
                    del _hist[: len(_hist) - (_fs - 1)]
            if video is not None:
                video.update()
            if args.step_delay > 0:
                time.sleep(args.step_delay)
            if (step + 1) % 25 == 0 or step == 0:
                print(
                    f"[eval-live] step {step + 1}/{max_len} "
                    f"mean_comp={float(comp.mean()):.3f}deg "
                    f"in_view={float(inv.mean()):.3f}",
                    flush=True,
                )
        if viewer is not None and args.hold_seconds > 0:
            print(f"[eval-live] rollout done; holding real window {args.hold_seconds:.1f}s", flush=True)
            time.sleep(args.hold_seconds)
    finally:
        if viewer is not None:
            viewer.stop()

    n = max_len
    tail0 = int(math.ceil(0.8 * n))
    Ey = torch.stack(ey_w); Ep = torch.stack(ep_w); Cp = torch.stack(comp_w)
    Ey_t = Ey[tail0:]; Ep_t = Ep[tail0:]

    report = {
        "schema": "robomaster_gimbal_track_eval/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "role": args.role,
        "checkpoint": str(args.checkpoint),
        "episodes": args.episodes,
        "steps_per_episode": n,
        "error_deg": {
            "whole": {
                "yaw": _stats(Ey), "pitch": _stats(Ep), "composite": _stats(Cp),
            },
            "tail": {
                "yaw": _stats(Ey_t), "pitch": _stats(Ep_t),
                "composite": _stats(torch.sqrt(Ey_t ** 2 + Ep_t ** 2)),
            },
        },
        "in_view_ratio": float(torch.cat(inview).mean()),
        "lost_ratio": float(1.0 - torch.cat(inview).mean()),
        "gate_3deg_ratio": float(torch.cat(gated).mean()),
        "over_limit_rate": float(torch.cat(overlimit).mean()),
        "joint_range_deg": {
            "yaw": [float(torch.cat(jyaw).min()), float(torch.cat(jyaw).max())],
            "pitch": [float(torch.cat(jpitch).min()), float(torch.cat(jpitch).max())],
        },
        "action_smoothness_mean_da": float(torch.stack(action_smooth).mean()) if action_smooth else None,
    }

    # Pass criteria (Stage C): mean composite <= 4 deg, in-view >= 0.95, over-limit < 1%.
    mean_comp = report["error_deg"]["whole"]["composite"]["mean"]
    report["meets_target"] = bool(
        mean_comp is not None and mean_comp <= 4.0
        and report["in_view_ratio"] >= 0.95
        and report["over_limit_rate"] < 0.01
    )

    args.export_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.export_dir / f"eval_track_{args.role}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["error_deg"], indent=2))
    print(f"[eval-{args.role}] in-view {report['in_view_ratio']:.3f} "
          f"gate {report['gate_3deg_ratio']:.3f} over-limit {report['over_limit_rate']:.4f} "
          f"meets={report['meets_target']}")
    print(f"[eval-{args.role}] wrote {json_path}")

    _summary(report, args.export_dir / f"summary_{args.role}.png", Ey, Ep,
             torch.cat(jyaw), torch.cat(jpitch))

    if video is not None:
        video.close()
        print(f"[eval-{args.role}] video -> {args.export_dir / f'demo_{args.role}.mp4'}")

    wrapped.close(); env.close()


def _summary(report: dict, png: Path, Ey: torch.Tensor, Ep: torch.Tensor,
             jyaw: torch.Tensor, jpitch: torch.Tensor) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ey = Ey.abs().flatten().cpu().numpy(); ep = Ep.abs().flatten().cpu().numpy()
    ax[0].hist(ey, bins=40, alpha=0.7, label="|eyaw|"); ax[0].hist(ep, bins=40, alpha=0.7, label="|epitch|")
    ax[0].set_title("tracking error (deg)"); ax[0].legend(); ax[0].set_xlabel("deg")
    ax[1].scatter(jyaw.cpu().numpy(), jpitch.cpu().numpy(), s=3, alpha=0.35)
    ax[1].set_title("joint reachable range"); ax[1].set_xlabel("yaw deg"); ax[1].set_ylabel("pitch deg")
    t = np.arange(Ey.shape[0]) / 20.0
    ax[2].plot(t, Ey[:, 0].cpu().numpy(), label="eyaw e0"); ax[2].plot(t, Ep[:, 0].cpu().numpy(), label="epitch e0")
    ax[2].set_title("sample episode"); ax[2].legend(); ax[2].set_xlabel("s")
    fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig)
    print(f"[eval] summary -> {png}")


if __name__ == "__main__":
    main()
