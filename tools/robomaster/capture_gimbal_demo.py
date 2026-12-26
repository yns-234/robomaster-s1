#!/usr/bin/env python3
"""Capture Stage A gimbal demo media (offscreen) with a fixed, visible target.

The evaluation ReplayVideo follows the robot and can leave the random target
off-frame. This script builds a single-env scene, forces a fixed front/side
target, drives the BC/PPO policy to settle, and writes:

  * ``demo.mp4``        -- short clip of the gimbal acquiring the target
  * ``window_latest.png`` / ``live/window_latest.png`` -- settled still frame

Camera is a WORLD free camera looking at the robot so the chassis, gimbal and
target are all framed. It does not touch rl/mjlab, rl/rsl_rl or scripts.

Usage:
    python tools/robomaster/capture_gimbal_demo.py --checkpoint <model.pt>
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.gimbal import target_position

TASK_ID = "robomaster.gimbal"
DEG = 180.0 / math.pi


def _make_env():
    from mjlab.envs import ManagerBasedRlEnv
    import tasks

    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True, task_args={"play_random": False}
    )
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = 8.0
    return ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")


def _force_target(env, yaw_rad: float, pitch_rad: float, dist: float) -> None:
    import mujoco  # noqa: F401  (kept for parity with the reset path)

    dev = env.device
    yaw = torch.tensor([yaw_rad], device=dev)
    pitch = torch.tensor([pitch_rad], device=dev)
    dist = torch.tensor([dist], device=dev)
    env._gimbal_target_yaw[0] = yaw[0]
    env._gimbal_target_pitch[0] = pitch[0]
    env._gimbal_target_dist[0] = dist[0]
    pos = target_position(yaw, pitch, dist, base_z=0.08)[0]
    env._gimbal_target_pos[0] = pos
    env._gimbal_hold_steps[0] = 0
    env._gimbal_success[0] = False
    qpos = env.sim.data.qpos
    qadr = env._gimbal_target_qadr
    qpos[0, qadr[0]] = float(pos[0])
    qpos[0, qadr[1]] = float(pos[1])
    qpos[0, qadr[2]] = float(pos[2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", type=Path,
                    default=REPO_ROOT.parent.parent / "exports" / "robomaster_gimbal")
    ap.add_argument("--yaw-deg", type=float, default=20.0)
    ap.add_argument("--pitch-deg", type=float, default=-6.0)
    ap.add_argument("--dist", type=float, default=1.4)
    ap.add_argument("--steps", type=int, default=70)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    import tasks
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjlab.viewer import ViewerConfig

    env = _make_env()
    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cuda:0")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = wrapped.reset()
    _force_target(
        env,
        math.radians(args.yaw_deg),
        math.radians(args.pitch_deg),
        args.dist,
    )

    # Offscreen renderer: WORLD free camera, oblique, framing robot + target.
    cfg = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        entity_name=None,
        width=args.width,
        height=args.height,
        distance=3.2,
        elevation=-12.0,
        azimuth=135.0,
        lookat=(0.3, 0.0, 0.2),
        geom_group=(1, 1, 1, 1, 1, 1),
    )
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    renderer = OffscreenRenderer(
        env.sim.mj_model, cfg, env.scene,
        sim_model=env.sim.model, expanded_fields=env.sim.expanded_fields,
    )
    renderer.initialize()

    frames: list[np.ndarray] = []
    settled = None
    for _ in range(args.steps):
        with torch.inference_mode():
            actions = policy(obs)
        obs, _, dones, _ = wrapped.step(actions)
        # Re-force the fixed target: a success/reset would otherwise re-sample it.
        _force_target(
            env,
            math.radians(args.yaw_deg),
            math.radians(args.pitch_deg),
            args.dist,
        )
        renderer.update(env.sim.data)
        frame = renderer.render()
        frames.append(frame)
        settled = frame

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "live").mkdir(parents=True, exist_ok=True)

    # Settled still.
    Image.fromarray(settled).save(out_dir / "window_latest.png")
    Image.fromarray(settled).save(out_dir / "live" / "window_latest.png")

    # MP4 clip (repeat settled frame at the tail so it holds).
    import imageio_ffmpeg

    mp4 = out_dir / "demo.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(mp4), (args.width, args.height), fps=30,
        codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=1, ffmpeg_log_level="error",
    )
    next(writer)
    hold = max(1, 30 - len(frames))
    for f in frames + [settled] * hold:
        writer.send(f)
    writer.close()
    renderer.close()

    print(f"[capture] wrote {mp4}")
    print(f"[capture] wrote {out_dir / 'window_latest.png'}")


if __name__ == "__main__":
    main()
