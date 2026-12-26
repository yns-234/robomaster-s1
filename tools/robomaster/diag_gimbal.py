#!/usr/bin/env python3
"""Diagnose Stage A gimbal pointing: scripted tracking vs trained policy.

Scripted mode feeds the desired joint target straight through the action term
(no policy), isolating the environment / actuator / kinematics from the RL
policy.  Policy mode loads the newest checkpoint.

Usage:
    python tools/robomaster/diag_gimbal.py --mode scripted
    python tools/robomaster/diag_gimbal.py --mode policy
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.gimbal import PITCH_CTRL, YAW_CTRL, angle_error

TASK_ID = "robomaster.gimbal"
DEG = 180.0 / math.pi
PITCH_MID = 0.5 * (PITCH_CTRL[0] + PITCH_CTRL[1])
PITCH_HALF = 0.5 * (PITCH_CTRL[1] - PITCH_CTRL[0])
YAW_HALF = YAW_CTRL[1]


def _make_env(num_envs: int):
    from mjlab.envs import ManagerBasedRlEnv

    import tasks

    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True, task_args={"play_random": True}
    )
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = 8.0
    return ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")


def _scripted_action(env) -> torch.Tensor:
    n = env.num_envs
    yaw = env._gimbal_target_yaw
    pitch = env._gimbal_target_pitch
    a_yaw = yaw / YAW_HALF
    a_pitch = (pitch - PITCH_MID) / PITCH_HALF
    return torch.stack((a_yaw, a_pitch), dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["scripted", "policy"], default="scripted")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    env = _make_env(args.episodes)

    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards
    import tasks

    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    policy = None

    if args.mode == "policy":
        from mjlab.rl.runner import MjlabOnPolicyRunner
        from mjrl.checkpoint import newest_checkpoint

        ckpt = newest_checkpoint(REPO_ROOT / "logs" / "robomaster_s1" / TASK_ID)
        print(f"[diag] checkpoint {ckpt}")
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cuda:0")
        runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = wrapped.reset()
    robot = env.scene["robot"]
    iy, ip = robot.joint_names.index("gimbal_yaw"), robot.joint_names.index("gimbal_pitch")

    recs = [[] for _ in range(args.episodes)]
    done = torch.zeros(args.episodes, dtype=torch.bool, device=env.device)
    max_steps = env.max_episode_length

    for step in range(max_steps):
        jp = robot.data.joint_pos
        jyaw, jpitch = jp[:, iy], jp[:, ip]
        eyaw = angle_error(env._gimbal_target_yaw, jyaw)
        epitch = angle_error(env._gimbal_target_pitch, jpitch)

        if args.mode == "policy":
            with torch.inference_mode():
                actions = policy(obs)
        else:
            actions = _scripted_action(env)
        obs, _, dones, _ = wrapped.step(actions)

        for k in range(args.episodes):
            if done[k]:
                continue
            recs[k].append((float(eyaw[k]) * DEG, float(epitch[k]) * DEG,
                            float(jyaw[k]) * DEG, float(jpitch[k]) * DEG,
                            float(env._gimbal_target_yaw[k]) * DEG,
                            float(env._gimbal_target_pitch[k]) * DEG))
        done = done | dones.bool()
        if bool(done.all()):
            break

    print(f"\n=== {args.mode} : {args.episodes} episodes ===")
    for i, r in enumerate(recs):
        a = np.asarray(r)
        ey, ep = a[:, 0], a[:, 1]
        tail = slice(-max(1, len(a) // 5), None)
        print(
            f"ep{i}: tgt(yaw {a[0,4]:+7.1f}, pitch {a[0,5]:+6.1f})  "
            f"final(jyaw {a[-1,2]:+7.1f}, jpitch {a[-1,3]:+6.1f})  "
            f"err mean(yaw {np.mean(ey):+5.1f}, pitch {np.mean(ep):+5.1f})  "
            f"tail(yaw {np.mean(ey[tail]):+5.1f}, pitch {np.mean(ep[tail]):+5.1f})  "
            f"max|ey| {np.max(np.abs(ey)):.1f} max|ep| {np.max(np.abs(ep)):.1f}"
        )

    all_ey = np.concatenate([np.asarray(r)[:, 0] for r in recs])
    all_ep = np.concatenate([np.asarray(r)[:, 1] for r in recs])
    print(f"\npooled mean |eyaw| {np.mean(np.abs(all_ey)):.2f} deg  |epitch| {np.mean(np.abs(all_ep)):.2f} deg")
    print(f"pooled p95 |eyaw| {np.percentile(np.abs(all_ey),95):.2f}  |epitch| {np.percentile(np.abs(all_ep),95):.2f}")


if __name__ == "__main__":
    main()
