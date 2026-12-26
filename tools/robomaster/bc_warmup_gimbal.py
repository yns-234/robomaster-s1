#!/usr/bin/env python3
"""BC (behavioral-cloning) warmup for Stage A gimbal pointing.

The first PPO run plateaued: pitch reaches <0.3 deg while yaw stays around
5 deg (under-rotation). The scripted controller reaches <0.5 deg straight away,
which proves the environment / actuator / kinematics / action mapping are sound
and that the optimal action is simply the normalized target angle (the target
is already a channel in the observation). This script:

  1. collects scripted demonstrations (obs -> normalized target action);
  2. fits the actor by MSE to that behavior;
  3. self-evaluates on fresh resets;
  4. writes a resumable checkpoint (`model_0.pt`) for a short PPO polish via
     `scripts/train.py --resume --checkpoint <pt>`.

It does not touch rl/mjlab, rl/rsl_rl or scripts.

Usage:
    python tools/robomaster/bc_warmup_gimbal.py
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch
from tensordict import TensorDict

from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.mdp.gimbal import PITCH_CTRL, YAW_CTRL, angle_error

TASK_ID = "robomaster.gimbal"
DEG = 180.0 / math.pi
PITCH_MID = 0.5 * (PITCH_CTRL[0] + PITCH_CTRL[1])
PITCH_HALF = 0.5 * (PITCH_CTRL[1] - PITCH_CTRL[0])
YAW_HALF = YAW_CTRL[1]


def scripted_action(env) -> torch.Tensor:
    yaw = env._gimbal_target_yaw
    pitch = env._gimbal_target_pitch
    return torch.stack(
        (yaw / YAW_HALF, (pitch - PITCH_MID) / PITCH_HALF), dim=-1
    )


def _td(obs_actor: torch.Tensor) -> TensorDict:
    return TensorDict({"actor": obs_actor}, batch_size=torch.Size([obs_actor.shape[0]]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=128)
    ap.add_argument("--collect_steps", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "logs" / "robomaster_s1" / TASK_ID / "bc_warmup" / "model_0.pt"),
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    from mjlab.envs import ManagerBasedRlEnv
    import tasks

    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True, task_args={"play_random": True}
    )
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = 8.0
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    env._gimbal_force_full_range = True

    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards

    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    from mjlab.rl.runner import MjlabOnPolicyRunner

    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cuda:0")
    actor = runner.alg.actor

    # ---- collect scripted demonstrations ----
    obs, _ = wrapped.reset()
    obs_list: list[torch.Tensor] = []
    act_list: list[torch.Tensor] = []
    for _ in range(args.collect_steps):
        a = scripted_action(env)
        obs_list.append(obs["actor"].detach().cpu().clone())
        act_list.append(a.detach().cpu().clone())
        obs, _, dones, _ = wrapped.step(a)

    O = torch.cat(obs_list)
    A = torch.cat(act_list)
    print(
        f"[bc] demos {O.shape[0]}  target action std  yaw {A[:, 0].std():.3f}  "
        f"pitch {A[:, 1].std():.3f}"
    )

    O = O.to("cuda:0")
    A = A.to("cuda:0")
    n = O.shape[0]
    actor.update_normalization(_td(O))

    # ---- BC fit ----
    actor.train()
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    for ep in range(args.epochs):
        perm = torch.randperm(n, device="cuda:0")
        epoch_loss = 0.0
        nb = 0
        for b0 in range(0, n, args.batch):
            idx = perm[b0 : b0 + args.batch]
            pred = actor(_td(O[idx]), stochastic_output=False)
            loss = torch.nn.functional.mse_loss(pred, A[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            nb += 1
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"[bc] epoch {ep:3d} mse {epoch_loss / nb:.5f}")

    # ---- self evaluation on fresh resets ----
    actor.eval()
    with torch.inference_mode():
        obs, _ = wrapped.reset()
        robot = env.scene["robot"]
        iy = robot.joint_names.index("gimbal_yaw")
        ip = robot.joint_names.index("gimbal_pitch")
        ey: list[torch.Tensor] = []
        ep: list[torch.Tensor] = []
        for _ in range(env.max_episode_length):
            a = actor(_td(obs["actor"]), stochastic_output=False)
            obs, _, dones, _ = wrapped.step(a)
            jp = robot.data.joint_pos
            ey.append(angle_error(env._gimbal_target_yaw, jp[:, iy]) * DEG)
            ep.append(angle_error(env._gimbal_target_pitch, jp[:, ip]) * DEG)
        Ey = torch.cat(ey)
        Ep = torch.cat(ep)
        print(
            f"[bc-eval] mean |eyaw| {Ey.abs().mean():.2f}  p95 {Ey.abs().quantile(0.95):.2f}   "
            f"|epitch| {Ep.abs().mean():.2f}  p95 {Ep.abs().quantile(0.95):.2f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = runner.alg.save()
    saved["iter"] = 0
    saved["infos"] = None
    torch.save(saved, str(out))
    print(f"[bc] saved {out}")


if __name__ == "__main__":
    main()
