#!/usr/bin/env python3
"""Stage C teacher: BC warmup for the privileged low-dim gimbal-track actor.

The scripted tracker feeds the normalized moving-target angle straight through
the action term (proportional to the target bearing).  We collect scripted
demonstrations, fit the actor by MSE, and save a runner-loadable checkpoint
(``actor_state_dict`` / ``critic_state_dict``) used both as the Stage C teacher
and as a PPO resume starting point.

Does not touch rl/mjlab, rl/rsl_rl or scripts.

Usage:
    python tools/robomaster/train_gimbal_track_teacher.py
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
from tasks.robomaster.common.mdp.gimbal import PITCH_CTRL, YAW_CTRL

TASK_ID = "robomaster.gimbal_track"
DEG = 180.0 / math.pi
PITCH_MID = 0.5 * (PITCH_CTRL[0] + PITCH_CTRL[1])
PITCH_HALF = 0.5 * (PITCH_CTRL[1] - PITCH_CTRL[0])
YAW_HALF = YAW_CTRL[1]

#: Lead-compensator time (s): command target angle ahead by ``LEAD`` seconds of
#: target velocity, cancelling the position-servo's first-order tracking lag.
LEAD_S: float = 0.05


def _scripted_action(env) -> torch.Tensor:
    yaw = env._track_target_yaw
    pitch = env._track_target_pitch
    t = env._track_t
    vy = (env._track_amp_yaw * 2.0 * math.pi * env._track_freq_yaw
          * torch.cos(2.0 * math.pi * env._track_freq_yaw * t + env._track_phase_yaw))
    vp = (env._track_amp_pitch * 2.0 * math.pi * env._track_freq_pitch
          * torch.cos(2.0 * math.pi * env._track_freq_pitch * t + env._track_phase_pitch))
    cmd_yaw = (yaw + LEAD_S * vy).clamp(YAW_CTRL[0], YAW_CTRL[1])
    cmd_pitch = (pitch + LEAD_S * vp).clamp(PITCH_CTRL[0], PITCH_CTRL[1])
    return torch.stack((cmd_yaw / YAW_HALF, (cmd_pitch - PITCH_MID) / PITCH_HALF), dim=-1)


def _td(obs: torch.Tensor) -> TensorDict:
    return TensorDict({"actor": obs}, batch_size=torch.Size([obs.shape[0]]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=128)
    ap.add_argument("--collect_steps", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "logs" / "robomaster_s1" / TASK_ID / "teacher_best.pt"),
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    from mjlab.envs import ManagerBasedRlEnv
    import tasks

    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True, task_args={"play_random": True, "vision_actor": False}
    )
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = 12.0
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")

    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards

    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    from mjlab.rl.runner import MjlabOnPolicyRunner

    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cuda:0")
    actor = runner.alg.actor

    obs, _ = wrapped.reset()
    obs_list: list[torch.Tensor] = []
    act_list: list[torch.Tensor] = []
    for _ in range(args.collect_steps):
        a = _scripted_action(env)
        obs_list.append(obs["actor"].detach().cpu().clone())
        act_list.append(a.detach().cpu().clone())
        obs, _, dones, _ = wrapped.step(a)

    O = torch.cat(obs_list).to("cuda:0")
    A = torch.cat(act_list).to("cuda:0")
    n = O.shape[0]
    print(f"[teacher] demos {n}  action std yaw {A[:,0].std():.3f} pitch {A[:,1].std():.3f}")

    actor.update_normalization(_td(O))
    actor.train()
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    for ep in range(args.epochs):
        perm = torch.randperm(n, device="cuda:0")
        loss_sum = 0.0
        nb = 0
        for b0 in range(0, n, args.batch):
            idx = perm[b0 : b0 + args.batch]
            pred = actor(_td(O[idx]), stochastic_output=False)
            loss = torch.nn.functional.mse_loss(pred, A[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            nb += 1
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"[teacher] epoch {ep:3d} mse {loss_sum / nb:.5f}")

    # Self eval: tracking error on a fresh rollout.
    actor.eval()
    with torch.inference_mode():
        obs, _ = wrapped.reset()
        robot = env.scene["robot"]
        iy = robot.joint_names.index("gimbal_yaw")
        ip = robot.joint_names.index("gimbal_pitch")
        from tasks.robomaster.common.mdp.gimbal import angle_error

        ey, ep = [], []
        for _ in range(env.max_episode_length):
            a = actor(_td(obs["actor"]), stochastic_output=False)
            obs, _, _, _ = wrapped.step(a)
            jp = robot.data.joint_pos
            ey.append(angle_error(env._track_target_yaw, jp[:, iy]) * DEG)
            ep.append(angle_error(env._track_target_pitch, jp[:, ip]) * DEG)
        Ey = torch.cat(ey); Ep = torch.cat(ep)
        print(
            f"[teacher-eval] mean |eyaw| {Ey.abs().mean():.2f} p95 {Ey.abs().quantile(0.95):.2f}  "
            f"|epitch| {Ep.abs().mean():.2f} p95 {Ep.abs().quantile(0.95):.2f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = runner.alg.save()
    saved["iter"] = 0
    saved["infos"] = None
    torch.save(saved, str(out))
    print(f"[teacher] saved {out}")


if __name__ == "__main__":
    main()
