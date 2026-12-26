#!/usr/bin/env python3
"""Compare 4a vs hard teacher raw-action distributions on clean expert rollouts."""
from __future__ import annotations
import sys, glob
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.robomaster.vision_models import load_teacher_checkpoint, teacher_forward


def stats(tag, acts):
    a = acts.detach().cpu()
    print(f"[{tag}] n={a.shape[0]}")
    for ch, name in enumerate(["vx", "vy", "wz"]):
        c = a[:, ch]
        print(f"  {name}: mean={c.mean():+.3f} std={c.std():.3f} min={c.min():+.3f} max={c.max():+.3f}")


def rollout(task, asset, ckpt, obs_dim, label, play_random=True):
    import tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards
    teacher = load_teacher_checkpoint(ckpt, device="cpu", obs_dim=obs_dim)
    teacher.eval()
    ta = {"play_random": play_random}
    if task != "robomaster.vision_avoid":
        ta["vision_actor"] = True
    cfg = tasks.load_env_cfg(task, asset=asset, play=True, task_args=ta)
    cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    skip_rewards(env)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
    obs, _ = wrapped.reset()
    acts = []
    for _ in range(40):
        with torch.inference_mode():
            a = teacher_forward(teacher, obs["teacher"])
        acts.append(a.clone())
        obs, _, _, _ = wrapped.step(a)
    stats(label, torch.cat(acts, 0))
    env.close()


def main():
    from tasks.robomaster.common.assets import S1_XML
    from tasks.robomaster.vision_avoid_hard.constants import S1_V2_XML
    a4 = sorted(glob.glob(str(REPO_ROOT / "logs/robomaster_s1/robomaster.avoid/*/model_799.pt")))[-1]
    hard = sorted(glob.glob(str(REPO_ROOT / "logs/robomaster_s1_v2/robomaster.vision_avoid_hard/*/model_799.pt")))[-1]
    print("4a ckpt", a4)
    print("hard ckpt", hard)
    rollout("robomaster.vision_avoid", S1_XML, a4, 27, "4a teacher clean")
    rollout("robomaster.vision_avoid_hard", S1_V2_XML, hard, 33, "hard teacher clean")


if __name__ == "__main__":
    main()
