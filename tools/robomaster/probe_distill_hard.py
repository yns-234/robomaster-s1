#!/usr/bin/env python3
"""Probe teacher action statistics + camera frames for the hard distillation."""
from __future__ import annotations
import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tasks.robomaster.vision_avoid_hard.constants import S1_V2_XML
from tools.robomaster.vision_models import load_teacher_checkpoint, teacher_forward

TASK_ID = "robomaster.vision_avoid_hard"
TEACHER_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1_v2" / "robomaster.vision_avoid_hard"
from mjrl.checkpoint import newest_checkpoint


def stats(tag, acts):
    a = acts.detach().cpu()
    print(f"[{tag}] n={a.shape[0]} shape={tuple(a.shape)}")
    for ch, name in enumerate(["vx", "vy", "wz"]):
        c = a[:, ch]
        print(f"  {name}: mean={c.mean():+.3f} std={c.std():.3f} min={c.min():+.3f} max={c.max():+.3f}")


def main():
    import tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjrl.replay import skip_rewards

    ckpt = newest_checkpoint(TEACHER_LOG_ROOT)
    print("ckpt", ckpt)
    teacher = load_teacher_checkpoint(ckpt, device="cpu", obs_dim=33)
    teacher.eval()

    for play in (False, True):
        cfg = tasks.load_env_cfg(
            TASK_ID, asset=S1_V2_XML, play=play,
            task_args={"play_random": True, "vision_actor": True},
        )
        cfg.scene.num_envs = 16
        env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        skip_rewards(env)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
        obs, _ = wrapped.reset()
        acts_all = []
        for step in range(30):
            with torch.inference_mode():
                a = teacher_forward(teacher, obs["teacher"])
            acts_all.append(a.clone())
            obs, _, _, _ = wrapped.step(a)
        acts = torch.cat(acts_all, dim=0)
        stats(f"play={play} teacher", acts)
        img = obs["actor"]
        print(f"  image shape={tuple(img.shape)} min={img.min():.3f} max={img.max():.3f} mean={img.mean():.3f}")
        # save a frame
        out = REPO_ROOT.parents[1] / "exports" / "robomaster_vision_4c_hard" / "live"
        out.mkdir(parents=True, exist_ok=True)
        frame = (img[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
        try:
            from PIL import Image
            Image.fromarray(frame).save(out / f"probe_frame_play{int(play)}.png")
            print("  saved frame", out / f"probe_frame_play{int(play)}.png")
        except Exception as e:
            print("  frame save skipped:", e)
        env.close()


if __name__ == "__main__":
    main()
