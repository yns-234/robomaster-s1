"""Offline head calibration for the spatial-softmax gimbal_track student.

The spatial-softmax attention localises the orange target to ~0.7 px, but the
online distillation head is trained on small closed-loop residuals and only
recovers about half of the required proportional gain -> ~6.5 deg one-step lag
error.  This script freezes the encoder + attention, collects (ex, ey, proprio,
teacher residual) pairs from (a) teacher rollouts with exploration noise and
(b) the student's own closed-loop rollout, fits the 2-layer MLP head offline to
convergence, writes a new checkpoint and reports a closed-loop eval.

Usage: python tools/robomaster/finetune_gimbal_head.py --checkpoint <ckpt> --out <dir>
"""
from __future__ import annotations

import argparse, copy, math, os, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

import tools.robomaster.train_gimbal_track_distill as T
from tools.robomaster.vision_models import load_student_checkpoint, student_checkpoint_dict


def collect(student, teacher, device, n_envs=8, steps=200, noise=0.15, play=False, seed=0, use_student=False):
    """Collect (ex, ey, proprio, residual_yaw, residual_pitch) samples."""
    torch.manual_seed(seed)
    env = T._make_env(n_envs, 224, 126, device, play=play, episode_length_s=None)
    w = T._wrap(env)
    obs, _ = w.reset()
    feats, res = [], []
    for t in range(steps):
        with torch.inference_mode():
            ta = T.teacher_forward(teacher, obs["teacher"])
            prop = obs["proprio"]
            img = obs["actor"]
            # attention keypoint via a forward pass (sets last_keypoint)
            _ = student(img, prop)
            kp = student.last_keypoint.detach()
            feats.append(torch.cat([kp, prop], dim=-1).cpu())
            res.append((ta - prop).cpu())
        if use_student:
            with torch.inference_mode():
                step = student.act(img, prop)
        else:
            step = (ta + torch.randn_like(ta) * noise) if noise > 0 else ta
        obs, _, _, _ = w.step(step)
    w.close(); env.close()
    return torch.cat(feats), torch.cat(res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher-checkpoint", default=r"logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fit-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-episodes", type=int, default=12)
    args = p.parse_args()
    dev = args.device
    t0 = time.time()
    student = load_student_checkpoint(args.checkpoint, device=dev)
    student.eval()
    assert getattr(student, "spatial_softmax", False), "needs spatial_softmax student"
    teacher = T.load_teacher(args.teacher_checkpoint, dev)
    # freeze encoder + attention
    for prm in student.parameters():
        prm.requires_grad_(False)

    parts = []
    print("[hf] collecting teacher+noise (play=False DR)...", flush=True)
    parts.append(collect(student, teacher, dev, n_envs=8, steps=220, noise=0.18, play=False, seed=1))
    print("[hf] collecting teacher (play=True clean, noise 0.10)...", flush=True)
    parts.append(collect(student, teacher, dev, n_envs=8, steps=150, noise=0.10, play=True, seed=2))
    print("[hf] collecting student closed-loop (play=True)...", flush=True)
    parts.append(collect(student, teacher, dev, n_envs=8, steps=150, noise=0.0, play=True, seed=3, use_student=True))
    X = torch.cat([q[0] for q in parts]).to(dev); Y = torch.cat([q[1] for q in parts]).to(dev)
    print(f"[hf] dataset {tuple(X.shape)}  residual std yaw={float(Y[:,0].std()):.4f} pitch={float(Y[:,1].std()):.4f}  t={time.time()-t0:.0f}s", flush=True)

    head = copy.deepcopy(student.head).to(dev)
    for prm in head.parameters():
        prm.requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.fit_steps, eta_min=args.lr * 0.05)
    N = len(X)
    for step in range(args.fit_steps):
        idx = torch.randint(0, N, (args.batch_size,), device=dev)
        pred = head(X[idx])
        loss = F.mse_loss(pred, Y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step in (0, 200, 600, 1200, args.fit_steps - 1):
            with torch.no_grad():
                pr = head(X)
                my = float(F.mse_loss(pr[:, 0], Y[:, 0])); mp = float(F.mse_loss(pr[:, 1], Y[:, 1]))
            print(f"[hf] step {step:4d} loss={float(loss):.6f} | yaw RMSE={math.sqrt(my)*250:.2f}deg pitch RMSE={math.sqrt(mp)*27.5:.2f}deg", flush=True)
    student.head = head
    student.eval()
    # sanity: closed-loop eval (same as training-time eval)
    class A: image_width = 224; image_height = 126; eval_episodes = args.eval_episodes
    ev = T.run_eval(student, A(), dev, n_episodes=args.eval_episodes)
    print(f"[hf] closed-loop eval ({args.eval_episodes} eps): comp={ev['mean_composite_deg']:.3f} tail={ev['tail_mean_composite_deg']:.3f} "
          f"yaw={ev['mean_yaw_deg']:.2f} pitch={ev['mean_pitch_deg']:.2f} in_view={ev['in_view_ratio']:.3f} gate3={ev['gate_3deg_ratio']:.3f} over={ev['over_limit_rate']:.4f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    ck = student_checkpoint_dict(student, image_width=224, image_height=126, action_dim=2,
                                 teacher_checkpoint=args.teacher_checkpoint, iteration=-1)
    torch.save(ck, args.out / "student_headfit.pt")
    print(f"[hf] saved {args.out / 'student_headfit.pt'}", flush=True)


if __name__ == "__main__":
    main()