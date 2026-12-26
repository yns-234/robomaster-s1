"""Diagnose why the gimbal_track vision student BC loss plateaus.

Prints teacher label stats, student prediction stats and image stats, saves a
handful of 160x90 actor frames (upscaled) plus an orange-blob centroid check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import train_gimbal_track_distill as D  # noqa: E402
from vision_models import load_student_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=None)
    ap.add_argument("--teacher-checkpoint", default=r"logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt")
    ap.add_argument("--out-dir", type=Path, default=(Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_gimbal_track', 'live', 'diag')))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--explore-std", type=float, default=0.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0"
    teacher = D.load_teacher(args.teacher_checkpoint, device)
    student = load_student_checkpoint(args.student, device=device) if args.student else None

    env = D._make_env(args.num_envs, 160, 90, device, play=args.play)
    wrapped = D._wrap(env)
    robot = env.scene["robot"]
    iy = robot.joint_names.index("gimbal_yaw")
    ip = robot.joint_names.index("gimbal_pitch")
    obs, _ = wrapped.reset()

    ya, pa, pr_y, pr_p, prop_s, jy_l, jp_l, bear_y, bear_p, cen_x, cen_y = ([] for _ in range(11))
    frame_saved = 0
    by0_l, bp0_l = [], []
    for t in range(args.steps):
        with torch.inference_mode():
            ta = D.teacher_forward(teacher, obs["teacher"])
            prop = D._proprio(obs)
            pred = student(obs["actor"], prop) if student is not None else None
        img = obs["actor"]
        if t == 0:
            print("obs keys:", list(obs.keys()))
            print("actor shape/dtype/min/max/mean:", tuple(img.shape), img.dtype, float(img.min()), float(img.max()), float(img.mean()))
            print("proprio[:4]:", prop[:4].tolist() if prop is not None else None)
        ya.append(ta[:, 0].float().cpu()); pa.append(ta[:, 1].float().cpu())
        if pred is not None:
            pr_y.append(pred[:, 0].float().cpu()); pr_p.append(pred[:, 1].float().cpu())
        if prop is not None:
            prop_s.append(prop.float().cpu())
        jp = robot.data.joint_pos
        jy = jp[:, iy].float().cpu() * 180 / 3.14159265
        jpitch = jp[:, ip].float().cpu() * 180 / 3.14159265
        jy_l.append(jy); jp_l.append(jpitch)
        ty = env._track_target_yaw.float().cpu() * 180 / 3.14159265
        tp = env._track_target_pitch.float().cpu() * 180 / 3.14159265
        bear_y.append(ty - jy); bear_p.append(tp - jpitch)
        by0_l.append(float(ty[0] - jy[0])); bp0_l.append(float(tp[0] - jpitch[0]))
        # orange blob centroid on env 0's frame (R high, G mid, B low)
        im = img[0].detach().float().cpu()
        R, G, B = im[0], im[1], im[2]
        mask = (R > 0.55) & (G > 0.08) & (G < 0.62) & (B < 0.35) & (R - B > 0.3)
        n = int(mask.sum())
        if n > 0:
            ys, xs = torch.nonzero(mask, as_tuple=True)
            cen_x.append(float(xs.float().mean()) / 160.0 * 2 - 1)
            cen_y.append(float(ys.float().mean()) / 90.0 * 2 - 1)
        else:
            cen_x.append(float("nan")); cen_y.append(float("nan"))
        if frame_saved < 4 and t in (0, 5, 10, 20):
            arr = (im.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
            try:
                from PIL import Image
                Image.fromarray(arr).resize((640, 360), Image.NEAREST).save(args.out_dir / f"frame_t{t:02d}.png")
            except Exception as e:  # pragma: no cover
                print("save frame err", e)
            frame_saved += 1
        step_act = ta + torch.randn_like(ta) * args.explore_std if args.explore_std > 0 else ta
        obs, _, _, _ = wrapped.step(step_act)

    def cat(l):
        return torch.cat(l) if l else None

    ya, pa = cat(ya), cat(pa)
    print("teacher yaw action (norm): mean %.4f std %.4f min %.4f max %.4f" % (ya.mean(), ya.std(), ya.min(), ya.max()))
    print("teacher pitch action (norm): mean %.4f std %.4f min %.4f max %.4f" % (pa.mean(), pa.std(), pa.min(), pa.max()))
    print("-> teacher yaw deg: mean %.2f std %.2f | pitch deg: mean %.2f std %.2f" % (
        ya.mean() * 250, ya.std() * 250, pa.mean() * 27.5 + 7.5, pa.std() * 27.5))
    jy_l, jp_l = cat(jy_l), cat(jp_l)
    print("gimbal yaw deg: mean %.2f std %.2f | pitch deg: mean %.2f std %.2f" % (jy_l.mean(), jy_l.std(), jp_l.mean(), jp_l.std()))
    by, bp = cat(bear_y), cat(bear_p)
    print("bearing (target - gimbal) deg: yaw mean %.2f std %.2f | pitch mean %.2f std %.2f | |yaw|>15: %.2f  >30: %.2f | |pitch|>10: %.2f | p95 |yaw| %.1f" % (by.mean(), by.std(), bp.mean(), bp.std(), float((by.abs()>15).float().mean()), float((by.abs()>30).float().mean()), float((bp.abs()>10).float().mean()), float(by.abs().quantile(0.95))))
    if pr_y:
        ry, rp = cat(pr_y), cat(pr_p)
        print("student yaw pred (norm): mean %.4f std %.4f | target mean %.4f std %.4f" % (ry.mean(), ry.std(), ya.mean(), ya.std()))
        print("student pitch pred (norm): mean %.4f std %.4f | target mean %.4f std %.4f" % (rp.mean(), rp.std(), pa.mean(), pa.std()))
        mse = float(((ry - ya) ** 2).mean() + ((rp - pa) ** 2).mean())
        print("student MSE vs teacher: %.5f  (yaw MSE %.5f, pitch MSE %.5f)" % (mse, float(((ry - ya) ** 2).mean()), float(((rp - pa) ** 2).mean())))
        corr_y = float(torch.corrcoef(torch.stack([ry, ya]))[0, 1]) if ry.std() > 1e-6 else float("nan")
        corr_p = float(torch.corrcoef(torch.stack([rp, pa]))[0, 1]) if rp.std() > 1e-6 else float("nan")
        print("corr(student, teacher): yaw %.3f pitch %.3f" % (corr_y, corr_p))
        print("pred yaw deg: mean %.2f std %.2f ; pred pitch deg: mean %.2f std %.2f" % (
            ry.mean() * 250, ry.std() * 250, rp.mean() * 27.5 + 7.5, rp.std() * 27.5))
    cx = torch.tensor(cen_x); cy = torch.tensor(cen_y)
    by0t = torch.tensor(by0_l); bp0t = torch.tensor(bp0_l)
    ok = ~torch.isnan(cx)
    print("orange blob found in %d/%d env-0 frames" % (int(ok.sum()), len(cen_x)))
    if ok.sum() > 3:
        print("corr(centroid_x, bearing_yaw) = %.3f ; corr(centroid_y, bearing_pitch) = %.3f" % (
            float(torch.corrcoef(torch.stack([cx[ok], by0t[ok]]))[0, 1]),
            float(torch.corrcoef(torch.stack([cy[ok], bp0t[ok]]))[0, 1])))
    wrapped.close(); env.close()


if __name__ == "__main__":
    main()


