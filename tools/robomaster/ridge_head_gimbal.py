#!/usr/bin/env python3
"""Offline linear (ridge) head calibration for the gimbal_track student.

The MLP under-recovers the proportional gain; the gain sweep (see
``gain_sweep_gimbal.py``) plateaus around 5.7 deg and cannot reach <=4 deg.
Here we collect teacher residual targets ``Y = teacher_action - proprio`` from
teacher+noise / clean / student-closed-loop rollouts, fit a static linear map

    residual = [ex, ey, prop_yaw, prop_pitch, 1] . W

by closed-form ridge regression, and close the loop with a thin wrapper that
reuses the frozen encoder + spatial-softmax keypoint.  No training step, no
other process touched.

Outputs:
    ``ridge_report.json`` -- dataset stats, per-lambda offline fit + closed-loop metrics
    ``student_ridge_lam<...>.pt`` -- saved only if a lambda meets the Stage C threshold
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

import tools.robomaster.train_gimbal_track_distill as T
import tools.robomaster.finetune_gimbal_head as FH
from tools.robomaster.vision_models import load_student_checkpoint

EXPORTS_ROOT = (Path(__file__).resolve().parents[2] / 'exports')
DEFAULT_STUDENT = EXPORTS_ROOT / "robomaster_gimbal_track" / "distill_v4_ss_round2" / "student_best.pt"
DEFAULT_TEACHER = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.gimbal_track" / "teacher_best.pt"
DEFAULT_OUT = EXPORTS_ROOT / "robomaster_gimbal_track" / "gain_calib"

FEATURE_NAMES = ["ex", "ey", "prop_yaw", "prop_pitch", "bias"]


class RidgeWrapper(torch.nn.Module):
    """Thin closed-loop wrapper: frozen student keypoint + linear residual head."""

    def __init__(self, student: torch.nn.Module, W: torch.Tensor):
        super().__init__()
        self.student = student
        for p in self.student.parameters():
            p.requires_grad_(False)
        self.W = torch.nn.Parameter(W.detach().clone(), requires_grad=False)

    def forward(self, image: torch.Tensor, proprio: torch.Tensor | None = None):
        with torch.no_grad():
            _ = self.student(image, proprio)
        kp = self.student.last_keypoint.detach()
        n = kp.shape[0]
        prop = proprio.reshape(n, -1).to(kp.dtype)
        ones = torch.ones(n, 1, device=kp.device, dtype=kp.dtype)
        x = torch.cat([kp, prop, ones], dim=-1)
        residual = x @ self.W
        return prop + residual

    def act(self, image: torch.Tensor, proprio: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        return self.forward(image, proprio)


def _collect_all(student, teacher, device, n_envs: int, steps: int, seed: int):
    parts = []
    # teacher + exploration noise (DR, play=False)
    parts.append(FH.collect(student, teacher, device, n_envs=n_envs, steps=steps,
                           noise=0.18, play=False, seed=seed + 1))
    # teacher clean (play=True)
    parts.append(FH.collect(student, teacher, device, n_envs=n_envs, steps=int(steps * 0.7),
                           noise=0.10, play=True, seed=seed + 2))
    # student closed-loop (play=True)
    parts.append(FH.collect(student, teacher, device, n_envs=n_envs, steps=int(steps * 0.7),
                           noise=0.0, play=True, seed=seed + 3, use_student=True))
    X = torch.cat([p[0] for p in parts], dim=0).float()
    Y = torch.cat([p[1] for p in parts], dim=0).float()
    return X, Y


def ridge_fit(X: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    n_feat = X.shape[1]
    A = X.T @ X + lam * torch.eye(n_feat, device=X.device, dtype=X.dtype)
    B = X.T @ Y
    return torch.linalg.solve(A, B)


def _offline_metrics(Y: torch.Tensor, Yhat: torch.Tensor) -> dict:
    out = {}
    for ch, name in enumerate(["yaw", "pitch"]):
        y = Y[:, ch]; yh = Yhat[:, ch]
        v = y - y.mean()
        corr = float((v * (yh - yh.mean())).sum() / (v.norm() * (yh - yh.mean()).norm() + 1e-8))
        out[name] = {
            "corr": round(corr, 4),
            "rmse": round(float(torch.sqrt(((y - yh) ** 2).mean())), 4),
            "std": round(float(y.std()), 4),
        }
    return out


def _eval_args(n: int) -> SimpleNamespace:
    return SimpleNamespace(image_width=224, image_height=126, eval_episodes=n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(DEFAULT_STUDENT))
    ap.add_argument("--teacher-checkpoint", default=str(DEFAULT_TEACHER))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lambdas", default="0.0,1e-3,1e-2,1e-1,1.0,10.0")
    ap.add_argument("--collect-envs", type=int, default=8)
    ap.add_argument("--collect-steps", type=int, default=220)
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    student = load_student_checkpoint(args.checkpoint, device)
    teacher = T.load_teacher(args.teacher_checkpoint, device)

    t0 = time.time()
    print("[ridge] collecting teacher/student samples ...", flush=True)
    X, Y = _collect_all(student, teacher, device, args.collect_envs, args.collect_steps, args.seed)
    print(f"[ridge] dataset X={tuple(X.shape)} Y={tuple(Y.shape)} "
          f"Y std yaw={float(Y[:,0].std()):.4f} pitch={float(Y[:,1].std()):.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # Add bias column to X.
    ones = torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)
    Xb = torch.cat([X, ones], dim=1)

    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    report: dict = {
        "base_checkpoint": args.checkpoint,
        "teacher_checkpoint": args.teacher_checkpoint,
        "device": device,
        "dataset": {"n": int(X.shape[0]), "x_features": FEATURE_NAMES},
        "ridge": [],
        "best": None,
        "saved_checkpoints": [],
    }

    for lam in lambdas:
        W = ridge_fit(Xb, Y, lam)
        Yhat = Xb @ W
        off = _offline_metrics(Y, Yhat)
        # closed-loop eval with the ridge wrapper
        torch.manual_seed(args.seed)
        wrapper = RidgeWrapper(student, W).to(device)
        try:
            m = T.run_eval(wrapper, _eval_args(args.eval_episodes), device,
                           n_episodes=args.eval_episodes)
            cl = {
                "mean_composite_deg": round(m["mean_composite_deg"], 4),
                "tail_mean_composite_deg": round(m["tail_mean_composite_deg"], 4),
                "p95_composite_deg": round(m["p95_composite_deg"], 4),
                "in_view_ratio": round(m["in_view_ratio"], 4),
                "gate_3deg_ratio": round(m["gate_3deg_ratio"], 4),
                "over_limit_rate": round(m["over_limit_rate"], 4),
                "mean_yaw_deg": round(m["mean_yaw_deg"], 4),
                "mean_pitch_deg": round(m["mean_pitch_deg"], 4),
            }
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("[ridge] OOM, waiting 60s, retrying 6 episodes", flush=True)
                time.sleep(60)
                torch.cuda.empty_cache()
                torch.manual_seed(args.seed)
                wrapper = RidgeWrapper(student, W).to(device)
                m = T.run_eval(wrapper, _eval_args(6), device, n_episodes=6)
                cl = {
                    "mean_composite_deg": round(m["mean_composite_deg"], 4),
                    "tail_mean_composite_deg": round(m["tail_mean_composite_deg"], 4),
                    "p95_composite_deg": round(m["p95_composite_deg"], 4),
                    "in_view_ratio": round(m["in_view_ratio"], 4),
                    "gate_3deg_ratio": round(m["gate_3deg_ratio"], 4),
                    "over_limit_rate": round(m["over_limit_rate"], 4),
                    "mean_yaw_deg": round(m["mean_yaw_deg"], 4),
                    "mean_pitch_deg": round(m["mean_pitch_deg"], 4),
                }
            else:
                raise
        entry = {"lambda": lam, "offline": off, "closed_loop": cl,
                 "W": W.detach().cpu().tolist()}
        report["ridge"].append(entry)
        print(f"[ridge] lam={lam:<6} cl comp={cl['mean_composite_deg']} "
              f"yaw={cl['mean_yaw_deg']} pitch={cl['mean_pitch_deg']} "
              f"in_view={cl['in_view_ratio']} off_yaw_corr={off['yaw']['corr']}", flush=True)
        (out_dir / "ridge_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    best = min(report["ridge"], key=lambda r: r["closed_loop"]["mean_composite_deg"])
    report["best"] = best

    meets = (
        best["closed_loop"]["mean_composite_deg"] <= 4.0
        and best["closed_loop"]["in_view_ratio"] >= 0.95
        and best["closed_loop"]["over_limit_rate"] < 0.01
    )
    if meets:
        W = torch.tensor(best["W"], dtype=torch.float32)
        payload = {
            "wrapper": "ridge_linear",
            "config": {
                "image_width": 224, "image_height": 126, "action_dim": 2,
                "proprio_dim": 2, "residual_proprio": True, "spatial_softmax": True,
            },
            "W": W.tolist(),
            "feature_names": FEATURE_NAMES,
            "lambda": best["lambda"],
            "base_checkpoint": args.checkpoint,
            "teacher_checkpoint": args.teacher_checkpoint,
            "formula": "residual = [ex,ey,prop_yaw,prop_pitch,1].W; action = proprio + residual",
        }
        ckpt_path = out_dir / f"student_ridge_lam{best['lambda']}.pt"
        torch.save(payload, ckpt_path)
        report["saved_checkpoints"].append(str(ckpt_path))
        print(f"[ridge] saved qualifying wrapper checkpoint -> {ckpt_path}", flush=True)
    else:
        print("[ridge] no ridge lambda met <=4.0 deg / in_view>=0.95 / over<0.01", flush=True)

    (out_dir / "ridge_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[ridge] wrote", out_dir / "ridge_report.json", flush=True)


if __name__ == "__main__":
    main()
