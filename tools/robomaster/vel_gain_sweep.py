#!/usr/bin/env python3
"""Residual gain sweep for the v4-vel gimbal_track student (proprio_dim=4).

Reuses the gain-sweep mechanics from ``gain_sweep_gimbal.py``: the final head
Linear (``head.2``) weights/bias are scaled by ``g`` on a fresh model per gain
so the scale never accumulates.  Config (incl. proprio_dim=4) is preserved.

No training step, no other process touched.  Serial single eval env group;
coarse 8 episodes, fine 16 only if a coarse point is <=4.2 deg.  OOM retry:
wait 60s, empty cache, drop to 6 episodes.

Outputs ``vel_sweep.json`` (and, if a fine point meets the Stage C threshold,
``student_vel_gain<g>.pt`` + ``vel_best.json``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

import tools.robomaster.train_gimbal_track_distill as T
from tools.robomaster.vision_models import load_student_checkpoint
from tools.robomaster.gain_sweep_gimbal import (
    apply_gain,
    load_student_checkpoint_dict,
    _metrics,
    _eval_args,
)

EXPORTS_ROOT = (Path(__file__).resolve().parents[2] / 'exports')
DEFAULT_SNAP = EXPORTS_ROOT / "robomaster_gimbal_track" / "gain_calib" / "vel_snap" / "student_best.pt"
DEFAULT_OUT = EXPORTS_ROOT / "robomaster_gimbal_track" / "gain_calib"

COARSE_GAINS = [1.05, 1.15, 1.25, 1.40, 1.55, 1.70, 1.85]


def _eval(base_state, config, device, g, n, seed):
    student = load_student_checkpoint_dict(base_state, config, device)
    if abs(g - 1.0) > 1e-9:
        apply_gain(student, g)
    torch.manual_seed(seed)
    return T.run_eval(student, _eval_args(n), device, n_episodes=n)


def _safe_eval(base_state, config, device, g, n, seed):
    try:
        return _eval(base_state, config, device, g, n, seed)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA" in str(e):
            print(f"[vel-gain] OOM g={g} n={n}; sleep 60s, retry n=6", flush=True)
            time.sleep(60)
            torch.cuda.empty_cache()
            return _eval(base_state, config, device, g, 6, seed)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(DEFAULT_SNAP))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--coarse-episodes", type=int, default=8)
    ap.add_argument("--fine-episodes", type=int, default=16)
    ap.add_argument("--fine-cut", type=float, default=4.2,
                    help="coarse composite deg below which we run a fine 16-ep eval")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    base_state = ckpt["student_state_dict"]
    config = ckpt["config"]
    ckpt["checkpoint_path"] = args.checkpoint

    report: dict = {
        "base_checkpoint": args.checkpoint,
        "device": args.device,
        "seed": args.seed,
        "config": config,
        "coarse": [],
        "fine": [],
        "best": None,
        "saved_checkpoints": [],
    }

    def _save():
        (out_dir / "vel_sweep.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Baseline g=1.0.
    m = _safe_eval(base_state, config, args.device, 1.0, args.coarse_episodes, args.seed)
    report["coarse"].append({"g": 1.0, "episodes": args.coarse_episodes, **_metrics(m)})
    _save()
    print(f"[vel-gain] baseline g=1.0 {_metrics(m)}", flush=True)

    for g in COARSE_GAINS:
        m = _safe_eval(base_state, config, args.device, g, args.coarse_episodes, args.seed)
        row = {"g": g, "episodes": args.coarse_episodes, **_metrics(m)}
        report["coarse"].append(row)
        _save()
        print(f"[vel-gain] coarse g={g} {_metrics(m)}", flush=True)

    # Fine 16-ep: any coarse point below the cut, plus baseline for fair comparison.
    eligible = [r["g"] for r in report["coarse"] if r["mean_composite_deg"] <= args.fine_cut]
    fine_gains = sorted(set([1.0, *eligible]))
    for g in fine_gains:
        m = _safe_eval(base_state, config, args.device, g, args.fine_episodes, args.seed)
        row = {"g": g, "episodes": args.fine_episodes, **_metrics(m)}
        report["fine"].append(row)
        _save()
        print(f"[vel-gain] fine   g={g} {_metrics(m)}", flush=True)

    if report["fine"]:
        best = min(report["fine"], key=lambda r: r["mean_composite_deg"])
    else:
        best = min(report["coarse"], key=lambda r: r["mean_composite_deg"])
    report["best"] = best

    meets = (
        best["mean_composite_deg"] <= 4.0
        and best["in_view_ratio"] >= 0.95
        and best["over_limit_rate"] < 0.01
    )
    if meets:
        student = load_student_checkpoint_dict(base_state, config, args.device)
        if abs(best["g"] - 1.0) > 1e-9:
            apply_gain(student, best["g"])
        ckpt_path = out_dir / f"student_vel_gain{best['g']}.pt"
        payload = {
            "student_state_dict": student.state_dict(),
            "config": config,
            "teacher_checkpoint": ckpt.get("teacher_checkpoint", ""),
            "iter": ckpt.get("iter", -1),
            "extra": {
                "gain": best["g"],
                "base_checkpoint": str(args.checkpoint),
                "note": "last residual Linear weights/bias scaled by gain g; encoder+attn frozen",
            },
        }
        torch.save(payload, ckpt_path)
        report["saved_checkpoints"].append(str(ckpt_path))
        vel_best = {
            "wrapper": "residual_gain",
            "base_checkpoint": args.checkpoint,
            "g": best["g"],
            "formula": "action = proprio + g*head(z); last Linear(head.2) weight/bias scaled by g",
            "metrics_16ep": best,
        }
        (out_dir / "vel_best.json").write_text(
            json.dumps(vel_best, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[vel-gain] qualifying checkpoint -> {ckpt_path}", flush=True)
    else:
        print("[vel-gain] no gain met <=4.0 / in_view>=0.95 / over<0.01", flush=True)

    _save()
    print("[vel-gain] wrote", out_dir / "vel_sweep.json", flush=True)


if __name__ == "__main__":
    main()
