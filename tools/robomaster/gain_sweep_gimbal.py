#!/usr/bin/env python3
"""Gain calibration sweep for the spatial-softmax gimbal_track student.

The keypoint localisation is near-perfect but the residual head under-recovers
the proportional gain, leaving a ~6.8-7.5 deg one-step lag.  Because
``action = proprio + head(z)``, scaling the last head layer's weights/bias by a
gain ``g`` bakes the amplified residual into the checkpoint (``head[2]`` is the
final ``Linear(hidden, action_dim)``).

Memory discipline: only one closed-loop eval env group at a time; env count is
kept small (coarse 8 / fine 16, OOM retry drops to 6).  Does NOT train and does
NOT touch any other process.

Usage:
    python tools/robomaster/gain_sweep_gimbal.py --inspect
    python tools/robomaster/gain_sweep_gimbal.py \
        --checkpoint "exports/robomaster_gimbal_track/distill_v4_ss_round2/student_best.pt" \
        --out-dir "exports/robomaster_gimbal_track/gain_calib"
"""
from __future__ import annotations

import argparse
import copy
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
from tools.robomaster.vision_models import load_student_checkpoint

EXPORTS_ROOT = (Path(__file__).resolve().parents[2] / 'exports')
DEFAULT_CKPT = EXPORTS_ROOT / "robomaster_gimbal_track" / "distill_v4_ss_round2" / "student_best.pt"
DEFAULT_OUT = EXPORTS_ROOT / "robomaster_gimbal_track" / "gain_calib"

LAST_LAYER_PREFIX = "head.2."


def _last_layer_params(student):
    head = student.head
    last = head[-1]
    assert isinstance(last, torch.nn.Linear), f"last head layer is {type(last)}"
    return last.weight, last.bias


def apply_gain(student, g: float) -> None:
    """Scale the final residual Linear by g (in place)."""
    w, b = _last_layer_params(student)
    with torch.no_grad():
        w.mul_(g)
        if b is not None:
            b.mul_(g)


def _eval_args(n_episodes: int) -> SimpleNamespace:
    return SimpleNamespace(
        image_width=224,
        image_height=126,
        eval_episodes=n_episodes,
    )


def run_one(student, device: str, n_episodes: int, seed: int) -> dict:
    torch.manual_seed(seed)
    return T.run_eval(student, _eval_args(n_episodes), device, n_episodes=n_episodes)


def eval_with_gain(base_state, config, device, g: float, n_episodes: int, seed: int) -> dict:
    """Rebuild a fresh student per gain so scaled weights never accumulate."""
    student = load_student_checkpoint_dict(base_state, config, device)
    if abs(g - 1.0) > 1e-9:
        apply_gain(student, g)
    return run_one(student, device, n_episodes, seed)


def load_student_checkpoint_dict(state: dict, config: dict, device: str) -> torch.nn.Module:
    student = load_student_checkpoint_from_dict(state, config)
    student.to(device)
    student.eval()
    return student


def load_student_checkpoint_from_dict(state: dict, config: dict) -> torch.nn.Module:
    from tools.robomaster.vision_models import VisionActor

    student = VisionActor(
        image_height=int(config["image_height"]),
        image_width=int(config["image_width"]),
        action_dim=int(config.get("action_dim", 2)),
        latent_dim=int(config.get("latent_dim", 128)),
        proprio_dim=int(config.get("proprio_dim", 2)),
        residual_proprio=bool(config.get("residual_proprio", False)),
        spatial_softmax=bool(config.get("spatial_softmax", False)),
    )
    student.load_state_dict(state, strict=True)
    return student


def save_gain_checkpoint(base_ckpt: dict, student, g: float, out_path: Path) -> None:
    state = student.state_dict()
    payload = {
        "student_state_dict": state,
        "config": base_ckpt["config"],
        "teacher_checkpoint": base_ckpt.get("teacher_checkpoint", ""),
        "iter": base_ckpt.get("iter", -1),
        "extra": {
            "gain": g,
            "base_checkpoint": str(base_ckpt.get("checkpoint_path", "")),
            "note": "last residual Linear weights/bias scaled by gain g; encoder+attn frozen",
        },
    }
    torch.save(payload, out_path)


def _metrics(m: dict) -> dict:
    return {
        "mean_composite_deg": round(m["mean_composite_deg"], 4),
        "tail_mean_composite_deg": round(m["tail_mean_composite_deg"], 4),
        "p95_composite_deg": round(m["p95_composite_deg"], 4),
        "in_view_ratio": round(m["in_view_ratio"], 4),
        "gate_3deg_ratio": round(m["gate_3deg_ratio"], 4),
        "over_limit_rate": round(m["over_limit_rate"], 4),
        "mean_yaw_deg": round(m["mean_yaw_deg"], 4),
        "mean_pitch_deg": round(m["mean_pitch_deg"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gains", default="1.1,1.25,1.4,1.55,1.7,1.85")
    ap.add_argument("--episodes-coarse", type=int, default=8)
    ap.add_argument("--episodes-fine", type=int, default=16)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--fine-only", action="store_true", help="skip coarse, eval the given --gains at fine size")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt["checkpoint_path"] = args.checkpoint
    base_state = ckpt["student_state_dict"]
    config = ckpt["config"]

    if args.inspect:
        print("config:", json.dumps(config, indent=2))
        print("state_dict keys:")
        for k, v in base_state.items():
            print(f"  {k}  {tuple(v.shape)}")
        w, b = _last_layer_params(load_student_checkpoint_from_dict(base_state, config))
        print("last layer weight norm:", float(w.norm()), "bias:", None if b is None else float(b.norm()))
        return

    gains = [float(x) for x in args.gains.split(",") if x.strip()]
    report: dict = {
        "base_checkpoint": args.checkpoint,
        "device": args.device,
        "config": config,
        "coarse": [],
        "fine": [],
        "best": None,
        "saved_checkpoints": [],
    }

    def _safe_eval(g: float, n: int, seed: int) -> dict:
        try:
            return eval_with_gain(base_state, config, args.device, g, n, seed)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "CUDA" in str(e):
                print(f"[gain] OOM at g={g} n={n}; waiting 60s, retrying n=6", flush=True)
                time.sleep(60)
                torch.cuda.empty_cache()
                return eval_with_gain(base_state, config, args.device, g, 6, seed)
            raise

    # Baseline g=1.0 always recorded at coarse size.
    print("[gain] baseline g=1.0", flush=True)
    base_m = _safe_eval(1.0, args.episodes_coarse, args.seed)
    report["coarse"].append({"g": 1.0, "episodes": args.episodes_coarse, **_metrics(base_m)})
    print("[gain] baseline:", _metrics(base_m), flush=True)

    if not args.fine_only:
        for g in gains:
            print(f"[gain] coarse g={g}", flush=True)
            m = _safe_eval(g, args.episodes_coarse, args.seed)
            report["coarse"].append({"g": g, "episodes": args.episodes_coarse, **_metrics(m)})
            print("[gain] coarse:", _metrics(m), flush=True)
            (out_dir / "sweep.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pick the best coarse gain (lowest mean composite) and re-evaluate at fine size.
    pool = report["fine"] if args.fine_only else report["coarse"]
    best = min(pool, key=lambda r: r["mean_composite_deg"])
    best_g = best["g"]
    fine_gains = [best_g]
    # Also re-evaluate baseline at fine size for a fair comparison.
    print(f"[gain] fine g={best_g} and g=1.0", flush=True)
    for g in [1.0, best_g]:
        m = _safe_eval(g, args.episodes_fine, args.seed)
        report["fine"].append({"g": g, "episodes": args.episodes_fine, **_metrics(m)})
        print("[gain] fine:", _metrics(m), flush=True)
        (out_dir / "sweep.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    best_fine = min(report["fine"], key=lambda r: r["mean_composite_deg"])
    report["best"] = best_fine

    # Save a gain checkpoint only if it meets the Stage C threshold on the fine eval.
    meets = (
        best_fine["mean_composite_deg"] <= 4.0
        and best_fine["in_view_ratio"] >= 0.95
        and best_fine["over_limit_rate"] < 0.01
    )
    if meets:
        student = load_student_checkpoint_dict(base_state, config, args.device)
        if abs(best_fine["g"] - 1.0) > 1e-9:
            apply_gain(student, best_fine["g"])
        ckpt_path = out_dir / f"student_gain{best_fine['g']}.pt"
        save_gain_checkpoint(ckpt, student, best_fine["g"], ckpt_path)
        report["saved_checkpoints"].append(str(ckpt_path))
        print(f"[gain] saved qualifying checkpoint -> {ckpt_path}", flush=True)
    else:
        print("[gain] no gain met <=4.0 deg / in_view>=0.95 / over<0.01 on fine eval", flush=True)

    (out_dir / "sweep.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[gain] wrote", out_dir / "sweep.json", flush=True)


if __name__ == "__main__":
    main()
