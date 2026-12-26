#!/usr/bin/env python3
"""Residual PD / phase-lead wrapper for the gimbal_track student.

No retraining: a stateful wrapper applies a proportional residual gain plus a
one-step derivative (lead) term to the student's residual:

    res_t = student(img_t, prop_t) - prop_t
    act_t = prop_t + g * res_t + c * (res_t - res_{t-1})

with ``res_{t-1} = 0`` on the first step of a rollout.  The cache is a
per-batch tensor reset whenever a fresh wrapper is built (T.run_eval resets
the vectorized env once before the rollout).

Outputs ``pd_sweep.json`` (and, if a 16-episode point meets the Stage C
threshold, ``pd_best.json``).  Training scripts / other processes untouched.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.robomaster.train_gimbal_track_distill as T
from tools.robomaster.vision_models import load_student_checkpoint

EXPORTS_ROOT = (Path(__file__).resolve().parents[2] / 'exports')
DEFAULT_STUDENT = EXPORTS_ROOT / "robomaster_gimbal_track" / "distill_v4_ss_round2" / "student_best.pt"
DEFAULT_OUT = EXPORTS_ROOT / "robomaster_gimbal_track" / "gain_calib"

COARSE_G = [1.4, 1.7, 1.85]
COARSE_C = [0.5, 1.0, 1.5, 2.0]
EXTRA_C = [2.5, 3.0]


class PDWrapper(torch.nn.Module):
    """Stateful proportional + derivative lead wrapper around the frozen student."""

    def __init__(self, student: torch.nn.Module, g: float, c: float):
        super().__init__()
        self.student = student
        for p in self.student.parameters():
            p.requires_grad_(False)
        self.g = float(g)
        self.c = float(c)
        self._res_prev: torch.Tensor | None = None

    def reset_state(self) -> None:
        self._res_prev = None

    def forward(self, image: torch.Tensor, proprio: torch.Tensor | None = None):
        with torch.no_grad():
            out = self.student(image, proprio)
        prop = proprio.reshape(out.shape[0], -1).to(out.dtype)
        res = out - prop
        if self._res_prev is None or self._res_prev.shape[0] != res.shape[0]:
            diff = torch.zeros_like(res)
        else:
            diff = res - self._res_prev.to(res.dtype)
        self._res_prev = res.detach()
        act = prop + self.g * res + self.c * diff
        return act

    def act(self, image: torch.Tensor, proprio: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        return self.forward(image, proprio)


def _eval_args(n: int) -> SimpleNamespace:
    return SimpleNamespace(image_width=224, image_height=126, eval_episodes=n)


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


def _run_one(student, g, c, device, n_ep, seed):
    torch.manual_seed(seed)
    wrapper = PDWrapper(student, g, c).to(device)
    m = T.run_eval(wrapper, _eval_args(n_ep), device, n_episodes=n_ep)
    return _metrics(m)


def _meets(mm: dict) -> bool:
    return (mm["mean_composite_deg"] <= 4.0
            and mm["in_view_ratio"] >= 0.95
            and mm["over_limit_rate"] < 0.01)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(DEFAULT_STUDENT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--coarse-episodes", type=int, default=8)
    ap.add_argument("--fine-episodes", type=int, default=16)
    ap.add_argument("--extra-c", action="store_true", help="add c in {2.5,3.0} at g=1.85")
    ap.add_argument("--only", default="", help="optional g,c pair, e.g. 1.85,1.0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    student = load_student_checkpoint(args.checkpoint, device)
    student.eval()

    report: dict = {
        "base_checkpoint": args.checkpoint,
        "device": device,
        "seed": args.seed,
        "formula": "res_t = student(img_t,prop_t)-prop_t; act_t = prop_t + g*res_t + c*(res_t-res_{t-1}); res_{t-1}=0 at t=0",
        "coarse": [],
        "fine": [],
        "best": None,
        "saved": [],
    }

    def _save():
        (out_dir / "pd_sweep.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    combos = []
    if args.only:
        gv, cv = (float(x) for x in args.only.split(","))
        combos.append((gv, cv))
    else:
        for g in COARSE_G:
            for c in COARSE_C:
                combos.append((g, c))

    for g, c in combos:
        t0 = time.time()
        try:
            mm = _run_one(student, g, c, device, args.coarse_episodes, args.seed)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("[pd] OOM, sleeping 60s, retrying 6 episodes", flush=True)
                time.sleep(60)
                torch.cuda.empty_cache()
                mm = _run_one(student, g, c, device, 6, args.seed)
            else:
                raise
        row = {"g": g, "c": c, "episodes": args.coarse_episodes, **mm}
        report["coarse"].append(row)
        _save()
        print(f"[pd] coarse g={g:<5} c={c:<4} comp={mm['mean_composite_deg']} "
              f"tail={mm['tail_mean_composite_deg']} p95={mm['p95_composite_deg']} "
              f"gate3={mm['gate_3deg_ratio']} over={mm['over_limit_rate']} "
              f"yaw={mm['mean_yaw_deg']} pitch={mm['mean_pitch_deg']} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # Extra high-derivative c scan at best g=1.85 if requested.
    if args.extra_c and not args.only:
        for c in EXTRA_C:
            mm = _run_one(student, 1.85, c, device, args.coarse_episodes, args.seed)
            row = {"g": 1.85, "c": c, "episodes": args.coarse_episodes, **mm}
            report["coarse"].append(row)
            _save()
            print(f"[pd] extra  g=1.85 c={c:<4} comp={mm['mean_composite_deg']} "
                  f"p95={mm['p95_composite_deg']} over={mm['over_limit_rate']}", flush=True)

    # Fine 16 episodes for the top 1–2 coarse points.
    order = sorted(report["coarse"], key=lambda r: r["mean_composite_deg"])
    top = order[:2]
    for row in top:
        g, c = row["g"], row["c"]
        mm = _run_one(student, g, c, device, args.fine_episodes, args.seed)
        fine = {"g": g, "c": c, "episodes": args.fine_episodes, **mm}
        report["fine"].append(fine)
        _save()
        print(f"[pd] fine  g={g:<5} c={c:<4} comp={mm['mean_composite_deg']} "
              f"tail={mm['tail_mean_composite_deg']} p95={mm['p95_composite_deg']} "
              f"gate3={mm['gate_3deg_ratio']} over={mm['over_limit_rate']} "
              f"yaw={mm['mean_yaw_deg']} pitch={mm['mean_pitch_deg']}", flush=True)

    best = min(report["fine"], key=lambda r: r["mean_composite_deg"]) if report["fine"] else None
    report["best"] = best

    if best and _meets(best):
        payload = {
            "wrapper": "pd_lead",
            "base_checkpoint": args.checkpoint,
            "g": best["g"], "c": best["c"],
            "formula": report["formula"],
            "metrics_16ep": best,
        }
        (out_dir / "pd_best.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        report["saved"].append(str(out_dir / "pd_best.json"))
        print(f"[pd] qualifying wrapper written -> {out_dir / 'pd_best.json'}", flush=True)
    else:
        print("[pd] no PD point met <=4.0 deg / in_view>=0.95 / over<0.01", flush=True)

    _save()


if __name__ == "__main__":
    main()
