#!/usr/bin/env python3
"""Supplemental 16-ep fine evals for the best coarse vel gains, merged into vel_sweep.json."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.robomaster.train_gimbal_track_distill as T
from tools.robomaster.gain_sweep_gimbal import (
    apply_gain, load_student_checkpoint_dict, _metrics, _eval_args,
)

OUT = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_gimbal_track', 'gain_calib', 'vel_sweep.json'))
SNAP = "exports/robomaster_gimbal_track/gain_calib/vel_snap/student_best.pt"
DEVICE = "cuda:0"
SEED = 11
GAINS = [1.25, 1.40]


def _eval(base_state, config, g, n, seed):
    student = load_student_checkpoint_dict(base_state, config, DEVICE)
    if abs(g - 1.0) > 1e-9:
        apply_gain(student, g)
    torch.manual_seed(seed)
    return T.run_eval(student, _eval_args(n), DEVICE, n_episodes=n)


def _safe(base_state, config, g, n, seed):
    try:
        return _eval(base_state, config, g, n, seed)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA" in str(e):
            print(f"[vel-fine] OOM g={g} n={n}; sleep 60s retry n=6", flush=True)
            time.sleep(60)
            torch.cuda.empty_cache()
            return _eval(base_state, config, g, 6, seed)
        raise


ckpt = torch.load(SNAP, map_location="cpu", weights_only=False)
base_state = ckpt["student_state_dict"]
config = ckpt["config"]
report = json.loads(OUT.read_text(encoding="utf-8"))

for g in GAINS:
    m = _safe(base_state, config, g, 16, SEED)
    row = {"g": g, "episodes": 16, **_metrics(m)}
    report["fine"].append(row)
    print(f"[vel-fine] g={g} {row}", flush=True)

all_rows = report["coarse"] + report["fine"]
report["best"] = min(all_rows, key=lambda r: r["mean_composite_deg"])
OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print("[vel-fine] wrote", OUT, flush=True)
