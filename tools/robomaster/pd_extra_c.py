#!/usr/bin/env python3
"""Append high-derivative c points (2.5, 3.0) at g=1.85 to the PD sweep report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import tools.robomaster.train_gimbal_track_distill as T
from tools.robomaster.vision_models import load_student_checkpoint
from tools.robomaster.pd_wrap_gimbal import PDWrapper, _eval_args, _metrics

OUT = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_gimbal_track', 'gain_calib', 'pd_sweep.json'))
CKPT = "exports/robomaster_gimbal_track/distill_v4_ss_round2/student_best.pt"
DEVICE = "cuda:0"
SEED = 11
CS = [2.5, 3.0]

report = json.loads(OUT.read_text(encoding="utf-8"))
student = load_student_checkpoint(CKPT, DEVICE)
student.eval()

for c in CS:
    torch.manual_seed(SEED)
    wrapper = PDWrapper(student, 1.85, c).to(DEVICE)
    m = T.run_eval(wrapper, _eval_args(8), DEVICE, n_episodes=8)
    row = {"g": 1.85, "c": c, "episodes": 8, **_metrics(m)}
    report["coarse"].append(row)
    print(f"[pd-extra] g=1.85 c={c} comp={row['mean_composite_deg']} "
          f"p95={row['p95_composite_deg']} over={row['over_limit_rate']}", flush=True)

OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print("[pd-extra] wrote", OUT, flush=True)
