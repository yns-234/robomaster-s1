"""Diagnose whether the *privileged teacher* itself loses heading over long horizons.

Why: the student showed tracking error growing 15.2 deg -> 80.0 deg between step 120
and step 300 on scene 5 (ws5_long300_report.json). Two candidate causes:
  (a) the student never saw late-episode states in training (coverage gap), or
  (b) the teacher that labels those states is itself short-horizon (PPO horizon 64,
      gamma 0.99) and drifts, poisoning the labels.
This probe answers (b) directly: run the *teacher* closed-loop for 300 steps and
report the tracking error per time bucket. Nothing here is used for training.

Usage:
  python probe_teacher_long.py --teacher-ckpt <ckpt> --scenes 5 7 --steps 300
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

TRAIN_RUNS = Path(r"D:\robomaster project\train_runs")
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT_PHYS = REPO / "tools" / "robomaster" / "world_track_phys"
for _p in (str(WT_PHYS), str(REPO), str(REPO / "tools" / "robomaster" / "world_track"),
           str(TRAIN_RUNS / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from camera_model import CameraConfig  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from phys_models import PhysTeacherActorCritic  # noqa: E402
from phys_rl_env import ACTION_DIM, TEACHER_OBS_DIM  # noqa: E402
from phys_scenes_v2 import SceneV2VecEnv, WZ_LIM  # noqa: E402

DEFAULT_TEACHER = TRAIN_RUNS / "teacher_v4_mixed" / "teacher_s1" / "teacher_best.pt"
DEFAULT_OUT = TRAIN_RUNS / "teacher_long300_report.json"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-ckpt", default=str(DEFAULT_TEACHER))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--scenes", type=int, nargs="+", default=[5, 7])
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--motor-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--camera-dr", action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args()


def run_scene(sid: int, args: argparse.Namespace, teacher, dev: torch.device) -> dict:
    motor = MotorConfig(enable=True) if args.motor_dr else None
    camera = CameraConfig(enable=True) if args.camera_dr else None
    env = SceneV2VecEnv(scene_id=sid, num_envs=args.num_envs, seed=args.seed,
                        render_camera=False, motor=motor, camera=camera)
    obs = env.reset()
    prog = np.zeros(env.num_envs, dtype=np.float64)
    err_hist: list[list[float]] = [[] for _ in range(env.num_envs)]
    yaw_cmd_hist: list[list[float]] = [[] for _ in range(env.num_envs)]
    tips = 0
    wall_hits = 0
    with torch.no_grad():
        for _ in range(args.steps):
            act = teacher.act_deterministic(torch.from_numpy(obs).to(dev)).cpu().numpy()
            obs, _, dones, infos = env.step(act)
            for i, inf in enumerate(infos):
                prog[i] = max(prog[i], inf["progress_m"])
                err_hist[i].append(inf["comp_err_deg"])
                yaw_cmd_hist[i].append(float(act[i][2]) * WZ_LIM)
                if inf["hit_wall"]:
                    wall_hits += 1
                if inf["tipped"]:
                    tips += 1
    env.close()

    flat = np.concatenate([np.array(e) for e in err_hist])
    buckets = {}
    b = 60
    for start in range(0, args.steps, b):
        seg = flat[start:start + b]
        if seg.size:
            buckets[f"steps_{start}_{min(start + b, args.steps)}"] = round(float(seg.mean()), 2)
    yaw_flat = np.concatenate([np.array(y) for y in yaw_cmd_hist])
    return {
        "scene_id": sid,
        "steps": args.steps,
        "progress_mean_m": round(float(prog.mean()), 3),
        "progress_min_m": round(float(prog.min()), 3),
        "err_mean_deg": round(float(flat.mean()), 3),
        "err_p95_deg": round(float(np.percentile(flat, 95)), 3),
        "err_by_bucket_deg": buckets,
        "yaw_cmd_abs_mean_rad": round(float(np.abs(yaw_flat).mean()), 4),
        "yaw_cmd_abs_p95_rad": round(float(np.percentile(np.abs(yaw_flat), 95)), 4),
        "wall_hit_steps": int(wall_hits),
        "tip_events": int(tips),
    }


def main() -> None:
    args = parse_args()
    dev = torch.device(args.device)
    ckpt = torch.load(args.teacher_ckpt, map_location=dev, weights_only=False)
    teacher = PhysTeacherActorCritic(TEACHER_OBS_DIM, ACTION_DIM).to(dev)
    teacher.load_state_dict(ckpt["state_dict"])
    teacher.eval()

    report = {
        "teacher_ckpt": str(args.teacher_ckpt),
        "steps": args.steps,
        "num_envs": args.num_envs,
        "motor_dr": bool(args.motor_dr),
        "camera_dr": bool(args.camera_dr),
        "scenes": {},
    }
    for sid in args.scenes:
        print(f"[teacher-long] scene {sid} ...", flush=True)
        report["scenes"][str(sid)] = run_scene(sid, args, teacher, dev)
        print(f"[teacher-long] {report['scenes'][str(sid)]}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[teacher-long] report written to {out}", flush=True)


if __name__ == "__main__":
    main()
