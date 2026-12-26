#!/usr/bin/env python3
"""Evaluate a trained ``robomaster.vision_avoid`` (Batch 4b vision) student.

Two rollouts are reported, matching the 4a ``eval_avoid.py`` contract:

1. **canonical** -- deterministic slalom layout (``play=True, play_random=False``),
   one episode from the origin; this is the same layout the demo video shows.
2. **random_layouts** -- ``--episodes`` freshly sampled slalom layouts in parallel
   (``play=True, play_random=True``), deterministic robot spawn, no observation
   DR.

Success = reaching ``x >= AVOID_GOAL_X_M`` (5.15 m) inside the fenced corridor;
collision = chassis disc touching an obstacle disc; out_of_bounds = robot centre
leaving |y| <= AVOID_CORRIDOR_HALF_WIDTH_M (0.62 m); timeout = 20 s.

The student policy is the vision CNN actor trained by
``tools/robomaster/train_vision_distill.py``; the checkpoint stores its image
size and action dimension in the ``config`` block.

Usage (repo root, in ``.venv-sim``):

    python tools/robomaster/eval_vision_avoid.py ^
        --checkpoint "exports/robomaster_vision_4b/distill/student_best.pt" ^
        --out "exports/robomaster_vision_4b/eval.json"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

# Allow running directly as a script (`python tools/robomaster/...py`).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mjrl.checkpoint import newest_checkpoint
from tasks.paths import REPO_ROOT
from tasks.robomaster.common.scene_obstacles import (
    AVOID_CORRIDOR_HALF_WIDTH_M,
    AVOID_GOAL_X_M,
    AVOID_ROBOT_RADIUS_M,
    AVOID_WALL_INNER_Y_M,
    avoid_canonical_xy,
    avoid_obstacle_field_dicts,
    avoid_wall_field_dicts,
)
from tools.robomaster.vision_models import load_student_checkpoint
from tools.robomaster.train_vision_distill import (
    TRAIN_EPISODE_LENGTH_S,
    _make_env,
    _rollout_student,
    _summarise,
    _wrap,
)

TASK_ID = "robomaster.vision_avoid"
DEFAULT_LOG_ROOT = REPO_ROOT / "exports" / "robomaster_vision_4b" / "distill"
DEFAULT_OUT = REPO_ROOT.parent / "exports" / "robomaster_vision_4b" / "eval.json"

TARGET_RANDOM_SUCCESS_RATE = 0.80
TARGET_RANDOM_COLLISION_RATE = 0.15
TARGET_RANDOM_OUT_OF_BOUNDS_RATE = 0.10


def _resolve_ckpt(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(DEFAULT_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[eval-vision] no student checkpoint under {DEFAULT_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[eval-vision] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[eval-vision] checkpoint does not exist: {path}")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None, help="student model_*.pt (default: newest distill run)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    p.add_argument("--episodes", type=int, default=64, help="parallel random-layout episodes")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="auto")
    p.add_argument("--backend", default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    print(f"[eval-vision] checkpoint {ckpt}")

    torch.manual_seed(args.seed)

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend=args.backend, device=args.device, num_envs=1, training=False)
    use_backend(res)
    device = res.device

    student = load_student_checkpoint(ckpt, device=device)
    image_width = student.image_width
    image_height = student.image_height
    print(f"[eval-vision] student image={image_width}x{image_height} action_dim={student.action_dim}")

    # ---- 1) canonical layout ----------------------------------------------
    env_c = _make_env(1, play=True, play_random=False, image_width=image_width,
                      image_height=image_height, device=device)
    try:
        wrapped_c = _wrap(env_c)
        rel_c, traj_c = _rollout_student(student, env_c, wrapped_c, record_trajectory=True)
        step_dt = float(env_c.step_dt)
        canonical = {
            **rel_c[0],
            "layout_xy": [[round(x, 3), round(y, 3)] for x, y in avoid_canonical_xy()],
            "obstacle_radii": [r["collision_radius"] for r in avoid_obstacle_field_dicts()],
            "trajectory_xy": traj_c,
        }
        print("[eval-vision] canonical " + json.dumps(
            {k: canonical[k] for k in ("outcome", "final_x", "final_y", "min_clearance",
                                       "max_abs_y", "steps", "duration_s")}))
    finally:
        env_c.close()

    # ---- 2) random layouts (parallel) -------------------------------------
    env_r = _make_env(args.episodes, play=True, play_random=True, image_width=image_width,
                      image_height=image_height, device=device)
    try:
        wrapped_r = _wrap(env_r)
        records_r, _ = _rollout_student(student, env_r, wrapped_r)
        random_summary = _summarise(records_r)
        print(f"[eval-vision] random_layouts {json.dumps(random_summary)}")
    finally:
        env_r.close()

    meets_target = (
        random_summary["success_rate"] >= TARGET_RANDOM_SUCCESS_RATE
        and random_summary["collision_rate"] <= TARGET_RANDOM_COLLISION_RATE
        and random_summary["out_of_bounds_rate"] <= TARGET_RANDOM_OUT_OF_BOUNDS_RATE
    )

    report = {
        "schema": "robomaster_vision_eval/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "model": "robomaster_s1",
        "task_variant": "batch4b_vision_avoid",
        "checkpoint": str(ckpt),
        "control_hz": round(1.0 / step_dt, 6),
        "step_dt": step_dt,
        "goal_x": AVOID_GOAL_X_M,
        "robot_radius": AVOID_ROBOT_RADIUS_M,
        "episode_length_s": TRAIN_EPISODE_LENGTH_S,
        "corridor": {
            "half_width_center": AVOID_CORRIDOR_HALF_WIDTH_M,
            "visual_wall_inner_y": AVOID_WALL_INNER_Y_M,
            "rails": avoid_wall_field_dicts(),
            "note": "robot centre leaving |y| > half_width_center terminates as "
            "out_of_bounds; rail inner face = centre limit + robot radius",
        },
        "obstacles": avoid_obstacle_field_dicts(),
        "observation": {
            "actor": f"on-board front camera RGB [N, 3, {image_height}, {image_width}] "
            "in [0, 1], channels-first; CNN encoder -> 256 latent -> 3 action",
            "critic": "privileged low-dim 30-d (teacher 27-d + body linear vel 3)",
            "note": "student distilled from the 4a teacher; actor uses camera pixels only",
        },
        "canonical": canonical,
        "random_layouts": random_summary,
        "random_layouts_per_episode": records_r,
        "targets": {
            "random_success_rate_min": TARGET_RANDOM_SUCCESS_RATE,
            "random_collision_rate_max": TARGET_RANDOM_COLLISION_RATE,
            "random_out_of_bounds_rate_max": TARGET_RANDOM_OUT_OF_BOUNDS_RATE,
        },
        "summary": {
            "canonical_success": canonical["success"],
            "canonical_max_abs_y": canonical["max_abs_y"],
            "random_success_rate": random_summary["success_rate"],
            "random_collision_rate": random_summary["collision_rate"],
            "random_out_of_bounds_rate": random_summary["out_of_bounds_rate"],
            "random_timeout_rate": random_summary["timeout_rate"],
            "random_mean_final_x": random_summary["mean_final_x"],
            "random_success_max_abs_y": None,
            "meets_target": bool(meets_target),
        },
        "limitations": [
            "student is trained in sim on rendered RGB; real-robot camera transfer "
            "still needs on-ground calibration (mount pose, FOV, exposure)",
            "per-env camera mount/FOV/obstacle-color DR is reserved (see README risk list)",
            "disc approximation of box obstacles is conservative",
            "side rails are visual-only geoms; out-of-bounds is checked analytically",
            "kinematic slide/yaw chassis with Batch-2 realism parameters, not a full S1 sysid",
        ],
    }
    # Fill the success-only max |y| after the summary dict is built (helper
    # returns it under a different key).
    success_records = [r for r in records_r if r["success"]]
    report["summary"]["random_success_max_abs_y"] = (
        max(r["max_abs_y"] for r in success_records) if success_records else None
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval-vision] summary {json.dumps(report['summary'])}")
    print(f"[eval-vision] wrote {args.out}")


if __name__ == "__main__":
    main()
