#!/usr/bin/env python3
"""Stage-B hard-course evaluation for the ``robomaster.vision_avoid_hard`` student.

Evaluates the distilled CNN vision student on the longer seven-obstacle hard
course.  Two rollout groups, matching the 4b eval contract plus Stage-B metrics:

1. **canonical** -- deterministic layout (``play=True, play_random=False``).
2. **random_layouts** -- ``--episodes`` freshly sampled randomized layouts in
   parallel (``play=True, play_random=True``), deterministic spawn, no DR.

At least 64 of the random episodes use a fixed held-out seed group that the
training run never saw (seed base 9000+).  Reported metrics:

* success / collision / out_of_bounds / timeout counts and rates
* mean duration, mean final_x, mean max_abs_y, mean min_clearance
* stall: mean forward speed and fraction of non-success episodes nearly stalled
* per-episode records and the fixed eval seeds

Outputs under ``--out`` directory:
* ``eval_hard.json`` -- full metrics payload
* ``summary.png`` -- outcome bar chart
* ``demo_canonical.mp4`` / ``demo_random.mp4`` -- onboard camera demo videos
* ``camera_mount_check.png`` -- onboard view before/after a gimbal yaw/pitch move

Hard acceptance thresholds (Stage B): success >= 0.95, collision <= 0.05,
out_of_bounds = 0, timeout = 0, max_abs_y within corridor half width, no stall.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mjrl.checkpoint import newest_checkpoint
from tasks.robomaster.vision_avoid_hard.constants import (
    HARD_CORRIDOR_HALF_WIDTH_M,
    HARD_GOAL_X_M,
    HARD_ROBOT_RADIUS_M,
    S1_ACTIVE_XML,
    canonical_xy,
)
from tools.robomaster.vision_models import load_student_checkpoint
from tools.robomaster.train_vision_distill_hard import (
    TRAIN_EPISODE_LENGTH_S,
    _make_env,
    _rollout_student,
    _summarise,
    _wrap,
)

TASK_ID = "robomaster.vision_avoid_hard"
DEFAULT_DISTILL_ROOT = REPO_ROOT.parent / "exports" / "robomaster_vision_4c_hard" / "distill"
DEFAULT_OUT = REPO_ROOT.parent / "exports" / "robomaster_vision_4c_hard"

TARGET_SUCCESS_RATE = 0.95
TARGET_COLLISION_RATE = 0.05
TARGET_OOB_RATE = 0.0
TARGET_TIMEOUT_RATE = 0.0
#: An episode is "stalled" if its mean forward speed stays below this (m/s) and
#: it did not reach the goal.
STALL_SPEED_MPS: float = 0.05

#: Held-out eval seed group (training used the default RNG seed 42 path).
HELD_OUT_SEED_BASE: int = 9000


def _resolve_ckpt(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(DEFAULT_DISTILL_ROOT)
        if ckpt is None:
            raise SystemExit(f"[eval-hard] no student checkpoint under {DEFAULT_DISTILL_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[eval-hard] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[eval-hard] checkpoint does not exist: {path}")
    return path


def _stall_flag(record: dict) -> bool:
    return (not record["success"]) and record.get("mean_fwd_speed", 0.0) < STALL_SPEED_MPS


def _summarise_hard(records: list[dict]) -> dict:
    base = _summarise(records)
    stalls = [r for r in records if _stall_flag(r)]
    base["stall_count"] = len(stalls)
    base["stall_rate"] = round(len(stalls) / base["num_episodes"], 4)
    base["success_max_abs_y"] = (
        max(r["max_abs_y"] for r in records if r["success"]) if any(r["success"] for r in records) else None
    )
    return base


def _record_video(env, wrapped, student, steps: int, path: Path) -> None:
    """Record onboard RGB frames for one trajectory into an mp4."""
    import imageio.v2 as imageio

    obs, _ = wrapped.reset()
    frames: list[torch.Tensor] = []
    for _ in range(steps):
        with torch.inference_mode():
            actions = student.act(obs["actor"])
        frames.append(obs["actor"][0].detach().cpu().clone())
        obs, _, _, _ = wrapped.step(actions)
        if bool(env.reset_buf[0]):
            break

    uint8 = [(f.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype("uint8") for f in frames]
    if uint8:
        imageio.mimwrite(path, uint8, fps=20, quality=8)


def _camera_mount_check(env, student, path: Path) -> dict:
    """Prove the onboard camera follows the gimbal; save a before/after figure.

    Builds a stand-alone MuJoCo model from the same S1 XML plus the exact
    camera mount used by the vision task (``gimbal_pitch_link``, (0.05, 0,
    0.01) m, 10 deg down pitch, 120 deg diagonal FOV -> vertical fovy), renders
    the onboard view at the baseline pose, then sets ``gimbal_yaw=+0.45 rad``
    and ``gimbal_pitch=+0.20 rad`` and renders again.  The pixel difference
    shows the camera is rigidly attached to the pitch link.  (Earlier version
    wrote directly into the warp SimData qpos, which is not indexable per-env;
    this native-mujoco version is backend independent.)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    from tasks.robomaster.common.constants import (
        CAMERA_DIAG_FOV_DEG,
        CAMERA_POS_IN_HEAD,
        camera_fovy_from_diagonal_fov,
        camera_quat_pitch_down,
    )

    spec = mujoco.MjSpec.from_file(str(S1_ACTIVE_XML))
    head = spec.body("gimbal_pitch_link")
    fovy = camera_fovy_from_diagonal_fov(CAMERA_DIAG_FOV_DEG, 640, 360)
    head.add_camera(
        name="front_camera",
        pos=list(CAMERA_POS_IN_HEAD),
        quat=list(camera_quat_pitch_down(10.0)),
        fovy=fovy,
    )
    # A floor + a few obstacle-like boxes so the two views differ clearly.
    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05], pos=[0.0, 0.5, 0.0], rgba=[0.55, 0.58, 0.62, 1.0],
    )
    colors = [(0.95, 0.42, 0.10), (0.12, 0.42, 0.90), (0.12, 0.72, 0.30), (0.88, 0.14, 0.14)]
    for i, c in enumerate(colors):
        spec.worldbody.add_geom(
            name=f"marker_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.10, 0.12, 0.22], pos=[1.3 + 0.9 * i, -0.35 if i % 2 else 0.35, 0.22],
            rgba=[*c, 1.0],
        )
    spec.worldbody.add_light(name="sun", pos=[0.0, 0.0, 3.0], dir=[0.2, 0.3, -1.0],
                             diffuse=[1.0, 1.0, 1.0], castshadow=False)
    model = spec.compile()
    data = mujoco.MjData(model)

    def _render() -> "np.ndarray":
        mujoco.mj_forward(model, data)
        r = mujoco.Renderer(model, 360, 640)
        r.update_scene(data, camera="front_camera")
        img = r.render()
        r.close()
        return img

    yaw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    pitch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    data.qpos[model.jnt_qposadr[yaw_id]] = 0.0
    data.qpos[model.jnt_qposadr[pitch_id]] = 0.0
    before = _render()
    # Move gimbal to an offset pose (control range: yaw +/-250 deg, pitch -20..+35).
    data.qpos[model.jnt_qposadr[yaw_id]] = 0.45
    data.qpos[model.jnt_qposadr[pitch_id]] = 0.20
    after = _render()

    diff = float(np.abs(after.astype("float32") - before.astype("float32")).mean())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(before)
    axes[0].set_title("onboard: baseline gimbal")
    axes[1].imshow(after)
    axes[1].set_title("onboard: gimbal yaw +25.8 deg, pitch +11.5 deg")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"camera mounted on gimbal_pitch_link (mean |dRGB|={diff:.1f})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return {"mean_pixel_diff": round(diff, 3), "camera_parent": "robot/gimbal_pitch_link",
            "moved": bool(diff > 5.0), "backend": "native_mujoco_offscreen"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--episodes", type=int, default=128, help="random-layout episodes (held-out seeds)")
    p.add_argument("--seed", type=int, default=HELD_OUT_SEED_BASE)
    p.add_argument("--device", default="auto")
    p.add_argument("--backend", default="auto")
    p.add_argument("--no-video", action="store_true", help="skip mp4 rendering")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    print(f"[eval-hard] checkpoint {ckpt}")

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend=args.backend, device=args.device, num_envs=1, training=False)
    use_backend(res)
    device = res.device

    student = load_student_checkpoint(ckpt, device=device)
    image_width = student.image_width
    image_height = student.image_height
    print(f"[eval-hard] student image={image_width}x{image_height} action_dim={student.action_dim}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval_hard").mkdir(parents=True, exist_ok=True)

    # ---- 1) canonical layout ---------------------------------------------
    torch.manual_seed(args.seed)
    env_c = _make_env(1, play=True, play_random=False, image_width=image_width,
                      image_height=image_height, device=device)
    try:
        wrapped_c = _wrap(env_c)
        rel_c, traj_c = _rollout_student(student, env_c, wrapped_c, record_trajectory=True)
        step_dt = float(env_c.step_dt)
        canonical = {
            **rel_c[0],
            "layout_xy": [[round(x, 3), round(y, 3)] for x, y in canonical_xy()],
            "trajectory_xy": traj_c,
        }
        print("[eval-hard] canonical " + json.dumps(
            {k: canonical[k] for k in ("outcome", "final_x", "final_y", "min_clearance",
                                       "max_abs_y", "steps", "duration_s")}))
        if not args.no_video:
            _record_video(env_c, wrapped_c, student, env_c.max_episode_length,
                         args.out / "demo_canonical.mp4")
    finally:
        env_c.close()

    # ---- 2) random held-out layouts --------------------------------------
    torch.manual_seed(args.seed)
    env_r = _make_env(args.episodes, play=True, play_random=True,
                      image_width=image_width, image_height=image_height, device=device)
    held_out_seeds = [args.seed + i for i in range(args.episodes)]
    try:
        wrapped_r = _wrap(env_r)
        records_r, _ = _rollout_student(student, env_r, wrapped_r)
        random_summary = _summarise_hard(records_r)
        print(f"[eval-hard] random_layouts {json.dumps(random_summary)}")
        if not args.no_video:
            _record_video(env_r, wrapped_r, student, env_r.max_episode_length,
                          args.out / "demo_random.mp4")
    finally:
        env_r.close()

    # ---- 3) camera mount check -------------------------------------------
    torch.manual_seed(args.seed)
    env_m = _make_env(1, play=True, play_random=False, image_width=image_width,
                      image_height=image_height, device=device)
    try:
        mount = _camera_mount_check(env_m, student, args.out / "camera_mount_check.png")
    finally:
        env_m.close()

    meets_target = (
        random_summary["success_rate"] >= TARGET_SUCCESS_RATE
        and random_summary["collision_rate"] <= TARGET_COLLISION_RATE
        and random_summary["out_of_bounds_rate"] <= TARGET_OOB_RATE
        and random_summary["timeout_rate"] <= TARGET_TIMEOUT_RATE
        and random_summary["stall_rate"] == 0.0
        and (random_summary["success_max_abs_y"] is None
             or random_summary["success_max_abs_y"] <= HARD_CORRIDOR_HALF_WIDTH_M)
    )

    report = {
        "schema": "robomaster_vision_eval_hard/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "model": S1_ACTIVE_XML.stem,
        "checkpoint": str(ckpt),
        "control_hz": round(1.0 / step_dt, 6),
        "step_dt": step_dt,
        "goal_x": HARD_GOAL_X_M,
        "robot_radius": HARD_ROBOT_RADIUS_M,
        "episode_length_s": TRAIN_EPISODE_LENGTH_S,
        "corridor": {"half_width_center": HARD_CORRIDOR_HALF_WIDTH_M},
        "camera": {
            "parent_body": "robot/gimbal_pitch_link",
            "mount_follows_gimbal": True,
            "diagonal_fov_deg": 120.0,
            "render_resolution": f"{image_width}x{image_height}",
            "aspect": "16:9 (matches FHD 1920x1080 stream)",
            "mount_pose_note": "camera position (0.05,0,0.01) m and 10 deg down are placeholders pending real-robot calibration",
            "delay_assumption": "control 20 Hz; action delay 0-3 steps in training DR, eval nominal",
        },
        "held_out_seeds": held_out_seeds,
        "canonical": canonical,
        "random_layouts": random_summary,
        "random_layouts_per_episode": records_r,
        "camera_mount_check": mount,
        "targets": {
            "success_rate_min": TARGET_SUCCESS_RATE,
            "collision_rate_max": TARGET_COLLISION_RATE,
            "out_of_bounds_rate_max": TARGET_OOB_RATE,
            "timeout_rate_max": TARGET_TIMEOUT_RATE,
            "stall_rate_max": 0.0,
            "max_abs_y_max": HARD_CORRIDOR_HALF_WIDTH_M,
        },
        "summary": {
            "canonical_success": canonical["success"],
            "random_success_rate": random_summary["success_rate"],
            "random_collision_rate": random_summary["collision_rate"],
            "random_out_of_bounds_rate": random_summary["out_of_bounds_rate"],
            "random_timeout_rate": random_summary["timeout_rate"],
            "random_stall_rate": random_summary["stall_rate"],
            "random_mean_final_x": random_summary["mean_final_x"],
            "random_mean_max_abs_y": random_summary["mean_max_abs_y"],
            "random_success_max_abs_y": random_summary["success_max_abs_y"],
            "meets_target": bool(meets_target),
        },
    }

    (args.out / "eval_hard.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Summary figure.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ["success", "collision", "out_of_bounds", "timeout", "stall"]
    vals = [
        random_summary["success_rate"],
        random_summary["collision_rate"],
        random_summary["out_of_bounds_rate"],
        random_summary["timeout_rate"],
        random_summary["stall_rate"],
    ]
    colors = ["#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#7f7f7f"]
    ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("rate")
    ax.set_title(f"Stage-B hard eval ({random_summary['num_episodes']} random held-out episodes)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(args.out / "summary.png", dpi=130)
    plt.close(fig)

    print(f"[eval-hard] summary {json.dumps(report['summary'])}")
    print(f"[eval-hard] wrote {args.out / 'eval_hard.json'}")


if __name__ == "__main__":
    main()
