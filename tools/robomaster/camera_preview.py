#!/usr/bin/env python3
"""First-person camera preview for `robomaster.flat` (Batch 3, sim only).

What it does
------------
Builds the S1 task in replay mode with the Batch-3 opt-in scene switches
(``camera=True, obstacles=True``, one environment), runs the trained velocity
policy through a fixed scripted demo around the visual-only obstacle field and
saves what the simulated on-board camera sees:

  * ``frames/frame_NN_<label>.png``  - one 640x360 RGB frame per demo segment,
  * ``contact_sheet.png``            - 3x2 labelled contact sheet,
  * ``camera_drive.mp4``             - first-person video (20 fps, optional),
  * ``camera_preview.json``          - schema ``robomaster_camera_preview/1``
                                       with camera pose/FOV, obstacle list,
                                       per-frame stats, robot poses and checks.

Scope: rendering verification only -- the camera is NOT part of the policy
observations, no training happens here, and the obstacle field is visual-only
(no collisions).  Render failures are reported as errors, never masked.

Usage (repo root, in .venv-sim):
    python tools/robomaster/camera_preview.py
    python tools/robomaster/camera_preview.py --checkpoint <model_N.pt> --out <DIR> --no-video
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from mjrl.checkpoint import newest_checkpoint
from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.constants import (
    CAMERA_DIAG_FOV_DEG,
    CAMERA_HEIGHT,
    CAMERA_NAME,
    CAMERA_PARENT_BODY,
    CAMERA_PITCH_DOWN_DEG,
    CAMERA_POS_IN_HEAD,
    CAMERA_WIDTH,
    camera_fovy_from_diagonal_fov,
    camera_quat_pitch_down,
)
from tasks.robomaster.common.scene_obstacles import obstacle_field_dicts

TASK_ID = "robomaster.flat"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.flat"
DEFAULT_OUT = REPO_ROOT.parent.parent / "exports" / "robomaster_camera_preview"

# Scripted demo: (key, label_en, label_zh, duration_s, (vx, vy, wz)).
# All commands sit inside the trained command ranges (+/-0.3 m/s, +/-1.0 rad/s)
# so the Batch-2 velocity policy tracks them.
DEMO_SEGMENTS: tuple[tuple[str, str, str, float, tuple[float, float, float]], ...] = (
    ("stand", "stand", "原地待命", 1.0, (0.0, 0.0, 0.0)),
    ("forward", "forward", "前进", 2.0, (0.20, 0.0, 0.0)),
    ("strafe_left", "strafe left", "左横移", 2.0, (0.0, 0.20, 0.0)),
    ("yaw_right", "yaw right", "右转", 1.5, (0.0, 0.0, -0.70)),
    ("strafe_right", "strafe right", "右横移", 2.0, (0.0, -0.20, 0.0)),
    ("stop", "stop", "停车", 1.0, (0.0, 0.0, 0.0)),
)

CONTACT_COLS = 3
LABEL_BAR_PX = 36


def _resolve_ckpt(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(DEFAULT_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[camera] no checkpoint under {DEFAULT_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[camera] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[camera] checkpoint does not exist: {path}")
    return path


def _schedule(segments) -> tuple[list[tuple[float, float, str]], float]:
    """Return [(start_s, end_s, key), ...] and total duration."""
    out = []
    t = 0.0
    for key, _en, _zh, dur, _cmd in segments:
        out.append((t, t + dur, key))
        t += dur
    return out, t


def _make_script(segments, schedule):
    def script(t_s: float) -> dict[str, list[float]]:
        t = min(max(t_s, 0.0), schedule[-1][1] - 1e-9)
        for (start, end, key), seg in zip(schedule, segments, strict=True):
            if start <= t < end:
                return {"twist": list(seg[4])}
        return {"twist": list(segments[-1][4])}

    return script


def _place_at_origin(env) -> None:
    """Deterministic preview spawn: (0, 0) on the grid facing +X (yaw=0)."""
    robot = env.scene["robot"]
    pos = robot.data.joint_pos.clone()
    vel = torch.zeros_like(robot.data.joint_vel)
    for name in ("base_x", "base_y", "base_yaw", "gimbal_yaw", "gimbal_pitch"):
        idx = robot.joint_names.index(name)
        pos[:, idx] = 0.0
    robot.write_joint_state_to_sim(pos, vel)
    env.scene.write_data_to_sim()
    env.sim.forward()


def _robot_pose(env) -> dict:
    robot = env.scene["robot"]
    names = robot.joint_names
    jp = robot.data.joint_pos[0].detach().cpu()
    yaw = float(jp[names.index("base_yaw")])
    return {
        "x": round(float(jp[names.index("base_x")]), 4),
        "y": round(float(jp[names.index("base_y")]), 4),
        "yaw_rad": round(yaw, 4),
        "yaw_deg": round(math.degrees(yaw), 2),
    }


def _frame_stats(rgb: np.ndarray) -> dict:
    arr = rgb.astype(np.float32)
    bright = arr.max(axis=-1) >= 15.0
    return {
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std()), 3),
        "black_fraction": round(float(1.0 - bright.mean()), 4),
    }


def _mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def _load_font(size: int):
    from PIL import ImageFont

    candidates = (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_contact_sheet(items: list[tuple[str, np.ndarray]]):
    from PIL import Image, ImageDraw

    cols = CONTACT_COLS
    rows = math.ceil(len(items) / cols)
    width, height = CAMERA_WIDTH, CAMERA_HEIGHT
    bar = LABEL_BAR_PX
    sheet = Image.new("RGB", (cols * width, rows * (height + bar)), (17, 17, 20))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(20)
    for i, (label, rgb) in enumerate(items):
        row, col = divmod(i, cols)
        x0 = col * width
        y0 = row * (height + bar)
        draw.rectangle([x0, y0, x0 + width - 1, y0 + bar - 1], fill=(28, 28, 34))
        draw.text((x0 + 10, y0 + 8), label, fill=(240, 240, 240), font=font)
        sheet.paste(Image.fromarray(rgb), (x0, y0 + bar))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", default=None, help="model_*.pt (default: newest run)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--backend", default="auto", help="warp / native / auto")
    parser.add_argument("--device", default="auto", help="cuda:0 / cpu / auto")
    parser.add_argument("--no-video", action="store_true", help="skip camera_drive.mp4")
    args = parser.parse_args()

    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    out_dir: Path = args.out
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Remove this tool's own frames from a previous run (segment names may change).
    for stale in frames_dir.glob("frame_*.png"):
        stale.unlink()
    print(f"[camera] checkpoint {ckpt}")
    print(f"[camera] output dir {out_dir.resolve()}")

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend=args.backend, device=args.device, num_envs=1, training=False)
    print(res.banner())
    use_backend(res)

    import tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjrl.replay import script_commands, skip_rewards

    env_cfg = tasks.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True, task_args={"camera": True, "obstacles": True}
    )
    env_cfg.scene.num_envs = 1
    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    fovy_deg = camera_fovy_from_diagonal_fov(CAMERA_DIAG_FOV_DEG, CAMERA_WIDTH, CAMERA_HEIGHT)
    print(
        f"[camera] scene: camera=on ({CAMERA_NAME} on {CAMERA_PARENT_BODY}, "
        f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}, fovy={fovy_deg:.2f} deg, "
        f"pitch_down={CAMERA_PITCH_DOWN_DEG} deg) obstacles=on "
        f"({len(obstacle_field_dicts())} geoms) num_envs=1"
    )

    env = ManagerBasedRlEnv(cfg=env_cfg, device=res.device)
    video_writer = None
    video_path = out_dir / "camera_drive.mp4"
    try:
        skip_rewards(env)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = tasks.load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=res.device)
        runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=res.device)
        policy = runner.get_inference_policy(device=res.device)

        step_dt = float(env.step_dt)
        schedule, total_duration = _schedule(DEMO_SEGMENTS)
        total_steps = int(round(total_duration / step_dt))
        capture_steps = {
            int(round(end / step_dt)): (i, key, en, zh, cmd)
            for i, ((_start, end, key), (_k, en, zh, _dur, cmd)) in enumerate(
                zip(schedule, DEMO_SEGMENTS, strict=True)
            )
        }

        script_commands(env, _make_script(DEMO_SEGMENTS, schedule))
        wrapped.reset()
        _place_at_origin(env)

        # Make the very first observation carry the first demo command instead
        # of the random command sampled at reset (script_commands only takes
        # effect from the first env.step's command update onward).
        term = env.command_manager.get_term("twist")
        first_cmd = DEMO_SEGMENTS[0][4]
        term.vel_command_b[0] = term.vel_command_b.new_tensor(first_cmd)
        term.vel_command_w[0] = term.vel_command_b[0]
        obs = wrapped.get_observations()

        camera = env.scene[CAMERA_NAME]
        if camera.cfg.width != CAMERA_WIDTH or camera.cfg.height != CAMERA_HEIGHT:
            raise RuntimeError(
                f"camera resolution mismatch: sensor {camera.cfg.width}x{camera.cfg.height}"
            )
        print(
            f"[camera] camera idx={camera.camera_idx}, data_types={camera.cfg.data_types}, "
            f"control {1.0 / step_dt:.1f} Hz, demo {total_duration:.1f} s = {total_steps} steps"
        )

        if not args.no_video:
            import imageio_ffmpeg

            video_writer = imageio_ffmpeg.write_frames(
                str(video_path),
                (CAMERA_WIDTH, CAMERA_HEIGHT),
                fps=1.0 / step_dt,
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
            next(video_writer)

        captured: list[dict] = []
        video_frames = 0
        for k in range(total_steps):
            with torch.inference_mode():
                actions = policy(obs)
                obs, _rew, dones, _extras = wrapped.step(actions)
            if bool(dones.any()):
                print(f"[camera] warning: environment reset at step {k + 1}")

            rgb_t = camera.data.rgb[0].detach().cpu()
            # Copy: on the native backend the sensor tensor is a view into a
            # reusable buffer that the next step overwrites in place.
            rgb = np.array(rgb_t.numpy(), dtype=np.uint8, copy=True)
            if rgb.shape != (CAMERA_HEIGHT, CAMERA_WIDTH, 3):
                raise RuntimeError(f"unexpected RGB shape {rgb.shape}")

            if video_writer is not None:
                video_writer.send(rgb)
                video_frames += 1

            cap_step = k + 1
            if cap_step in capture_steps:
                idx, key, en, zh, cmd = capture_steps[cap_step]
                t_s = round(cap_step * step_dt, 3)
                fname = f"frame_{idx + 1:02d}_{key}.png"
                from PIL import Image

                Image.fromarray(rgb).save(frames_dir / fname)
                stats = _frame_stats(rgb)
                captured.append(
                    {
                        "index": idx + 1,
                        "key": key,
                        "label_en": en,
                        "label_zh": zh,
                        "time_s": t_s,
                        "command": {"vx": cmd[0], "vy": cmd[1], "wz": cmd[2]},
                        "file": f"frames/{fname}",
                        "robot_pose": _robot_pose(env),
                        "stats": stats,
                        "_rgb": rgb,
                    }
                )
                print(
                    f"[camera] captured {fname} t={t_s:.2f}s pose="
                    f"({captured[-1]['robot_pose']['x']:+.2f},"
                    f"{captured[-1]['robot_pose']['y']:+.2f},"
                    f"{captured[-1]['robot_pose']['yaw_deg']:+.0f} deg) "
                    f"mean={stats['mean']:.1f} std={stats['std']:.1f} "
                    f"black={stats['black_fraction'] * 100:.1f}%"
                )

        if video_writer is not None:
            video_writer.close()
            video_writer = None

        if len(captured) != len(DEMO_SEGMENTS):
            raise RuntimeError(
                f"expected {len(DEMO_SEGMENTS)} captured frames, got {len(captured)}"
            )

        # Checks: images must not be blank, and the view must change as the
        # robot moves/turns (a frozen renderer would fail both).
        non_black = all(f["stats"]["std"] > 5.0 and f["stats"]["black_fraction"] < 0.6 for f in captured)
        diffs = {
            "first_vs_second": _mean_abs_diff(captured[0]["_rgb"], captured[1]["_rgb"]),
            "first_vs_last": _mean_abs_diff(captured[0]["_rgb"], captured[-1]["_rgb"]),
        }
        scene_changes = diffs["first_vs_second"] > 1.0 and diffs["first_vs_last"] > 1.0

        # Contact sheet (labels: "1/6 原地待命 stand  t=1.0s").
        sheet_items = [
            (
                f"{f['index']}/{len(captured)}  {f['label_zh']} {f['label_en']}  t={f['time_s']:.1f}s",
                f["_rgb"],
            )
            for f in captured
        ]
        sheet = _make_contact_sheet(sheet_items)
        sheet_path = out_dir / "contact_sheet.png"
        sheet.save(sheet_path)

        video_info = None
        if not args.no_video:
            size = video_path.stat().st_size if video_path.is_file() else 0
            video_info = {
                "file": video_path.name,
                "fps": 1.0 / step_dt,
                "frames": video_frames,
                "duration_s": round(video_frames * step_dt, 3),
                "size_bytes": size,
            }

        cam_quat = camera_quat_pitch_down(CAMERA_PITCH_DOWN_DEG)
        for f in captured:
            f.pop("_rgb", None)
        report = {
            "schema": "robomaster_camera_preview/1",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task": TASK_ID,
            "checkpoint": str(ckpt),
            "backend": res.backend,
            "device": res.device,
            "num_envs": 1,
            "env_mode": {
                "play": True,
                "realism": "nominal (play=True)",
                "camera": True,
                "obstacles": True,
                "control_hz": round(1.0 / step_dt, 6),
            },
            "camera": {
                "name": CAMERA_NAME,
                "parent_body": CAMERA_PARENT_BODY,
                "pos": list(CAMERA_POS_IN_HEAD),
                "quat_wxyz": [round(v, 6) for v in cam_quat],
                "pitch_down_deg": CAMERA_PITCH_DOWN_DEG,
                "diag_fov_deg": CAMERA_DIAG_FOV_DEG,
                "fovy_deg": round(fovy_deg, 4),
                "width": CAMERA_WIDTH,
                "height": CAMERA_HEIGHT,
                "data_types": list(camera.cfg.data_types),
                "use_textures": bool(camera.cfg.use_textures),
                "use_shadows": bool(camera.cfg.use_shadows),
                "note": "sim placeholder: DJI 120 deg diagonal FOV at 16:9 -> fovy; "
                        "mount offset/pitch are assumptions to calibrate on the real S1",
            },
            "obstacles": {
                "geom_group": 2,
                "collidable": False,
                "count": len(obstacle_field_dicts()),
                "items": obstacle_field_dicts(),
                "note": "visual-only geoms near the origin (environment 0, num_envs=1); "
                        "no collisions, physics identical to the obstacle-free task",
            },
            "demo": {
                "total_duration_s": round(total_duration, 3),
                "segments": [
                    {
                        "key": key,
                        "label_en": en,
                        "label_zh": zh,
                        "duration_s": dur,
                        "command": {"vx": cmd[0], "vy": cmd[1], "wz": cmd[2]},
                    }
                    for key, en, zh, dur, cmd in DEMO_SEGMENTS
                ],
            },
            "frames": captured,
            "checks": {
                "all_frames_non_black": bool(non_black),
                "scene_changes_with_motion": bool(scene_changes),
                "mean_abs_diff_first_vs_second": round(diffs["first_vs_second"], 3),
                "mean_abs_diff_first_vs_last": round(diffs["first_vs_last"], 3),
                "passed": bool(non_black and scene_changes),
            },
            "artifacts": {
                "contact_sheet": sheet_path.name,
                "frames_dir": "frames",
                "video": video_info,
            },
        }
        report_path = out_dir / "camera_preview.json"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[camera] contact sheet {sheet_path.resolve()}")
        if video_info is not None:
            print(
                f"[camera] video {video_path.resolve()} "
                f"({video_info['frames']} frames, {video_info['duration_s']:.1f}s, "
                f"{video_info['size_bytes']} bytes)"
            )
        print(f"[camera] report {report_path.resolve()}")
        print(
            f"[camera] checks non_black={non_black} scene_changes={scene_changes} "
            f"diff(first,second)={diffs['first_vs_second']:.2f} "
            f"diff(first,last)={diffs['first_vs_last']:.2f}"
        )
        if not report["checks"]["passed"]:
            raise SystemExit("[camera] FAILED: rendered frames look blank or static")
    finally:
        if video_writer is not None:
            try:
                video_writer.close()
            except Exception:  # noqa: BLE001
                pass
        env.close()


if __name__ == "__main__":
    main()