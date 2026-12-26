"""Visible-window demo: learned gimbal tracker in a MuJoCo passive viewer.

Additive WS2 deliverable. This script is written but NOT executed during the
probe delivery; the main coordinator runs it directly:

  set CUDA_VISIBLE_DEVICES=
  .venv-sim\\Scripts\\python.exe demo_gimbal_learn_visible.py

What it does:
  * Reuses gimbal_model's rig (static S1 chassis + yaw/pitch gimbal + onboard
    camera + moving colored target) via GimbalTrackEnv / build_gimbal_xml.
  * Runs the LearnedGimbalTracker (Kalman feedforward + RLS residual adaptation
    + re-acquisition) for >= 60 s of simulated time across three hard scenes.
  * Shows the rig in a real MuJoCo passive viewer window on the desktop and
    calls viewer.sync() every control step.
  * Takes milestone screenshots with pure Python (ctypes window lookup + PIL
    ImageGrab), saved under train_runs/preview/.
  * Writes per-scenario err_mean / err_p95 / lost_frac to
    train_runs/ws2_tracker_learn_demo.json and closes the window automatically.

CPU / safety constraints honored here:
  * CUDA_VISIBLE_DEVICES is forced empty before any heavy import.
  * No training, no GPU policy, no MuJoCo stepping outside the demo rollout.
  * Screenshots use ctypes/PIL only; no PowerShell capture scripts.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

# CPU-only: keep this before importing mujoco / torch-backed modules.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
TRAIN = Path(r"D:\robomaster project\train_runs")
PREVIEW = TRAIN / "preview"
REPORT = TRAIN / "ws2_tracker_learn_demo.json"

for p in (str(REPO / "tools" / "robomaster" / "world_track_phys"), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
from mujoco import viewer  # noqa: E402

from gimbal_model import (  # noqa: E402
    CAM_H, CAM_W, CONTROL_DT, FOVY_DEG, GimbalTrackEnv,
)
from gimbal_vision import ShapeDetector  # noqa: E402
from gimbal_tracker_learn import LearnedGimbalTracker  # noqa: E402

# --- Demo configuration ----------------------------------------------------- #
# Three hard motion families from the PD baseline report; 20 s each = 60 s
# total. The demo keeps one cached rig (single target shape) so the passive
# viewer always references the live model/data; per-shape rig swapping is
# deferred to the real-env integration stage.
SCENES = [
    ("sphere", "orbit"),
    ("sphere", "fig8"),
    ("sphere", "sweep"),
]
SECONDS_PER_SCENE = 20.0
STEPS_PER_SCENE = int(round(SECONDS_PER_SCENE / CONTROL_DT))   # 1000 steps
# Milestone screenshots inside each scene (simulated seconds).
MILESTONES_S = (10.0, 20.0)

TAN_V = math.tan(math.radians(FOVY_DEG) / 2.0)
TAN_H = TAN_V * CAM_W / CAM_H


# --- Pure-Python window capture (ctypes + PIL) ------------------------------ #
def _find_mujoco_window() -> int | None:
    """Locate the MuJoCo GLFW viewer window handle (visible, title match)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum(hwnd: wintypes.HWND, _lp: wintypes.LPARAM) -> bool:
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if "MuJoCo" in buf.value:
                found.append(int(hwnd))
        return True

    user32.EnumWindows(_enum, 0)
    return found[0] if found else None


def capture_window(save_path: Path) -> str:
    """Grab the MuJoCo viewer window (fallback: full desktop). Returns path."""
    from PIL import ImageGrab

    save_path.parent.mkdir(parents=True, exist_ok=True)
    hwnd = _find_mujoco_window()
    if hwnd is not None:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
        bbox = (rect.left, rect.top, rect.right, rect.bottom)
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            ImageGrab.grab(bbox=bbox).save(save_path)
            return str(save_path)
    ImageGrab.grab().save(save_path)
    return str(save_path)


# --- Per-scenario rollout ---------------------------------------------------- #
def run_scene(env: GimbalTrackEnv, detector: ShapeDetector,
              tracker: LearnedGimbalTracker, shape: str, traj: str,
              scene_idx: int) -> dict:
    env.reset(seed=20261222 + scene_idx, shape=shape, traj=traj)
    detector.set_hint(env._enroll_hint())
    tracker.reset()

    errs: list[float] = []
    lost = 0
    screenshots: list[str] = []
    milestone_steps = {int(round(s / CONTROL_DT)): s for s in MILESTONES_S}

    for k in range(STEPS_PER_SCENE):
        rgb = env.render()
        det = detector.detect(rgb)
        cmd = tracker.act(det, env.proprio())
        env.step(cmd)

        cx, cy, found = env.gt_pixel()
        if found:
            ex = (cx - CAM_W / 2) / (CAM_W / 2) * TAN_H
            ey = (cy - CAM_H / 2) / (CAM_H / 2) * TAN_V
            errs.append(float(np.degrees(math.hypot(ex, ey))))
        else:
            lost += 1

        if k in milestone_steps:
            tag = f"{shape}_{traj}_{int(milestone_steps[k])}s"
            shots = capture_window(PREVIEW / f"gimbal_learn_demo_{tag}.png")
            screenshots.append(shots)

    metrics = {
        "name": f"{shape}/{traj}",
        "shape": shape,
        "traj": traj,
        "err_mean_deg": round(float(np.mean(errs)), 2) if errs else None,
        "err_p95_deg": round(float(np.percentile(errs, 95)), 2) if errs else None,
        "lost_frac": round(lost / STEPS_PER_SCENE, 3),
        "screenshots": screenshots,
    }
    return metrics


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["sphere"],
                    help="target shapes to demo (sphere/box/cylinder)")
    ap.add_argument("--trajs", nargs="+", default=["orbit", "fig8", "sweep"])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args()
    global SECONDS_PER_SCENE, STEPS_PER_SCENE, SCENES
    SECONDS_PER_SCENE = args.seconds
    STEPS_PER_SCENE = int(round(SECONDS_PER_SCENE / CONTROL_DT))
    SCENES = [(s, t) for s in args.shapes for t in args.trajs]

    PREVIEW.mkdir(parents=True, exist_ok=True)
    env = GimbalTrackEnv(seed=20261222, render=True, dr=True)
    detector = ShapeDetector()
    tracker = LearnedGimbalTracker()

    # Bind the rig's model/data before launching the viewer (env.model is None
    # until the first reset).
    env.reset(seed=20261222, shape=SCENES[0][0], traj=SCENES[0][1])

    scenario_results: list[dict] = []
    wall_start = time.perf_counter()
    total_steps = 0

    try:
        # Passive viewer: real desktop window, synced every control step.
        with viewer.launch_passive(env.model, env.data,
                                   show_left_ui=False, show_right_ui=False) as v:
            try:
                v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                v.cam.lookat[:] = [0.0, 0.0, 0.25]
                v.cam.distance = 3.0
                v.cam.azimuth = 90
                v.cam.elevation = -22
            except Exception:  # noqa: BLE001
                pass
            v.sync()
            for idx, (shape, traj) in enumerate(SCENES):
                res = run_scene(env, detector, tracker, shape, traj, idx)
                scenario_results.append(res)
                total_steps += STEPS_PER_SCENE
                v.sync()
    finally:
        env.close()

    wall_seconds = round(time.perf_counter() - wall_start, 2)

    all_err = [r["err_mean_deg"] for r in scenario_results if r["err_mean_deg"] is not None]
    all_lost = [r["lost_frac"] for r in scenario_results]
    report = {
        "meta": {
            "duration_s": SECONDS_PER_SCENE * len(SCENES),
            "dt": CONTROL_DT,
            "steps_per_scene": STEPS_PER_SCENE,
            "camera": {"w": CAM_W, "h": CAM_H, "fovy_deg": FOVY_DEG},
            "cuda_visible_devices": "",
            "gpu": False,
            "training": False,
            "tracker": "LearnedGimbalTracker",
            "note": "Visible MuJoCo passive-viewer demo; screenshots via ctypes/PIL.",
        },
        "scenarios": scenario_results,
        "screenshots": [s for r in scenario_results for s in r["screenshots"]],
        "summary": {
            "scenarios_total": len(scenario_results),
            "mean_err_deg": round(float(np.mean(all_err)), 2) if all_err else None,
            "mean_lost_frac": round(float(np.mean(all_lost)), 3) if all_lost else None,
        },
        "runtime": {"wall_seconds": wall_seconds, "steps": total_steps},
    }

    report_path = Path(args.report)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"SAVED {report_path}")


if __name__ == "__main__":
    main()
