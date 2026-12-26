"""OPTIONAL desktop visible runner for the v3 env layer.

⚠️ 本轮（CPU 数值验证阶段）**只写好本脚本，未执行、未开窗、未渲染、未截图**。
   当前桌面有其它任务占用真实 MuJoCo 窗口；待可见训练/评测阶段再手动运行。

What it does when launched later
--------------------------------
* Builds ``V3VecEnv`` (v3 scenes × N copies, one S1 + one rich random target per copy).
* Opens a REAL desktop window through ``mujoco.viewer.launch_passive`` (not a webpage,
  not an MJPEG stream, not an animation).
* Steps the sim with zero actions and keeps the viewer in sync.
* Optional screenshots go through an offscreen ``mujoco.Renderer`` + PIL (pure Python);
  no PowerShell window-capture script is used.

Usage (later, when a desktop window is allowed)
----------------------------------------------
  python run_v3_visible.py --scene-ids 201 --num-envs 1 --steps 300 --seed 2026
  python run_v3_visible.py --scene-ids 201 202 --num-envs 2 --steps 600 --save-png D:\\robomaster project\\train_runs\\v3_random\\preview

Hard rules retained for this runner
-----------------------------------
* No GPU training / policy evaluation when opened for a visual check.
* Screenshots are offscreen Renderer frames saved by PIL, never a desktop capture tool.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(REPO_ROOT), str(REPO_ROOT / "tools" / "robomaster" / "world_track")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phys_scenes_v3_env import V3VecEnv  # noqa: E402


def _save_png(lane, path: Path, height: int = 360, width: int = 480) -> None:
    """Offscreen Renderer + PIL screenshot (pure Python; no desktop capture)."""
    from PIL import Image  # noqa: WPS433  (imported lazily so headless import stays light)

    renderer = mujoco.Renderer(lane.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    st = lane.driver.body_state(lane.data)
    cam.lookat[:] = [st["x"], st["y"], 0.12]
    cam.distance = 3.0
    cam.elevation = -28.0
    cam.azimuth = 115.0
    renderer.update_scene(lane.data, camera=cam)
    img = renderer.render().copy()
    Image.fromarray(img).save(path)
    renderer.close()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-ids", type=int, nargs="+", default=None,
                    help="v3 scene ids (default 201..205)")
    ap.add_argument("--num-envs", type=int, default=1,
                    help="copies per scene (viewer shows lanes[0])")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--save-png", default=None,
                    help="optional directory for offscreen PNG snapshots")
    ap.add_argument("--png-every", type=int, default=100,
                    help="save a snapshot every N steps (requires --save-png)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    png_dir = Path(args.save_png) if args.save_png else None
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)

    venv = V3VecEnv(scene_ids=args.scene_ids, num_envs=args.num_envs,
                    seed=args.seed, render_camera=False)
    lane = venv.lanes[0]
    zero_actions = np.zeros((venv.num_envs, venv.action_dim), dtype=np.float32)

    try:
        with mujoco.viewer.launch_passive(lane.model, lane.data) as viewer:
            for k in range(args.steps):
                venv.step(zero_actions)
                viewer.sync()
                if png_dir is not None and k % args.png_every == 0:
                    _save_png(lane, png_dir / f"v3_step_{k:04d}.png")
                time.sleep(0.01)
    finally:
        venv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
