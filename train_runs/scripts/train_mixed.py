"""Launcher: train the existing PPO/DAgger pipeline on a MIX of v2 scenes.

Additive wrapper (does not modify train_phys_rl). Reuses train_visible._attach
for real desktop MuJoCo windows + pure-Python screenshots + heartbeat.

Example:
  python train_mixed.py --view-lanes 2 --mixed-scenes 2 4 5 6 --envs-per-scene 5 \
      --mode teacher --iters 60 --motor-dr --camera-dr --out <dir>
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

TRAIN = Path(r"D:\robomaster project\train_runs")
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT = REPO / "tools" / "robomaster" / "world_track_phys"
for p in (str(WT), str(REPO), str(REPO / "tools" / "robomaster" / "world_track"),
          str(TRAIN / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_phys_rl as T  # noqa: E402
import train_visible as V  # noqa: E402
from mixed_scene_env import MixedSceneVecEnv  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from camera_model import CameraConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--view-lanes", type=int, default=2)
    ap.add_argument("--shot-every", type=float, default=30.0)
    ap.add_argument("--mixed-scenes", type=int, nargs="+", default=[2, 4, 5, 6])
    ap.add_argument("--envs-per-scene", type=int, default=5)
    ap.add_argument("--random-spawn", action="store_true",
                    help="randomize spawn along the track each reset (full-track coverage)")
    known, rest = ap.parse_known_args()

    orig_make_env = T._make_env

    def patched(args, render_camera):
        motor = MotorConfig(enable=True) if args.motor_dr else None
        camera = CameraConfig(enable=True) if args.camera_dr else None
        env = MixedSceneVecEnv(known.mixed_scenes, known.envs_per_scene, seed=args.seed,
                               render_camera=render_camera, motor=motor, camera=camera,
                               random_spawn=known.random_spawn)
        print(f"[mixed] scenes={known.mixed_scenes} envs_per_scene={known.envs_per_scene} "
              f"total={env.num_envs}", flush=True)
        return V._attach(env, known.view_lanes)

    T._make_env = patched
    threading.Thread(target=V._shot_loop, args=(known.shot_every,), daemon=True).start()
    threading.Thread(target=V._heartbeat_loop, daemon=True).start()
    sys.argv = [sys.argv[0]] + rest
    T.main()


if __name__ == "__main__":
    main()