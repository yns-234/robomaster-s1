"""Probe: does the FOV override change the onboard camera image?

Builds the v2 scene lane twice (with and without ROBOMASTER_FOVY_OVERRIDE) and compares
the rendered onboard RGB. Used to certify the sim2real FOV probe in docs/09.
"""
import os
import sys
from pathlib import Path

ROOT = Path(r"D:\robomaster project\jumper-main\jumper-main")
sys.path.insert(0, str(ROOT / "tools" / "robomaster" / "world_track_phys"))

import numpy as np  # noqa: E402
from phys_scenes_v2 import SceneV2Lane, get_scene_v2  # noqa: E402


def render_once(scene_id: int) -> tuple[np.ndarray, float]:
    cfg = get_scene_v2(scene_id)
    lane = SceneV2Lane(cfg, seed=7, render_camera=True)
    rgb = lane.render_rgb()
    fovy = float(lane.model.cam_fovy[lane.cam_id])
    return np.asarray(rgb, dtype=np.float32), fovy


if __name__ == "__main__":
    scene_id = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rgb_a, fovy_a = render_once(scene_id)
    os.environ["ROBOMASTER_FOVY_OVERRIDE"] = "80.6"
    rgb_b, fovy_b = render_once(scene_id)
    diff = float(np.abs(rgb_a - rgb_b).mean())
    print(f"scene={scene_id} fovy_default={fovy_a:.2f} fovy_override={fovy_b:.2f} "
          f"mean_abs_pixel_diff={diff:.4f} shape={rgb_a.shape}")
    print("VERDICT:", "override_changes_image" if diff > 0.5 else "override_DID_NOT_CHANGE_IMAGE")

