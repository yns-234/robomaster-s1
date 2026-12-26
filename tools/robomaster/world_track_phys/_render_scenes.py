"""One-off scene visualization probe (outside tests/). Renders third-person overview
+ onboard camera for every phys scene, saves PNGs + montages to a writable dir, and
prints per-scene geometry/contact stats for the realism audit.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (str(HERE), str(REPO), str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from phys_rl_env import SinglePhysLane  # noqa: E402
from phys_scenes import build_phys_scenes  # noqa: E402

OUT = (Path(__file__).resolve().parents[3].joinpath('train_runs', 'preview'))
OUT.mkdir(parents=True, exist_ok=True)

stats = []
overviews = []
onboards = []
for cfg in build_phys_scenes():
    lane = SinglePhysLane(cfg, seed=3, render_camera=True)
    lane.reset()
    # Drive forward a little so the robot sits inside the terrain, not at the spawn edge.
    for _ in range(25):
        lane.step(np.array([0.6, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    st = lane.driver.body_state(lane.data)

    # Onboard camera (native student resolution 128x72).
    ob = lane.render_rgb()
    Image.fromarray(ob).save(OUT / f"s{cfg.sid}_onboard.png")
    onboards.append(Image.fromarray(ob).resize((256, 144), Image.NEAREST))

    # Third-person overview at higher resolution.
    ov_r = mujoco.Renderer(lane.model, height=360, width=480)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [st["x"], st["y"], 0.12]
    cam.distance = 2.6
    cam.elevation = -28.0
    cam.azimuth = 115.0
    ov_r.update_scene(lane.data, camera=cam)
    ov = ov_r.render().copy()
    Image.fromarray(ov).save(OUT / f"s{cfg.sid}_overview.png")
    overviews.append(Image.fromarray(ov).resize((320, 240)))
    ov_r.close()

    stats.append({
        "sid": cfg.sid, "key": cfg.key, "ngeom": int(lane.model.ngeom),
        "nbody": int(lane.model.nbody), "ncon": int(lane.data.ncon),
        "robot_xyz": [round(st["x"], 3), round(st["y"], 3), round(st["z"], 3)],
        "mu": round(lane.last_mu, 3),
    })
    lane.close()

def montage(imgs, cols, path, pad=4, bg=(24, 26, 30)):
    rows = (len(imgs) + cols - 1) // cols
    w, h = imgs[0].size
    canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), bg)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    canvas.save(path)

montage(overviews, 3, OUT / "montage_overviews.png")
montage(onboards, 3, OUT / "montage_onboard.png")
print(json.dumps(stats, indent=2))
print("SAVED_TO", str(OUT))
