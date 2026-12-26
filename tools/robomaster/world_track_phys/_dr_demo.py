"""One-off BEFORE/AFTER visual-DR demo (outside tests/). Renders scene 1 onboard +
overview with and without domain randomization, saves a comparison montage.
"""
from __future__ import annotations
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
from phys_scenes import get_phys_scene  # noqa: E402
from phys_visual_dr import VisualDR, VisualDRConfig  # noqa: E402

OUT = (Path(__file__).resolve().parents[3].joinpath('train_runs', 'preview'))
OUT.mkdir(parents=True, exist_ok=True)

lane = SinglePhysLane(get_phys_scene(1), seed=3, render_camera=True)
lane.reset()
for _ in range(25):
    lane.step(np.array([0.6, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
st = lane.driver.body_state(lane.data)

def overview(renderer, opt=None):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [st["x"], st["y"], 0.12]
    cam.distance = 2.6
    cam.elevation = -28.0
    cam.azimuth = 115.0
    renderer.update_scene(lane.data, camera=cam, scene_option=opt)
    return renderer.render().copy()

# BEFORE (default render path).
ob_before = lane.render_rgb()
ov_r = mujoco.Renderer(lane.model, height=360, width=480)
ov_before = overview(ov_r)

# AFTER (visual DR: skybox + randomized light + photometric).
dr = VisualDR(VisualDRConfig(enable=True), seed=11)
tiles_ob = [Image.fromarray(ob_before).resize((256, 144), Image.NEAREST)]
tiles_ov = [Image.fromarray(ov_before).resize((320, 240))]
for k in range(3):
    p = dr.sample_episode()
    ob_after = dr.render(lane, p)
    dr.randomize_lights(lane.model, p)
    ov_after = overview(ov_r)
    ov_after = dr.add_sky(ov_after, p)
    ov_after = dr.apply_photometric(ov_after, p)
    tiles_ob.append(Image.fromarray(ob_after).resize((256, 144), Image.NEAREST))
    tiles_ov.append(Image.fromarray(ov_after).resize((320, 240)))
    Image.fromarray(ob_after).save(OUT / f"dr_onboard_{k}.png")
    Image.fromarray(ov_after).save(OUT / f"dr_overview_{k}.png")
ov_r.close()
lane.close()

def row(imgs, path, pad=4, bg=(24, 26, 30)):
    w, h = imgs[0].size
    canvas = Image.new("RGB", (len(imgs) * w + (len(imgs) + 1) * pad, h + 2 * pad), bg)
    for i, im in enumerate(imgs):
        canvas.paste(im, (pad + i * (w + pad), pad))
    canvas.save(path)

row(tiles_ob, OUT / "dr_compare_onboard.png")
row(tiles_ov, OUT / "dr_compare_overview.png")
print("SAVED dr_compare_onboard.png / dr_compare_overview.png (col0=BEFORE, col1-3=AFTER DR)")
