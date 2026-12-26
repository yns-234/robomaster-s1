"""One-off probe (outside repo): WS5 monocular chassis vision avoidance layer."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
PRE = Path(r"D:\robomaster project\train_runs\preview")
PRE.mkdir(parents=True, exist_ok=True)
for p in (str(REPO / "tools" / "robomaster" / "world_track_phys"), str(REPO),
          str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from phys_rl_env import SinglePhysLane  # noqa: E402
from phys_scenes import get_phys_scene  # noqa: E402
from chassis_vision import ChassisVision  # noqa: E402

ln = SinglePhysLane(get_phys_scene(1), seed=3, render_camera=True)
ln.reset()
for _ in range(30):
    ln.step(np.array([0.6, 0, 0, 0, 0], dtype=np.float32))
rgb = ln.render_rgb()
ln.close()

cv = ChassisVision()
e = cv.estimate(rgb)
base = np.array([0.6, 0, 0, 0, 0], dtype=np.float32)
cmd = cv.corrective(rgb, base)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
axes[0].imshow(rgb)
axes[0].set_title("onboard RGB")
axes[0].axis("off")
axes[1].imshow(cv.floor_mask(rgb), cmap="gray")
axes[1].set_title("floor mask (white=free)")
axes[1].axis("off")
h, w = rgb.shape[:2]
y0 = int(h * (1 - cv.cfg.lower_frac))
col = (~cv.floor_mask(rgb[y0:])).mean(axis=0)
axes[2].plot(col)
axes[2].axvline(w / 2, color="r", ls="--")
axes[2].set_title("per-column obstacle occupancy")
axes[2].set_xlabel("column")
fig.tight_layout()
fig.savefig(PRE / "chassis_vision_estimate.png", dpi=120)
plt.close(fig)

report = {"estimate": {k: round(v, 4) for k, v in e.items()},
          "base_cmd": base.tolist(), "corrective_cmd": [round(float(x), 3) for x in cmd]}
(Path(r"D:\robomaster project\train_runs") / "chassis_vision_report.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report))
print("SAVED chassis_vision_estimate.png")