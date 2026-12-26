"""One-off probe (outside repo): WS5 layer unit validation on synthetic open-field frames.
The walled stadium track is the WRONG test bed (corridor walls read as obstacles); the layer
is meant for open fields with discrete obstacles. Validate: clear -> pass; box ahead -> brake.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
sys.path.insert(0, str(REPO / "tools" / "robomaster" / "world_track_phys"))
from chassis_vision import ChassisVision  # noqa: E402

H, W = 72, 128
clear = np.tile(np.array([200, 170, 120], np.uint8), (H, W, 1))
box = clear.copy()
box[40:70, 50:78] = [40, 40, 45]          # discrete dark obstacle ahead-center
box_left = clear.copy()
box_left[40:70, 8:36] = [40, 40, 45]     # obstacle ahead-left (clear of ego mask)

cv = ChassisVision()
base = np.array([0.6, 0, 0, 0, 0], np.float32)
out = {}
for name, img in (("clear", clear), ("box_center", box), ("box_left", box_left)):
    e = cv.estimate(img)
    c = cv.corrective(img, base)
    out[name] = {"dist_norm": round(e["dist_norm"], 3),
                 "imbalance": round(e["imbalance"], 3),
                 "vx": round(float(c[0]), 3), "wz": round(float(c[2]), 3)}
print(out)
assert out["clear"]["vx"] == 0.6, "clear field must not intervene"
assert out["box_center"]["vx"] < 0.6, "obstacle ahead must brake/slow"
assert out["box_left"]["wz"] > 0, "obstacle left must steer right"
print("WS5_UNIT_OK")