"""One-off probe (outside repo): WS2 gimbal PD baseline across shapes x trajectories.
Measures real-time moving-target tracking error (deg) + lost fraction; saves a strip/GIF.
"""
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

import imageio.v2 as imageio  # noqa: E402
from gimbal_model import GimbalTrackEnv, SHAPES, TRAJS, CAM_W, CAM_H  # noqa: E402
from gimbal_vision import ShapeDetector  # noqa: E402
from gimbal_control import PDTracker, TAN_H, TAN_V  # noqa: E402

env = GimbalTrackEnv(seed=0, render=True, dr=True)
det = ShapeDetector()
results = {}
strip_frames = []
for shape in SHAPES:
    for traj in TRAJS:
        env.reset(seed=1, shape=shape, traj=traj)
        det.set_hint(env._enroll_hint())
        pd = PDTracker()
        errs, lost = [], 0
        for k in range(150):
            rgb = env.render()
            d = det.detect(rgb)
            cmd = pd.act(d, env.proprio())
            env.step(cmd)
            cx, cy, found = env.gt_pixel()
            if found:
                ex = (cx - CAM_W / 2) / (CAM_W / 2) * TAN_H
                ey = (cy - CAM_H / 2) / (CAM_H / 2) * TAN_V
                errs.append(float(np.degrees(np.hypot(ex, ey))))
            else:
                lost += 1
            if shape == "sphere" and traj == "orbit" and k % 10 == 0:
                strip_frames.append(rgb.copy())
        results[f"{shape}/{traj}"] = {
            "err_mean_deg": round(float(np.mean(errs)), 2) if errs else None,
            "err_p95_deg": round(float(np.percentile(errs, 95)), 2) if errs else None,
            "lost_frac": round(lost / 150, 3),
        }
env.close()

if strip_frames:
    imageio.mimsave(PRE / "gimbal_pd_orbit.gif", strip_frames, duration=0.1)
    combo = np.concatenate(strip_frames[:6], axis=1)
    imageio.imwrite(PRE / "gimbal_pd_strip.png", combo)

(Path(r"D:\robomaster project\train_runs") / "gimbal_pd_report.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results))
print("SAVED gimbal_pd_orbit.gif / gimbal_pd_strip.png")