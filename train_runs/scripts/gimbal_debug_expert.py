r"""Disambiguate expert tracking error: detection error vs true gt_pixel error."""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT = REPO / "tools" / "robomaster" / "world_track_phys"
sys.path.insert(0, str(WT)); sys.path.insert(0, str(REPO))
from gimbal_model import CAM_H, CAM_W, GimbalTrackEnv
from gimbal_vision import ShapeDetector
from gimbal_control import PDTracker, expert_action

def run(mode, seed=201, steps=250, speed=1.25):
    env = GimbalTrackEnv(seed=6, render=True, dr=True)
    det = ShapeDetector()
    env.reset(seed=seed, traj="sweep", speed=speed)
    det.set_hint(env.hint_rgb)
    ctrl = PDTracker(kp=10, kd=0.12) if mode == "pd" else None
    if ctrl: ctrl.reset()
    prev = None
    det_err, gt_err, lost = [], [], 0
    for i in range(steps):
        rgb = env.render()
        d = det.detect(rgb, prev_center=prev)
        prev = (d.cx, d.cy) if d.found else prev
        gu, gv, vis = env.gt_pixel()
        gt_err.append(math.hypot(gu - CAM_W/2, gv - CAM_H/2))
        if d.found:
            det_err.append(math.hypot(d.cx - CAM_W/2, d.cy - CAM_H/2))
        else:
            lost += 1
        cmd = ctrl.act(d, env.proprio()) if ctrl else expert_action(env)
        env.step(cmd)
        if i % 40 == 0:
            print(f"  t={i*0.02:.2f} det=({d.cx:.0f},{d.cy:.0f}) found={d.found} "
                  f"gt=({gu:.0f},{gv:.0f}) gt_err={gt_err[-1]:.1f}")
    env.close()
    de, ge = np.array(det_err), np.array(gt_err)
    print(f"[{mode} seed={seed}] DET mean={de.mean():.1f} p95={np.percentile(de,95):.1f} "
          f"lost={lost} | GT mean={ge.mean():.1f} p95={np.percentile(ge,95):.1f}")

if __name__ == "__main__":
    for sd in (201, 202, 203):
        run("expert", seed=sd)
    for sd in (301, 302):
        run("pd", seed=sd)