from __future__ import annotations
import sys, math
from pathlib import Path
import numpy as np, cv2
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT = REPO / "tools" / "robomaster" / "world_track_phys"
sys.path.insert(0, str(WT)); sys.path.insert(0, str(REPO))
from gimbal_model import CAM_H, CAM_W, GimbalTrackEnv
from gimbal_vision import ShapeDetector

env = GimbalTrackEnv(seed=6, render=True, dr=True)
info = env.reset(seed=201, traj="sweep", speed=1.25)
print("episode:", {k: info[k] for k in ("shape","tau_m","kv","cmd_lag")})
print("target_rgb(clean):", env.target_rgb)
print("hint_rgb(enrolled):", env.hint_rgb)
rgb = env.render()
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
gu, gv, vis = env.gt_pixel()
print(f"gt=({gu:.0f},{gv:.0f}) vis={vis}")
# sample a patch around gt
u, v = int(gu), int(gv)
patch = hsv[v-6:v+6, u-6:u+6]
print("target patch HSV mean:", patch.reshape(-1,3).mean(0), "S range:", patch[...,1].min(), patch[...,1].max())
# hint hsv
hx = np.clip(np.asarray(env.hint_rgb)*255,0,255).astype(np.uint8).reshape(1,1,3)
print("hint HSV:", cv2.cvtColor(hx, cv2.COLOR_RGB2HSV)[0,0])
# how many pixels pass various S thresholds
for st in (40,60,80,100):
    mask = ((hsv[...,1]>st)&(hsv[...,2]>45)).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    cs,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [(float(cv2.contourArea(c)), cv2.boundingRect(c)) for c in cs if cv2.contourArea(c)>30]
    print(f"S>{st}: {len(big)} blobs>30px ->", big[:6])
det = ShapeDetector()
det.set_hint(env.hint_rgb)
d = det.detect(rgb, prev_center=(CAM_W/2, CAM_H/2))
print("detect:", d.found, d.cx, d.cy, d.confidence, d.shape_class)
env.close()