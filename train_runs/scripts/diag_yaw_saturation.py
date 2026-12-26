"""Diagnose long-horizon heading error growth: is gimbal yaw saturating?

Runs 300 steps on s5 with the v5 student (visible window) and logs per-step
comp_err, gimbal yaw, and target bearing to test the yaw-limit saturation
hypothesis (sim GYAW_LIM=160 deg vs official S1 +/-250 deg).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

TRAIN = Path(r"D:\robomaster project\train_runs")
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT = REPO / "tools" / "robomaster" / "world_track_phys"
for p in (str(WT), str(REPO), str(REPO / "tools" / "robomaster" / "world_track"),
          str(TRAIN / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phys_models import PhysVisionStudent  # noqa: E402
from phys_rl_env import PROPRIO_DIM, ACTION_DIM, CAM_H, CAM_W  # noqa: E402
from phys_scenes_v2 import SceneV2VecEnv  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from camera_model import CameraConfig  # noqa: E402
from phys_visual_dr import VisualDR, VisualDRConfig, SensorDR, SensorDRConfig  # noqa: E402
from wt_encoder import AppearanceEncoder, crop_resize  # noqa: E402
import train_visible as V  # noqa: E402
import gimbal_model as GM  # noqa: E402

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
enc_ck = torch.load(r"D:\robomaster project\exports\robomaster_world_track"
                    r"\appearance_encoder\encoder.pt", map_location=dev, weights_only=False)
encoder = AppearanceEncoder(emb_dim=int(enc_ck.get("emb_dim", 32))).to(dev)
encoder.load_state_dict(enc_ck["state_dict"])
encoder.eval()
stu_ck = torch.load(TRAIN / "student_v5_focus" / "student_best.pt",
                    map_location=dev, weights_only=False)
student = PhysVisionStudent(proto_dim=encoder.emb_dim, proprio_dim=PROPRIO_DIM,
                            act_dim=ACTION_DIM).to(dev)
student.load_state_dict(stu_ck["state_dict"])
student.eval()

env = SceneV2VecEnv(scene_id=5, num_envs=4, seed=2026, render_camera=True,
                    motor=MotorConfig(enable=True), camera=CameraConfig(enable=True))
V._attach(env, 1)
vdr = VisualDR(VisualDRConfig(enable=True), seed=2033)
sdrs = [SensorDR(SensorDRConfig(enable=True), seed=2126 + i) for i in range(4)]
ep = [vdr.sample_episode() for _ in env.lanes]
obs = env.reset()
for ln in env.lanes:
    ln.model.light_diffuse[:] = 0.9
    ln.model.light_ambient[:] = 0.12
    ln.model.light_dir[:] = [0.0, 0.0, -1.0]
protos = []
for ln in env.lanes:
    img = ln.render_rgb()
    crop = crop_resize(img, CAM_W * 0.5, CAM_H * 0.5, 24.0)
    x = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0).to(dev, dtype=torch.float32) / 255.0
    with torch.no_grad():
        protos.append(encoder(x)[0].cpu().numpy().astype(np.float32))

rows = []
with torch.no_grad():
    for k in range(300):
        imgs = np.stack([vdr.render(env.lanes[i], ep[i]).transpose(2, 0, 1) for i in range(4)])
        props = np.stack([sdrs[i].apply(env.lanes[i].proprio_obs()) for i in range(4)])
        act = student(torch.from_numpy(imgs).to(dev, dtype=torch.float32) / 255.0,
                      torch.from_numpy(np.stack(protos)).to(dev),
                      torch.from_numpy(props).to(dev)).cpu().numpy()
        obs, _, dones, infos = env.step(act)
        for i, inf in enumerate(infos):
            ln = env.lanes[i]
            gyaw = float(ln.data.qpos[ln.gyaw_qadr])
            rows.append({"step": k, "lane": i,
                         "err_deg": round(inf["comp_err_deg"], 2),
                         "gyaw_deg": round(math.degrees(gyaw), 1),
                         "prog": round(inf["progress_m"], 3)})
            if dones[i]:
                ep[i] = vdr.sample_episode()
                sdrs[i].reset_episode()
env.close()

lim = math.degrees(GM.YAW_LIM)
sat = [r for r in rows if abs(r["gyaw_deg"]) > 0.95 * lim]
hi_err = [r for r in rows if r["err_deg"] > 45]
hi_err_sat = [r for r in hi_err if abs(r["gyaw_deg"]) > 0.95 * lim]
report = {"gyaw_lim_deg": lim, "steps": 300, "lanes": 4,
          "sat_frac": round(len(sat) / len(rows), 3),
          "hi_err_frac": round(len(hi_err) / len(rows), 3),
          "hi_err_and_sat_frac": round(len(hi_err_sat) / max(1, len(hi_err)), 3),
          "err_first120": round(float(np.mean([r["err_deg"] for r in rows if r["step"] < 120])), 2),
          "err_last180": round(float(np.mean([r["err_deg"] for r in rows if r["step"] >= 120])), 2)}
(TRAIN / "diag_yaw_saturation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))