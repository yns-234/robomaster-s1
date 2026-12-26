"""Diagnose the stuck lane in student v3 closed-loop eval (visible window).

Reproduces the eval conditions of train_distill (scene 5, 12 envs, seed 2026,
full DR) and logs per-lane progress / position / friction / contacts so the
hard-case finetune can target the real failure mode. Additive probe, repo-external.
"""
from __future__ import annotations

import json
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

import train_phys_rl as T  # noqa: E402
from phys_models import PhysVisionStudent  # noqa: E402
from phys_rl_env import PROPRIO_DIM, ACTION_DIM, CAM_H, CAM_W  # noqa: E402
from phys_scenes_v2 import SceneV2VecEnv  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from camera_model import CameraConfig  # noqa: E402
from phys_visual_dr import VisualDR, VisualDRConfig, SensorDR, SensorDRConfig  # noqa: E402
from wt_encoder import AppearanceEncoder, crop_resize  # noqa: E402
import train_visible as V  # noqa: E402

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
enc_ck = torch.load(r"D:\robomaster project\exports\robomaster_world_track"
                    r"\appearance_encoder\encoder.pt", map_location=dev, weights_only=False)
encoder = AppearanceEncoder(emb_dim=int(enc_ck.get("emb_dim", 32))).to(dev)
encoder.load_state_dict(enc_ck["state_dict"])
encoder.eval()
stu_ck = torch.load(TRAIN / "student_v3_complex" / "student_s1" / "student_best.pt",
                    map_location=dev, weights_only=False)
student = PhysVisionStudent(proto_dim=encoder.emb_dim, proprio_dim=PROPRIO_DIM,
                            act_dim=ACTION_DIM).to(dev)
student.load_state_dict(stu_ck["state_dict"])
student.eval()

env = SceneV2VecEnv(scene_id=5, num_envs=12, seed=2026, render_camera=True,
                    motor=MotorConfig(enable=True), camera=CameraConfig(enable=True))
V._attach(env, 1)
vdr = VisualDR(VisualDRConfig(enable=True), seed=2026 + 7)
sdrs = [SensorDR(SensorDRConfig(enable=True), seed=2026 + 100 + i) for i in range(12)]
ep = [vdr.sample_episode() for _ in env.lanes]


def render_ln(i):
    return vdr.render(env.lanes[i], ep[i])


def prop_ln(i):
    return sdrs[i].apply(env.lanes[i].proprio_obs())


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

prog = np.zeros(12)
hits = np.zeros(12, dtype=int)
with torch.no_grad():
    for _ in range(180):
        imgs = np.stack([render_ln(i).transpose(2, 0, 1) for i in range(12)])
        props = np.stack([prop_ln(i) for i in range(12)])
        p_arr = np.stack(protos)
        act = student(torch.from_numpy(imgs).to(dev, dtype=torch.float32) / 255.0,
                      torch.from_numpy(p_arr).to(dev),
                      torch.from_numpy(props).to(dev)).cpu().numpy()
        obs, _, dones, infos = env.step(act)
        for i, inf in enumerate(infos):
            prog[i] = max(prog[i], inf["progress_m"])
            hits[i] += int(inf["hit_wall"])
            if dones[i]:
                ep[i] = vdr.sample_episode()
                sdrs[i].reset_episode()

lanes = []
for i, ln in enumerate(env.lanes):
    st = ln.driver.body_state(ln.data)
    s_now, d_now = ln.track.project(st["x"], st["y"])
    lanes.append({
        "lane": i, "progress_m": round(float(prog[i]), 3),
        "x": round(float(st["x"]), 3), "y": round(float(st["y"]), 3),
        "track_s": round(float(s_now), 3), "lateral_dev": round(float(d_now), 3),
        "mu": round(float(ln.last_mu), 3), "wall_hit_steps": int(hits[i]),
        "roll_deg": round(float(np.degrees(st["roll"])), 2),
        "pitch_deg": round(float(np.degrees(st["pitch"])), 2),
    })
env.close()
report = {"scene": 5, "seed": 2026, "steps": 180, "lanes": lanes,
          "stuck_lanes": [l["lane"] for l in lanes if l["progress_m"] < 0.5]}
(TRAIN / "diag_stuck_lane.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))