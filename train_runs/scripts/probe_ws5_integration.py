"""One-off probe (outside repo): WS5 safety layer integrated over the privileged teacher.
Compares track-running WITH vs WITHOUT the monocular avoidance layer (wall hits / progress).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
for p in (str(REPO / "tools" / "robomaster" / "world_track_phys"), str(REPO),
          str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phys_rl_env import PhysTrackVecEnv, TEACHER_OBS_DIM, ACTION_DIM  # noqa: E402
from phys_models import PhysTeacherActorCritic  # noqa: E402
from chassis_vision import ChassisVision  # noqa: E402

CKPT = Path(r"D:\robomaster project\train_runs\teacher_s1\teacher_best.pt")
dev = torch.device("cpu")
ac = PhysTeacherActorCritic(TEACHER_OBS_DIM, ACTION_DIM).to(dev)
ac.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=False)["state_dict"])
ac.eval()


def run(use_cv: bool, steps: int = 150, n: int = 6) -> dict:
    env = PhysTrackVecEnv(scene_id=1, num_envs=n, seed=7, render_camera=use_cv)
    cv = ChassisVision() if use_cv else None
    obs = env.reset()
    prog = np.zeros(n)
    wall = 0
    tips = 0
    errs = []
    with torch.no_grad():
        for _ in range(steps):
            act = ac.act_deterministic(torch.from_numpy(obs).to(dev)).cpu().numpy()
            if cv is not None:
                for i in range(n):
                    act[i] = cv.corrective(env.lanes[i].render_rgb(), act[i])
            obs, _, _, infos = env.step(act)
            for i, inf in enumerate(infos):
                prog[i] = max(prog[i], inf["progress_m"])
                errs.append(inf["comp_err_deg"])
                wall += int(inf["hit_wall"])
                tips += int(inf["tipped"])
    env.close()
    return {"progress_mean_m": round(float(prog.mean()), 3),
            "err_mean_deg": round(float(np.mean(errs)), 2),
            "wall_hit_steps": wall, "tip_events": tips}


report = {"without_safety": run(False), "with_safety": run(True)}
(Path(r"D:\robomaster project\train_runs") / "ws5_integration_report.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report))