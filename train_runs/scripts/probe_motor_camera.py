"""One-off probe (outside repo): validate WS1 motor dynamics + WS3 camera model.
Compares clean vs motorized drive (step response + closed-loop speed lag) and clean vs
distorted/latency camera. Writes train_runs/motor_camera_report.json + preview PNGs.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
RUNS = Path(r"D:\robomaster project\train_runs")
PRE = RUNS / "preview"
PRE.mkdir(parents=True, exist_ok=True)
for p in (str(REPO / "tools" / "robomaster" / "world_track_phys"), str(REPO),
          str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from phys_rl_env import SinglePhysLane  # noqa: E402
from phys_scenes import get_phys_scene  # noqa: E402
from motor_model import MotorModel, MotorConfig  # noqa: E402
from camera_model import CameraConfig  # noqa: E402

# 1) Motor step response (no jitter for a clean trace).
mm = MotorModel(MotorConfig(enable=True, jitter=False), seed=0)
trace = mm.step_response(12.0, 250)
t = np.arange(len(trace)) * 0.002
rise = float(t[np.argmax(trace >= 0.9 * trace[-1])]) if trace[-1] > 0 else 0.0
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(t, trace, label="actual wheel speed")
ax.axhline(12.0, color="r", ls="--", label="command 12 rad/s")
ax.set_xlabel("s")
ax.set_ylabel("rad/s")
ax.set_title(f"Motor step response (tau=0.05s, rise90={rise:.3f}s, ss={trace[-1]:.2f})")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(PRE / "motor_step_response.png", dpi=120)
plt.close(fig)

# 2) Closed-loop speed lag: clean vs motorized, same command.
def run(motor, camera):
    ln = SinglePhysLane(get_phys_scene(1), seed=1, render_camera=True, motor=motor, camera=camera)
    ln.reset()
    vbx = []
    rgb = None
    for k in range(60):
        _, _, _, inf = ln.step(np.array([0.6, 0, 0, 0, 0], dtype=np.float32))
        vbx.append(inf["vbx"])
        if k == 59:
            rgb = ln.render_rgb()
    ln.close()
    return float(np.mean(vbx[-20:])), rgb

v_clean, rgb_clean = run(None, None)
v_motor, rgb_motor = run(MotorConfig(enable=True), CameraConfig(enable=True))

combo = np.concatenate([rgb_clean, rgb_motor], axis=1)
Image.fromarray(combo).save(PRE / "camera_clean_vs_real.png")

report = {
    "motor_step_rise90_s": round(rise, 4),
    "motor_step_steady_rad_s": round(float(trace[-1]), 3),
    "closedloop_vbx_clean": round(v_clean, 4),
    "closedloop_vbx_motor": round(v_motor, 4),
    "speed_lag_frac": round(1.0 - v_motor / max(v_clean, 1e-6), 4),
    "note": "params are estimates pending official DJI S1 data",
}
(RUNS / "motor_camera_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report))
print("SAVED motor_step_response.png / camera_clean_vs_real.png")