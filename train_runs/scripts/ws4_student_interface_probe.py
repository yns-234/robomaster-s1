"""WS4 student-trainable interface probe (outside repo, additive).

Verifies the new SceneV2Lane.proprio_obs (12-dim, mirrors SinglePhysLane), the
motor/camera config wiring, and SceneV2VecEnv (interface == PhysTrackVecEnv).
Run with the .venv-sim python; writes train_runs/ws4_student_probe.json.
"""
import json
import sys
from pathlib import Path

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WTP = REPO / "tools" / "robomaster" / "world_track_phys"
for p in (str(WTP), str(REPO), str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from phys_scenes_v2 import (  # noqa: E402
    PROPRIO_DIM, TEACHER_OBS_DIM, ACTION_DIM, SceneV2Lane, SceneV2VecEnv,
    MotorConfig, CameraConfig, get_scene_v2,
)

OUT = Path(r"D:\robomaster project\train_runs")
motor = MotorConfig(enable=True)
camera = CameraConfig(enable=True)
results = {"mujoco_propio_dim_const": PROPRIO_DIM, "lanes": [], "vecenv": {}, "clean_default": {}}
all_ok = True

for sid in range(1, 8):
    lane = SceneV2Lane(get_scene_v2(sid), seed=5, render_camera=True,
                       motor=motor, camera=camera)
    o = lane.reset()
    prop = lane.proprio_obs()
    finite = True
    for _ in range(30):
        o, r, d, info = lane.step(np.array([0.4, 0.0, 0.0, 0.0, 0.1], np.float32))
        p = lane.proprio_obs()
        finite = finite and bool(np.all(np.isfinite(o))) and bool(np.all(np.isfinite(p)))
        if d:
            lane.reset()
    rgb = lane.render_rgb()
    rec = {
        "sid": sid,
        "teacher_dim": int(o.shape[0]),
        "proprio_dim": int(prop.shape[0]),
        "proprio_finite": bool(np.all(np.isfinite(prop))),
        "drive_finite_30": finite,
        "motor_model_wired": lane.driver.motor_model is not None,
        "camera_model_wired": lane.camera_model is not None,
        "render_shape": list(rgb.shape),
        "proprio_sample": [round(float(v), 4) for v in prop],
    }
    ok = (rec["proprio_dim"] == 12 and rec["teacher_dim"] == TEACHER_OBS_DIM
          and rec["proprio_finite"] and finite and rec["motor_model_wired"]
          and rec["camera_model_wired"] and rec["render_shape"] == [72, 128, 3])
    rec["ok"] = ok
    all_ok = all_ok and ok
    results["lanes"].append(rec)
    lane.close()
    print(f"sid{sid}: proprio={rec['proprio_dim']} teacher={rec['teacher_dim']} "
          f"finite={finite} motor={rec['motor_model_wired']} cam={rec['camera_model_wired']} "
          f"rgb={rec['render_shape']} ok={ok}")

# Clean default (no motor/camera) must stay ideal: motor_model/camera_model None.
clean = SceneV2Lane(get_scene_v2(1), seed=1, render_camera=False)
results["clean_default"] = {
    "motor_model_none": clean.driver.motor_model is None,
    "camera_model_none": clean.camera_model is None,
    "proprio_dim": int(clean.proprio_obs().shape[0]),
}
clean.close()
print("clean_default:", results["clean_default"])

# VecEnv interface parity with PhysTrackVecEnv.
vec = SceneV2VecEnv(scene_id=7, num_envs=4, seed=2026, render_camera=False,
                    motor=motor, camera=camera)
obs0 = vec.reset()
prop0 = vec.proprio_obs()
acts = np.tile(np.array([0.4, 0.0, 0.0, 0.0, 0.1], np.float32), (4, 1))
obs, rews, dones, infos = vec.step(acts)
vrec = {
    "num_envs": vec.num_envs,
    "reset_shape": list(obs0.shape),
    "proprio_shape": list(prop0.shape),
    "step_obs_shape": list(obs.shape),
    "rews_shape": list(rews.shape),
    "dones_shape": list(dones.shape),
    "infos_len": len(infos),
    "action_dim": vec.action_dim,
    "finite": bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(prop0))
                   and np.all(np.isfinite(rews))),
}
vrec["ok"] = (vrec["reset_shape"] == [4, 23] and vrec["proprio_shape"] == [4, 12]
              and vrec["step_obs_shape"] == [4, 23] and vrec["rews_shape"] == [4]
              and vrec["dones_shape"] == [4] and vrec["infos_len"] == 4 and vrec["finite"])
all_ok = all_ok and vrec["ok"]
results["vecenv"] = vrec
vec.close()
print("vecenv:", vrec)

results["ALL_OK"] = bool(all_ok)
(OUT / "ws4_student_probe.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("ALL_OK =", all_ok)
print("WROTE", OUT / "ws4_student_probe.json")