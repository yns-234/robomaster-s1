"""One-off trainability smoke probe (outside tests/). Verifies the full chain:
MuJoCo + PyTorch/CUDA + real-physics env step + PPO model forward + offscreen render.
Run with the sim venv python from the repo root. Prints a JSON-ish summary.
"""
from __future__ import annotations
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (str(HERE), str(REPO), str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

out = {"python": sys.version.split()[0]}
try:
    import mujoco
    import numpy as np
    import torch
    out["mujoco"] = mujoco.__version__
    out["torch"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
        out["vram_mib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**2)
except Exception as e:
    out["import_error"] = repr(e)
    print(json.dumps(out, indent=2))
    sys.exit(1)

try:
    from phys_rl_env import SinglePhysLane, PhysTrackVecEnv, TEACHER_OBS_DIM, ACTION_DIM
    from phys_scenes import get_phys_scene
    from phys_models import PhysTeacherActorCritic

    # Both env classes are imported to prove the module is importable; the vec
    # env is not stepped here, so the reference is otherwise unused.
    out["vec_env_class"] = PhysTrackVecEnv.__name__

    lane = SinglePhysLane(get_phys_scene(1), seed=0, render_camera=False)
    obs = lane.reset()
    out["teacher_obs_dim"] = int(obs.shape[0])
    rewards = []
    for i in range(8):
        a = np.random.uniform(-1, 1, ACTION_DIM).astype(np.float32)
        o, r, d, info = lane.step(a)
        rewards.append(round(float(r), 3))
    out["step_rewards_8"] = rewards
    out["last_info"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ac = PhysTeacherActorCritic(TEACHER_OBS_DIM, ACTION_DIM).to(dev)
    ot = torch.from_numpy(obs).unsqueeze(0).to(dev)
    act, lp, ent, val = ac.get_action_and_value(ot)
    out["ppo_forward_ok"] = True
    out["action_shape"] = list(act.shape)
    out["device_used"] = str(dev)
    lane.close()
except Exception as e:
    out["env_error"] = repr(e)
    out["env_trace"] = traceback.format_exc()[-1500:]

# Offscreen render probe (separate; a failure here does not negate trainability).
try:
    lane_r = SinglePhysLane(get_phys_scene(1), seed=0, render_camera=True)
    lane_r.reset()
    img = lane_r.render_rgb()
    out["render_ok"] = True
    out["rgb_shape"] = list(img.shape)
    out["rgb_dtype"] = str(img.dtype)
    out["rgb_mean"] = round(float(img.mean()), 1)
    try:
        from PIL import Image
        tmp = Path(__file__).resolve().parent / "_smoke_rgb.png"
        Image.fromarray(img).save(tmp)
        out["rgb_saved"] = str(tmp)
    except Exception as e:
        out["png_save_note"] = repr(e)
    lane_r.close()
except Exception as e:
    out["render_ok"] = False
    out["render_error"] = repr(e)

print(json.dumps(out, indent=2))
