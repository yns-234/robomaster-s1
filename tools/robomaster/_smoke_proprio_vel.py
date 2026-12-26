import os, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
os.chdir(str(REPO)); sys.path.insert(0, str(REPO))
import torch
import tools.robomaster.train_gimbal_track_distill as T
from tools.robomaster.vision_models import VisionActor, load_student_checkpoint, student_checkpoint_dict

dev = "cuda:0"
env = T._make_env(2, 224, 126, dev, play=True, episode_length_s=None)
w = T._wrap(env)
obs, _ = w.reset()
p = T._proprio(obs)
print("proprio shape", tuple(p.shape), "min", p.min().item(), "max", p.max().item())
print("first rows", p[:2].tolist())
# step a couple of times with teacher to see velocity range
teacher = T.load_teacher(r"logs\robomaster_s1\robomaster.gimbal_track\teacher_best.pt", dev)
vmax = 0.0
for _ in range(30):
    with torch.inference_mode():
        ta = T.teacher_forward(teacher, obs["teacher"])
    obs, _, _, _ = w.step(ta)
    pp = T._proprio(obs)
    vmax = max(vmax, pp[:, 2:].abs().max().item())
print("vel channel max|val| over 30 steps", round(vmax, 3))
# new model proprio_dim=4
st = VisionActor(126, 224, 2, proprio_dim=4, residual_proprio=True, spatial_softmax=True).to(dev)
with torch.inference_mode():
    out = st(obs["actor"], T._proprio(obs))
print("new model out", tuple(out.shape), "kp", st.last_keypoint.tolist())
w.close(); env.close()

# old ckpt still loads and evaluates with clipped proprio
old = load_student_checkpoint("exports/robomaster_gimbal_track/distill_v4_ss_round2/student_best.pt", device=dev)
print("old proprio_dim", old.proprio_dim)
class A: image_width = 224; image_height = 126; eval_episodes = 2
t0 = time.time()
ev = T.run_eval(old, A(), dev, n_episodes=2)
print("old ckpt eval(2): comp=%.3f in_view=%.3f gate3=%.3f (%.0fs)" % (ev["mean_composite_deg"], ev["in_view_ratio"], ev["gate_3deg_ratio"], time.time() - t0))