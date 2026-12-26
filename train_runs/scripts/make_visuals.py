"""One-off visualization probe (outside the repo): training curves + student closed-loop
rollout (clean & DR) + a desktop dashboard.html. Reads whatever reports/checkpoints exist.
Run: .venv-sim python train_runs/scripts/make_visuals.py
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

import torch  # noqa: E402
import mujoco  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from phys_models import PhysVisionStudent  # noqa: E402
from phys_rl_env import SinglePhysLane, PROPRIO_DIM, ACTION_DIM, CAM_W, CAM_H  # noqa: E402
from phys_scenes import get_phys_scene  # noqa: E402
from phys_visual_dr import VisualDR, VisualDRConfig  # noqa: E402
from wt_encoder import AppearanceEncoder, crop_resize  # noqa: E402

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def plot_curves():
    t = load_json(RUNS / "teacher_s1" / "teacher_report.json")
    s = load_json(RUNS / "student_s1" / "student_report.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    if t and t.get("train_history"):
        h = t["train_history"]
        axes[0].plot([x["iter"] for x in h], [x["mean_step_reward"] for x in h], "-o", ms=3, color="#2b7bba")
        axes[0].set_title("Teacher PPO: mean step reward")
        axes[0].set_xlabel("iteration")
        axes[0].set_ylabel("reward")
        axes[0].grid(alpha=0.3)
        ev = t.get("eval_best", {})
        axes[0].text(0.02, 0.97, f"eval err_mean={ev.get('err_mean_deg','?')}deg  prog={ev.get('progress_mean_m','?')}m",
                     transform=axes[0].transAxes, va="top", fontsize=8)
    else:
        axes[0].text(0.5, 0.5, "teacher report pending", ha="center", va="center")
    if s and s.get("rounds"):
        r = s["rounds"]
        axes[1].plot([x["round"] for x in r], [x["mse"] for x in r], "-o", ms=4, color="#d1495b")
        axes[1].set_title("Student DAgger: action MSE")
        axes[1].set_xlabel("round")
        axes[1].set_ylabel("MSE")
        axes[1].grid(alpha=0.3)
        ev = s.get("eval", {})
        axes[1].text(0.02, 0.97, f"eval err_mean={ev.get('err_mean_deg','?')}deg  prog={ev.get('progress_mean_m','?')}m",
                     transform=axes[1].transAxes, va="top", fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "student report pending", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(PRE / "training_curves.png", dpi=130)
    plt.close(fig)
    print("SAVED training_curves.png")


def enroll(lane, encoder):
    img = lane.render_rgb()
    crop = crop_resize(img, CAM_W * 0.5, CAM_H * 0.5, 24.0)
    x = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0).to(DEV, dtype=torch.float32) / 255.0
    with torch.no_grad():
        return encoder(x)[0].cpu().numpy().astype(np.float32)


def rollout(tag, use_dr, steps=160):
    ck = RUNS / "student_s1" / "student_best.pt"
    enc_p = Path(r"D:\robomaster project\exports\robomaster_world_track\appearance_encoder\encoder.pt")
    if not ck.exists():
        print("skip rollout: no student_best.pt")
        return None
    sc = torch.load(ck, map_location=DEV, weights_only=False)
    student = PhysVisionStudent(proto_dim=sc["proto_dim"], proprio_dim=PROPRIO_DIM, act_dim=ACTION_DIM).to(DEV)
    student.load_state_dict(sc["state_dict"])
    student.eval()
    ec = torch.load(enc_p, map_location=DEV, weights_only=False)
    encoder = AppearanceEncoder(emb_dim=int(ec.get("emb_dim", 32))).to(DEV)
    encoder.load_state_dict(ec["state_dict"])
    encoder.eval()

    lane = SinglePhysLane(get_phys_scene(1), seed=5, render_camera=True)
    lane.reset()
    proto = enroll(lane, encoder)
    dr = VisualDR(VisualDRConfig(enable=True), seed=21) if use_dr else None
    p = dr.sample_episode() if dr else None
    ov_r = mujoco.Renderer(lane.model, height=360, width=480)
    frames = []
    prog = 0.0
    for k in range(steps):
        rgb = dr.render(lane, p) if dr else lane.render_rgb()
        prop = lane.proprio_obs()
        with torch.no_grad():
            act = student(
                torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(DEV, dtype=torch.float32) / 255.0,
                torch.from_numpy(proto).unsqueeze(0).to(DEV),
                torch.from_numpy(prop).unsqueeze(0).to(DEV),
            ).cpu().numpy()[0]
        _, _, done, inf = lane.step(act)
        prog = max(prog, inf["progress_m"])
        st = lane.driver.body_state(lane.data)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [st["x"], st["y"], 0.12]
        cam.distance = 2.2
        cam.elevation = -26.0
        cam.azimuth = 115.0
        ov_r.update_scene(lane.data, camera=cam)
        ov = ov_r.render().copy()
        if dr:
            ov = dr.add_sky(ov, p)
            ov = dr.apply_photometric(ov, p)
        ob_big = np.asarray(Image.fromarray(rgb).resize((480, 270), Image.NEAREST))
        combo = np.concatenate([ov, ob_big], axis=0)  # 630x480
        frames.append(combo)
        if done:
            lane.reset()
            proto = enroll(lane, encoder)
            if dr:
                p = dr.sample_episode()
    ov_r.close()
    lane.close()
    gif = PRE / f"student_rollout_{tag}.gif"
    imageio.mimsave(gif, frames, duration=0.05, loop=0)
    mp4 = PRE / f"student_rollout_{tag}.mp4"
    imageio.mimsave(mp4, frames, fps=20, macro_block_size=1)
    idx = np.linspace(0, len(frames) - 1, 6).astype(int)
    row = np.concatenate([frames[i] for i in idx], axis=1)
    Image.fromarray(row).save(PRE / f"student_rollout_{tag}_strip.png")
    print(f"SAVED student_rollout_{tag}.gif/.mp4/_strip.png  progress={prog:.2f}m")
    return prog


def dashboard():
    t = load_json(RUNS / "teacher_s1" / "teacher_report.json") or {}
    s = load_json(RUNS / "student_s1" / "student_report.json") or {}
    te = t.get("eval_best", {})
    se = s.get("eval", {})

    def tbl(d, keys):
        rows = "".join(f"<tr><td>{k}</td><td>{d.get(k,'—')}</td></tr>" for k in keys)
        return f"<table>{rows}</table>"

    html = ["<!doctype html><html lang=zh><head><meta charset=utf-8>",
            "<title>S1 v5 训练可视化</title><style>",
            "body{font-family:system-ui,'Microsoft YaHei',sans-serif;background:#14161a;color:#e8e8e8;margin:24px}",
            "h1{color:#7fc4ff}h2{color:#9fd08a;border-bottom:1px solid #333;padding-bottom:4px}",
            "img,video{max-width:100%;border:1px solid #333;border-radius:6px;background:#000}",
            "table{border-collapse:collapse;margin:8px 0}td{border:1px solid #444;padding:4px 10px}",
            ".grid{display:flex;gap:16px;flex-wrap:wrap}.card{flex:1;min-width:320px}",
            "</style></head><body>",
            "<h1>RoboMaster S1 v5 · 真物理训练可视化</h1>",
            "<p>教师=特权PPO专家；学生=视觉DAgger（可部署）。DR=视觉/传感器域随机化，缩小sim2real差距。</p>",
            "<h2>训练曲线</h2><img src='preview/training_curves.png'>",
            "<div class=grid><div class=card><h2>教师评估</h2>" + tbl(te, ["progress_mean_m", "err_mean_deg", "err_p95_deg", "tip_events", "wall_hit_steps"]) + "</div>",
            "<div class=card><h2>学生评估</h2>" + tbl(se, ["progress_mean_m", "err_mean_deg", "err_p95_deg", "worst_env_err_deg", "tip_events", "wall_hit_steps"]) + "</div></div>",
            "<h2>学生闭环测试（左:第三人称 右:车载）</h2>",
            "<div class=grid><div class=card><h3>干净</h3><img src='preview/student_rollout_clean.gif'></div>",
            "<div class=card><h3>域随机化 DR</h3><img src='preview/student_rollout_dr.gif'></div></div>",
            "<h2>视觉域随机化 BEFORE/AFTER</h2><img src='preview/dr_compare_onboard.png'><br><img src='preview/dr_compare_overview.png'>",
            "<h2>7 个物理场景</h2><img src='preview/montage_overviews.png'>",
            "</body></html>"]
    (RUNS / "dashboard.html").write_text("\n".join(html), encoding="utf-8")
    print("SAVED dashboard.html")


if __name__ == "__main__":
    plot_curves()
    rollout("clean", False)
    rollout("dr", True)
    dashboard()
    print("DONE visuals")