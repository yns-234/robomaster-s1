#!/usr/bin/env python3
"""Build the Batch 4b vision-distillation summary image (vision_eval_summary.png).

Panels: (a) S1 front-camera observations (the student's only input),
(b) BC distillation loss, (c) canonical trajectory of camera-only student,
(d) evaluation scorecard (64 random layouts success/collision/oob/timeout).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_DIR = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_vision_4b'))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()
    d = args.dir
    ev = json.loads((d / "eval_vision.json").read_text(encoding="utf-8"))
    dr = json.loads((d / "distill" / "distill_report.json").read_text(encoding="utf-8"))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)
    fig.suptitle(
        "RoboMaster S1 · Batch 4b 摄像头视觉避障（教师 model_799 → CNN 学生 179,715 参数，仅相机输入）",
        fontsize=16, fontweight="bold",
    )

    # (a) camera samples
    ax = axes[0, 0]
    cam_p = d / "camera_samples.png"
    if cam_p.exists():
        ax.imshow(plt.imread(str(cam_p)))
    ax.set_title("(a) S1 前视相机观测 96×54（学生策略的唯一输入）", fontsize=12)
    ax.axis("off")

    # (b) loss curve
    ax = axes[0, 1]
    its = dr.get("iterations", [])
    it = [r["iter"] for r in its]
    loss = [r["loss"] for r in its]
    ax.plot(it, loss, color="#805ad5", lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("蒸馏迭代 (iteration)")
    ax.set_ylabel("行为克隆 MSE loss（对数）")
    ax.set_title("(b) 教师→学生 BC 蒸馏损失（150 轮，32 并行环境，20k 缓冲）", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    cfg = dr.get("config", {})
    ax.text(
        0.97, 0.95,
        f"loss {loss[0]:.2f} → {loss[-1]:.3f}\n"
        f"图像 {cfg.get('image_width')}×{cfg.get('image_height')}\n"
        f"batch {cfg.get('batch_size')}  lr {cfg.get('lr')}",
        transform=ax.transAxes, ha="right", va="top", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f3e8ff", edgecolor="#805ad5"),
    )

    # (c) canonical trajectory
    ax = axes[1, 0]
    ax.set_aspect("equal")
    goal_x = ev["goal_x"]
    half_w = ev["corridor"]["half_width_center"]
    wall_y = ev["corridor"]["visual_wall_inner_y"]
    robot_r = ev["robot_radius"]
    ax.add_patch(Rectangle((-0.35, -wall_y), goal_x + 0.8, 2 * wall_y,
                           facecolor="#f7fafc", edgecolor="none", zorder=0))
    ax.plot([-0.35, goal_x + 0.45], [wall_y, wall_y], color="#a0aec0", lw=4)
    ax.plot([-0.35, goal_x + 0.45], [-wall_y, -wall_y], color="#a0aec0", lw=4)
    ax.axvline(goal_x, color="#2f855a", lw=3, label="终点线")
    colors = ["#dd6b20", "#2b6cb0", "#2f855a", "#c53030", "#b7791f"]
    for i, ob in enumerate(ev["obstacles"]):
        r = ob["collision_radius"]
        cx, cy = ob["pos"][0], ob["pos"][1]
        ax.add_patch(Circle((cx, cy), r, facecolor=colors[i % 5], edgecolor="k", alpha=0.75, lw=1))
        ax.add_patch(Circle((cx, cy), robot_r + r, facecolor="none", edgecolor=colors[i % 5], ls=":", lw=1))
    traj = np.asarray(ev["canonical"]["trajectory_xy"], dtype=float)
    ax.plot(traj[:, 0], traj[:, 1], color="#1a202c", lw=2.4, label="视觉学生轨迹")
    ax.plot(traj[0, 0], traj[0, 1], "o", color="#38a169", ms=8, label="起点")
    ax.plot(traj[-1, 0], traj[-1, 1], "X", color="#c53030", ms=10, label="终点")
    ax.set_xlim(-0.5, goal_x + 0.6)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("x 前进方向 (m)")
    ax.set_ylabel("y 横向 (m)")
    ax.grid(alpha=0.25)
    ax.set_title("(c) 标准布局：仅凭 96×54 相机图像蛇形到终点", fontsize=12)
    ax.legend(loc="lower center", fontsize=8, ncol=3, framealpha=0.9)

    # (d) scorecard
    ax = axes[1, 1]
    cs = ev["canonical"]
    rs = ev["random_layouts"]
    labels = ["成功率", "碰撞率", "出界率", "超时率"]
    vals = [
        rs["success_rate"] * 100,
        rs["collision_rate"] * 100,
        rs["out_of_bounds_rate"] * 100,
        rs["timeout_rate"] * 100,
    ]
    bars = ax.bar(labels, vals, color=["#2f855a", "#c53030", "#b7791f", "#718096"], width=0.55)
    ax.set_ylim(0, 115)
    ax.set_ylabel("占比 (%)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold")
    ax.set_title(f"(d) 随机布局评估（{rs['num_episodes']} 局，确定性策略）", fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    txt = (
        f"标准布局：{'成功' if cs['success'] else cs['outcome']}  "
        f"{cs['duration_s']:.2f} s / {cs['steps']} 步，最小间隙 {cs['min_clearance']:.3f} m\n"
        f"随机布局：平均 {rs['mean_duration_s']:.2f} s，平均最小间隙 {rs['mean_min_clearance']:.3f} m，"
        f"最大|y| {rs['mean_max_abs_y']:.2f} m\n"
        f"对照：4a 低维教师 64/64 成功、11.18 s → 视觉学生同样 64/64、11.27 s\n"
        f"学生结构：3→16→32→32 Conv + 4×4 池化 + MLP(256→128→3)，共 179,715 参数\n"
        f"注：训练期域随机化目前只含光度抖动；相机位姿/FOV 抖动为预留参数（见 4b README）。"
    )
    ax.text(
        0.02, -0.30, txt, transform=ax.transAxes, ha="left", va="top", fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0fff4", edgecolor="#68d391"),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = d / "vision_eval_summary.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[vision-report] wrote {out}")


if __name__ == "__main__":
    main()