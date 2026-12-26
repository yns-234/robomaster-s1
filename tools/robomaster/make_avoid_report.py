#!/usr/bin/env python3
"""Build the robomaster.avoid v2 delivery images from a finished run.

Outputs (inside ``--export-dir``):

* ``contact_sheet.png`` -- five key frames cut from the demo video plus a
  summary panel (eval numbers).
* ``summary.png``        -- training curves (reward / exploration std /
  termination mix / shaping terms) next to the canonical track map with the
  learned trajectory and the evaluation scorecard.

Usage (repo root, in .venv-sim):
    python tools/robomaster/make_avoid_report.py ^
        --run-dir logs\\robomaster_s1\\robomaster.avoid\\<run> ^
        --export-dir "exports/robomaster_avoid_v2"
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

DEFAULT_EXPORT = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_avoid_v2'))


def _font(size: int):
    from PIL import ImageFont

    for p in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _load_eval(export_dir: Path) -> dict:
    return json.loads((export_dir / "eval.json").read_text(encoding="utf-8"))


def build_contact_sheet(export_dir: Path, eval_data: dict) -> Path:
    import imageio_ffmpeg
    from PIL import Image, ImageDraw

    mp4 = export_dir / "avoid_demo.mp4"
    gen = imageio_ffmpeg.read_frames(str(mp4))
    meta = next(gen)
    w, h = meta["size"]
    fps = meta["fps"]
    frames = [
        np.frombuffer(b, np.uint8).reshape(h, w, 3).copy() for b in gen
    ]
    print(f"[report] video frames={len(frames)} fps={fps} size={w}x{h}")
    traj = eval_data["canonical"]["trajectory_xy"]

    # Pick frames from the canonical trajectory itself (control step k maps
    # linearly onto the recorded video frames) so each caption matches what
    # the robot is actually doing at that moment.
    n = len(frames)
    m = len(traj)
    x_of = [p[0] for p in traj]

    def _frame_of_step(step: int) -> int:
        return int(round(step / max(m - 1, 1) * (n - 1)))

    def _first_at_least(xmin: float, start: int) -> int:
        for k in range(start, m):
            if x_of[k] >= xmin:
                return k
        return m - 1

    s1 = _first_at_least(1.00, 0)
    s2 = _first_at_least(2.90, s1)
    s3 = _first_at_least(4.35, s2)
    picks = [
        (0, "起点：面向蛇形障碍走廊"),
        (_frame_of_step(s1), "刚绕过第 1 个障碍（橙色箱）"),
        (_frame_of_step(s2), "蛇形穿过障碍区中段"),
        (_frame_of_step(s3), "冲向最后障碍（黄色柱）的空位"),
        (n - 1, "到达绿色终点线"),
    ]
    frames_dir = export_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("frame_*.png"):
        old.unlink()

    tiles = []
    for idx, title in picks:
        t = idx / fps
        im = Image.fromarray(frames[idx])
        fp = frames_dir / f"frame_{len(tiles)+1:02d}_t{t:04.1f}s.png"
        im.save(fp)
        step_i = int(round(idx / max(n - 1, 1) * (m - 1)))
        pos = traj[min(step_i, m - 1)]
        label = f"{title}  t={t:.1f}s  x={pos[0]:.2f}m y={pos[1]:.2f}m"
        tiles.append((im, label))
        print(f"[report] frame {fp.name} traj={pos}")

    tw, th = 640, 360
    pad, head = 14, 34
    cols, rows = 2, 3
    W = cols * tw + (cols + 1) * pad
    H = rows * (th + head) + (rows + 1) * pad + 50
    sheet = Image.new("RGB", (W, H), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    f_title = _font(22)
    f_text = _font(20)
    f_small = _font(18)
    cs = eval_data["canonical"]
    rs = eval_data["random_layouts"]
    outcome_cn = {
        "goal": "到达终点",
        "collision": "碰撞障碍",
        "out_of_bounds": "出界",
        "timeout": "超时",
    }.get(cs["outcome"], cs["outcome"])
    draw.text(
        (pad, 12),
        "RoboMaster S1 · Batch 4a-v2 蛇形走廊避障（标准布局，"
        f"{outcome_cn} {cs['duration_s']:.2f} s）",
        font=f_title,
        fill=(235, 238, 242),
    )
    y0 = 50
    for i, (im, label) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = y0 + r * (th + head + pad)
        draw.text((x + 4, y + 4), label, font=f_text, fill=(255, 214, 102))
        sheet.paste(im.resize((tw, th)), (x, y + head))

    r, c = 2, 1
    x = pad + c * (tw + pad)
    y = y0 + r * (th + head + pad)
    draw.text((x + 4, y + 4), "评估摘要", font=f_text, fill=(255, 214, 102))
    panel = Image.new("RGB", (tw, th), (34, 38, 45))
    pd = ImageDraw.Draw(panel)
    success_txt = (
        f"{cs['duration_s']:.2f} s / {cs['steps']} 步"
        if cs["success"]
        else f"{outcome_cn}（x={cs['final_x']:.2f} m）"
    )
    lines = [
        f"标准布局：{success_txt}，最小间隙 {cs['min_clearance']:.2f} m",
        f"随机布局：{rs['num_episodes']} 局，成功率 {rs['success_rate']*100:.1f}%",
        f"碰撞率 {rs['collision_rate']*100:.1f}% · 出界率 {rs['out_of_bounds_rate']*100:.1f}% · 超时率 {rs['timeout_rate']*100:.1f}%",
        f"平均前进距离 {rs['mean_final_x']:.2f} m（终点 {eval_data['goal_x']:.2f} m）",
        f"平均耗时 {rs['mean_duration_s']:.2f} s",
        "",
        "说明：4a 的观测是“低维障碍相对位置”，",
        "不是相机像素；相机视觉版是下一步 Batch 4b。",
    ]
    yy = 22
    for ln in lines:
        if ln:
            pd.text((22, yy), ln, font=f_small, fill=(230, 234, 240))
        yy += 42
    sheet.paste(panel, (x, y + head))
    out = export_dir / "contact_sheet.png"
    sheet.save(out)
    print(f"[report] wrote {out}")
    return out


def _load_scalars(run_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    files = sorted(glob.glob(str(run_dir / "events.out.tfevents.*")))
    if not files:
        raise SystemExit(f"[report] no tfevents in {run_dir}")
    ea = EventAccumulator(files[-1], size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags()["scalars"]:
        ev = ea.Scalars(tag)
        out[tag] = ([e.step for e in ev], [e.value for e in ev])
    return out


def build_summary(run_dir: Path, export_dir: Path, eval_data: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    sc = _load_scalars(run_dir)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)
    fig.suptitle(
        "RoboMaster S1 · Batch 4a-v2 蛇形走廊避障训练汇总",
        fontsize=18,
        fontweight="bold",
    )

    # ---- (1) training reward + exploration std ---------------------------
    ax = axes[0, 0]
    if "Train/mean_reward" in sc:
        s, v = sc["Train/mean_reward"]
        ax.plot(s, v, color="#2b6cb0", lw=2, label="平均回报")
        ax.set_xlabel("训练轮次 (iteration)")
        ax.set_ylabel("平均回报", color="#2b6cb0")
        ax.tick_params(axis="y", labelcolor="#2b6cb0")
        ax.grid(alpha=0.3)
    if "Policy/mean_std" in sc:
        s, v = sc["Policy/mean_std"]
        ax2 = ax.twinx()
        ax2.plot(s, v, color="#dd6b20", lw=1.6, ls="--", label="策略探索标准差")
        ax2.set_ylabel("探索标准差 (mean_std)", color="#dd6b20")
        ax2.tick_params(axis="y", labelcolor="#dd6b20")
    ax.set_title("(a) 训练回报与探索幅度")
    lines = ax.get_lines() + (ax2.get_lines() if "Policy/mean_std" in sc else [])
    if lines:
        ax.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=9)

    # ---- (2) termination mix ---------------------------------------------
    ax = axes[0, 1]
    term_keys = [
        ("goal", "到达终点", "#2f855a"),
        ("collision", "碰撞", "#c53030"),
        ("out_of_bounds", "出界", "#b7791f"),
        ("time_out", "超时", "#718096"),
    ]
    have_terms = [k for k, _, _ in term_keys if f"Episode_Termination/{k}" in sc]
    if have_terms:
        xs = sc[f"Episode_Termination/{have_terms[0]}"][0]
        vals = {
            k: np.asarray(sc[f"Episode_Termination/{k}"][1], dtype=float)
            for k in have_terms
        }
        tot = np.sum(list(vals.values()), axis=0)
        tot = np.where(tot > 0, tot, 1.0)
        for k, label, color in term_keys:
            if k not in vals:
                continue
            ax.plot(
                xs,
                vals[k] / tot * 100.0,
                color=color,
                lw=1.8,
                label=label,
            )
        ax.set_xlabel("训练轮次 (iteration)")
        ax.set_ylabel("回合终止占比 (%)")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=9, ncol=4)
    ax.set_title("(b) 回合终止方式占比")

    # ---- (3) shaping terms ------------------------------------------------
    ax = axes[1, 0]
    for tag, label, color in (
        ("Episode_Reward/progress", "前进奖励 progress", "#2b6cb0"),
        ("Episode_Reward/lane_guidance", "车道引导 lane_guidance", "#805ad5"),
        ("Episode_Reward/gate_bonus", "过障奖励 gate_bonus", "#dd6b20"),
        ("Episode_Reward/goal_bonus", "到达终点 goal_bonus", "#2f855a"),
        (
            "Episode_Reward/clearance_penalty",
            "贴障惩罚 clearance_penalty",
            "#dd6b20",
        ),
    ):
        if tag in sc:
            s, v = sc[tag]
            ax.plot(s, v, lw=1.8, color=color, label=label)
    ax.set_xlabel("训练轮次 (iteration)")
    ax.set_ylabel("回合内累计项")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    ax.set_title("(c) 奖励分项演化")

    # ---- (4) canonical track map -----------------------------------------
    ax = axes[1, 1]
    ax.set_aspect("equal")
    goal_x = eval_data["goal_x"]
    half_w = eval_data["corridor"]["half_width_center"]
    robot_r = eval_data["robot_radius"]
    wall_y = eval_data["corridor"]["visual_wall_inner_y"]
    ax.add_patch(
        Rectangle((-0.35, -wall_y), goal_x + 0.8, 2 * wall_y,
                  facecolor="#f7fafc", edgecolor="none", zorder=0)
    )
    ax.plot([-0.35, goal_x + 0.45], [wall_y, wall_y], color="#a0aec0", lw=4)
    ax.plot([-0.35, goal_x + 0.45], [-wall_y, -wall_y], color="#a0aec0", lw=4)
    ax.axvline(goal_x, color="#2f855a", lw=3, ls="-", label="终点线")
    colors = ["#dd6b20", "#2b6cb0", "#2f855a", "#c53030", "#b7791f"]
    for i, (ob, r) in enumerate(
        zip(eval_data["obstacles"], [None] * 99)
    ):
        pass
    radii = [o["collision_radius"] for o in eval_data["obstacles"]]
    for i, (ob, r) in enumerate(zip(eval_data["obstacles"], radii)):
        cx, cy = ob["pos"][0], ob["pos"][1]
        ax.add_patch(
            Circle((cx, cy), r, facecolor=colors[i % len(colors)],
                   edgecolor="k", alpha=0.75, lw=1)
        )
        ax.add_patch(
            Circle((cx, cy), robot_r + r, facecolor="none",
                   edgecolor=colors[i % len(colors)], ls=":", lw=1)
        )
    traj = np.asarray(eval_data["canonical"]["trajectory_xy"], dtype=float)
    if len(traj):
        ax.plot(traj[:, 0], traj[:, 1], color="#1a202c", lw=2.2,
                label="实际轨迹")
        ax.plot(traj[0, 0], traj[0, 1], "o", color="#38a169", ms=8,
                label="起点")
        ax.plot(traj[-1, 0], traj[-1, 1], "X", color="#c53030", ms=10,
                label="终点")
    ax.set_xlim(-0.5, goal_x + 0.6)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("x 前进方向 (m)")
    ax.set_ylabel("y 横向 (m)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", fontsize=7, ncol=3, framealpha=0.9)
    ax.set_title("(d) 标准布局轨迹与评分", pad=8)

    cs = eval_data["canonical"]
    rs = eval_data["random_layouts"]
    score = "\n".join(
        [
            f"标准布局：{'成功' if cs['success'] else cs['outcome']}"
            f"  {cs['duration_s']:.2f}s  最小间隙 {cs['min_clearance']:.2f}m",
            f"随机布局（{rs['num_episodes']} 局）：成功率 {rs['success_rate']*100:.1f}%  "
            f"碰撞 {rs['collision_rate']*100:.1f}%  "
            f"出界 {rs['out_of_bounds_rate']*100:.1f}%  "
            f"超时 {rs['timeout_rate']*100:.1f}%",
        ]
    )
    ax.text(
        0.02, 0.98, score, transform=ax.transAxes, fontsize=8.5,
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#edf2f7",
                  edgecolor="#a0aec0", alpha=0.95),
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = export_dir / "summary.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] wrote {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT)
    args = ap.parse_args()
    export_dir = args.export_dir
    eval_data = _load_eval(export_dir)
    if (export_dir / "avoid_demo.mp4").exists():
        build_contact_sheet(export_dir, eval_data)
    else:
        print("[report] avoid_demo.mp4 missing -> skip contact sheet")
    build_summary(args.run_dir, export_dir, eval_data)


if __name__ == "__main__":
    main()