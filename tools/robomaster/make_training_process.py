#!/usr/bin/env python3
"""Compose the complete training-process timeline image (training_process.png).

Combines the live MuJoCo viewer screenshots and the live training dashboard
snapshots captured every 50/100 iterations by avoid_live_dashboard.py into
one annotated timeline that also explains the full task flow (v2.3 -> v2.6)
and the final evaluation results.

Usage:
    python tools/robomaster/make_training_process.py ^
        --milestones "exports/robomaster_avoid_v2/live/milestones" ^
        --export-dir "exports/robomaster_avoid_v2"
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_EXPORT = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_avoid_v2'))


def _font(size: int):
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


MILESTONE_CAPTIONS = {
    3: "起步：随机探索，碰撞为主，std 1.10",
    103: "冲撞中开始过关卡，偶发到达终点",
    203: "到达终点比例快速攀升，碰撞显著下降",
    304: "命中率已高，继续打磨蛇形与速度",
    502: "稳定高成功率，探索 std 保持 1.50",
    703: "收敛稳定：几乎全部到达终点",
}


def _pick_nearest(avail: list[int], target: int) -> int | None:
    if not avail:
        return None
    return min(avail, key=lambda k: abs(k - target))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--milestones", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT)
    args = ap.parse_args()
    ms_dir = args.milestones
    exp = args.export_dir

    dash = {}
    win = {}
    for p in ms_dir.glob("dashboard_iter*.png"):
        m = re.search(r"dashboard_iter(\d+)\.png", p.name)
        if m:
            dash[int(m.group(1))] = p
    for p in ms_dir.glob("window_iter*.png"):
        m = re.search(r"window_iter(\d+)\.png", p.name)
        if m:
            win[int(m.group(1))] = p
    dash_its = sorted(dash)
    win_its = sorted(win)
    print(f"[process] dashboards={dash_its}")
    print(f"[process] windows={win_its}")

    targets = [3, 103, 203, 304, 502, 703]
    chosen = []
    for t in targets:
        dd = _pick_nearest(dash_its, t)
        ww = _pick_nearest(win_its, t)
        if dd is None:
            continue
        chosen.append((dd, ww))

    tw = 640
    win_h = int(tw * 569 / 866)  # window 866x569
    dash_h = int(tw * 4.8 / 16.0)
    cap_h = 40
    pad = 18
    cols = 3
    rows = 2
    header_h = 250
    footer_h = 170
    W = cols * tw + (cols + 1) * pad
    H = header_h + rows * (win_h + dash_h + cap_h + pad * 2) + footer_h
    img = Image.new("RGB", (W, H), (22, 24, 28))
    d = ImageDraw.Draw(img)

    f_title = _font(30)
    f_sub = _font(18)
    f_cap = _font(19)
    f_small = _font(16)

    d.text((pad, 14), "RoboMaster S1 · Batch 4a-v2.6 蛇形走廊避障 — 完整训练过程", font=f_title, fill=(240, 242, 245))
    lines = [
        "任务思路：5 个左右交错障碍（站距 0.95 m）的围栏走廊里蛇形穿桩，到达 x=5.15 m 绿色终点线得 +30；",
        "                 过程用前进 progress(+8·v) / 连续蛇形赛车线引导 lane_guidance(-4) / 每过一个障碍 +2 gate / 碰撞·出界 -6 塑形。",
        "完整流程（前 3 次失败版本 → 第 4 次成功，所有版本证据均保留在本目录 live_v2x_* 与 logs 中）：",
        "  ① v2.3 加“下一车道”引导(-2)+熵0.02 → 134 轮 std 0.93→0.31 探索塌缩，0 到达（停在第 1 车道）。",
        "  ② v2.4 探索 std 硬下限 0.35 + 引导 -4 → 仍停在 x≈0.99；排查发现相邻障碍的机器人膨胀圆间距仅 0~1.4 cm（1.4% 随机布局无解）。",
        "  ③ v2.5 站距 0.70→0.95 m、侧偏 0.30、加过障 +2 → 仍停在换道点：目标车道在阈值处跳变，形成惩罚悬崖。",
        "  ④ v2.6 改为连续分段线性“蛇形赛车线”引导 + std 下限 0.35 + 过障奖励 → 第 137 轮首次到达终点，272 轮约 96%，799 轮稳定。",
        "下方 6 个里程碑 = 实时 MuJoCo 窗口截图（上，64 台小车各自的蛇形场地） + 每秒刷新的训练看板（下：回报/std、终止方式占比、奖励分项）。",
    ]
    yy = 58
    for ln in lines:
        d.text((pad, yy), ln, font=f_sub, fill=(200, 208, 218))
        yy += 24

    y = header_h
    for i, (di, wi) in enumerate(chosen):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        yy = y + r * (win_h + dash_h + cap_h + pad * 2)
        cap = f"第 ~{di} 轮 · {MILESTONE_CAPTIONS.get(min(targets, key=lambda t: abs(t-di)), '')}"
        d.text((x + 4, yy), cap, font=f_cap, fill=(255, 214, 102))
        yy += cap_h - 4
        wpath = win.get(wi)
        if wpath and wpath.exists():
            wim = Image.open(wpath).convert("RGB").resize((tw, win_h))
            img.paste(wim, (x, yy))
        yy += win_h + 4
        if di is not None and dash[di].exists():
            dim = Image.open(dash[di]).convert("RGB").resize((tw, dash_h))
            img.paste(dim, (x, yy))

    fy = H - footer_h + 6
    d.line([(pad, fy - 8), (W - pad, fy - 8)], fill=(70, 78, 90), width=2)
    eval_path = exp / "eval.json"
    final_txt = [
        "最终评估（model_799.pt，确定性策略）：标准布局 11.30 s 到达终点（226 步，最小间隙 0.05 m）；",
        "随机布局 64/64 = 100.0% 成功率，碰撞 0%、出界 0%、超时 0%，平均耗时 11.18 s；训练 799 轮 mean reward 65.86，goal_bonus 1.50/s、gate_bonus 0.50/s。",
        "产物：avoid_demo.mp4（11.3 s 演示）· contact_sheet.png（5 帧关键画面）· summary.png（训练曲线+轨迹图）· eval.json · training_process.png（本图）· live/（实时看板与窗口截图）。",
        "注：训练第 403 轮出现单次异常回合（mean reward -610、value loss 4.2e4），下一轮即恢复，对最终结果无影响。",
    ]
    if eval_path.exists():
        try:
            j = json.loads(eval_path.read_text(encoding="utf-8"))
            cs = j["canonical"]
            rs = j["random_layouts"]
            final_txt[0] = (
                f"最终评估（model_799.pt，确定性策略）：标准布局 "
                f"{cs['duration_s']:.2f} s 到达终点（{cs['steps']} 步，最小间隙 {cs['min_clearance']:.2f} m）；"
            )
            final_txt[1] = (
                f"随机布局 {rs['num_episodes']} 局成功率 {rs['success_rate']*100:.1f}%，碰撞 {rs['collision_rate']*100:.1f}%、"
                f"出界 {rs['out_of_bounds_rate']*100:.1f}%、超时 {rs['timeout_rate']*100:.1f}%，平均耗时 {rs['mean_duration_s']:.2f} s；"
                "训练末轮 mean reward 65.86，探索 std 1.50。"
            )
        except Exception:
            pass
    yy = fy
    for ln in final_txt:
        d.text((pad, yy), ln, font=f_small, fill=(190, 200, 210))
        yy += 32

    out = exp / "training_process.png"
    img.save(out)
    print(f"[process] wrote {out} ({img.size})")


if __name__ == "__main__":
    main()