#!/usr/bin/env python3
"""Live training dashboard + periodic viewer screenshots for ``robomaster.gimbal``.

Runs alongside ``scripts/train.py`` (live viewer window enabled) and every
``--interval`` seconds:

* rebuilds ``<export-dir>/live/progress.png`` from the run's tfevents
  (reward, exploration std, termination mix, shaping terms, ETA);
* captures the MuJoCo live-viewer window to ``live/window_latest.png``;
* writes ``live/status.json`` with the current iteration and key metrics.

Exits by itself after ``--duration`` seconds or when ``--stop-file`` appears.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import re
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

DEFAULT_EXPORT = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_gimbal'))
DEFAULT_RUN_ROOT = (Path(__file__).resolve().parents[2].joinpath('logs', 'robomaster_s1', 'robomaster.gimbal'))

ITER_RE = re.compile(r"Learning iteration (\d+)/(\d+)")
ETA_RE = re.compile(r"ETA: (\d+:\d+:\d+)")
STD_RE = re.compile(r"Mean action std: ([0-9.]+)")


def _latest_run(run_root: Path, min_mtime: float) -> Path | None:
    dirs = [d for d in run_root.iterdir() if d.is_dir()] if run_root.exists() else []
    dirs = [d for d in dirs if d.stat().st_mtime >= min_mtime]
    if not dirs:
        return None
    d = max(dirs, key=lambda x: x.stat().st_mtime)
    if not glob.glob(str(d / "events.out.tfevents.*")):
        return None
    return d


def _load_scalars(run_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = sorted(glob.glob(str(run_dir / "events.out.tfevents.*")))
    if not files:
        return {}
    ea = EventAccumulator(files[-1], size_guidance={"scalars": 0})
    try:
        ea.Reload()
    except Exception:
        return {}
    out: dict[str, tuple[list[int], list[float]]] = {}
    for tag in ea.Tags()["scalars"]:
        ev = ea.Scalars(tag)
        out[tag] = ([e.step for e in ev], [e.value for e in ev])
    return out


def _parse_log_tail(log_path: Path) -> dict:
    info = {"iter": None, "total": 400, "eta": None, "std": None}
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return info
    text = text[-20000:]
    ms = ITER_RE.findall(text)
    if ms:
        info["iter"] = int(ms[-1][0])
        info["total"] = int(ms[-1][1])
    es = ETA_RE.findall(text)
    if es:
        info["eta"] = es[-1]
    ss = STD_RE.findall(text)
    if ss:
        info["std"] = float(ss[-1])
    return info


def _gimbal_pids() -> set[int]:
    """PIDs whose cmdline targets robomaster.gimbal, plus their children."""
    import psutil

    roots: set[int] = set()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
        except Exception:
            continue
        if "robomaster.gimbal" in cmd:
            roots.add(p.pid)
    pids: set[int] = set(roots)
    for root in roots:
        try:
            for child in psutil.Process(root).children(recursive=True):
                pids.add(child.pid)
        except Exception:
            continue
    return pids


def _capture_window_png():
    """PrintWindow capture of the Stage A viewer window -> PIL.Image or None.

    Windows are matched strictly by owning PID (training process + children),
    so a concurrent other task's MuJoCo viewer is never grabbed. There is no
    "first MuJoCo window" fallback: if no gimbal-owned top-level window exists,
    returns None.
    """
    from PIL import Image

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    entries: list[tuple[int, int]] = []  # (hwnd, pid)
    wanted = _gimbal_pids()
    if not wanted:
        return None

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):
        try:
            if user32.IsWindowVisible(hwnd):
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value in wanted:
                    entries.append((hwnd, pid.value))
        except Exception:
            pass
        return True

    user32.EnumWindows(_cb, 0)
    if not entries:
        return None
    hwnd = entries[0][0]
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None

    hdc = user32.GetWindowDC(hwnd)
    mfc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mfc, bmp)
    ok = user32.PrintWindow(hwnd, mfc, 2)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.DWORD),
            ("biYPelsPerMeter", wintypes.DWORD),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0

    buf_len = w * h * 4
    buf = ctypes.create_string_buffer(buf_len)
    lines = gdi32.GetDIBits(mfc, bmp, 0, h, buf, ctypes.byref(bmi), 0)

    gdi32.SelectObject(mfc, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mfc)
    user32.ReleaseDC(hwnd, hdc)
    if not ok or lines == 0:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
    rgb = np.ascontiguousarray(arr[:, :, 2::-1])
    return Image.fromarray(rgb, "RGB")


def _render_dashboard(sc: dict, info: dict, export_dir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=120)
    it = info["iter"] if info["iter"] is not None else 0
    total = info["total"] or 400
    std_now = None
    reward_now = None

    ax = axes[0]
    if "Train/mean_reward" in sc:
        s, v = sc["Train/mean_reward"]
        ax.plot(s, v, color="#2b6cb0", lw=2, label="平均回报")
        reward_now = v[-1]
    if "Policy/mean_std" in sc:
        s, v = sc["Policy/mean_std"]
        ax.plot(s, v, color="#dd6b20", lw=1.8, ls="--", label="策略探索标准差")
        std_now = v[-1]
    elif info["std"] is not None:
        ax.axhline(info["std"], color="#dd6b20", ls="--", label=f"std={info['std']:.2f}")
    ax.set_title("(1) 平均回报与探索标准差")
    ax.set_xlabel("训练轮次")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    term_keys = [
        ("success", "指向成功", "#2f855a"),
        ("time_out", "超时", "#718096"),
    ]
    have = [k for k, _, _ in term_keys if f"Episode_Termination/{k}" in sc]
    if have:
        xs = sc[f"Episode_Termination/{have[0]}"][0]
        vals = {k: np.asarray(sc[f"Episode_Termination/{k}"][1], dtype=float) for k in have}
        tot = np.sum(list(vals.values()), axis=0)
        tot = np.where(tot > 0, tot, 1.0)
        for k, label, color in term_keys:
            if k in vals:
                ax.plot(xs, vals[k] / tot * 100.0, lw=1.8, color=color, label=label)
    ax.set_ylim(-2, 102)
    ax.set_title("(2) 回合终止方式占比 (%)")
    ax.set_xlabel("训练轮次")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2)

    ax = axes[2]
    for tag, label, color in (
        ("Episode_Reward/align", "对齐 align", "#2b6cb0"),
        ("Episode_Reward/center_bonus", "中心奖励", "#2f855a"),
        ("Episode_Reward/action_rate_l2", "动作平滑", "#805ad5"),
        ("Episode_Reward/limit_penalty", "越限惩罚", "#c53030"),
    ):
        if tag in sc:
            s, v = sc[tag]
            ax.plot(s, v, lw=1.8, color=color, label=label)
    ax.set_title("(3) 奖励分项演化")
    ax.set_xlabel("训练轮次")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    std_txt = f"{std_now:.2f}" if std_now is not None else (
        f"{info['std']:.2f}" if info["std"] is not None else "—"
    )
    rew_txt = f"{reward_now:.2f}" if reward_now is not None else "—"
    fig.suptitle(
        f"RoboMaster S1 云台静态指向 · 训练实时看板 · 第 {it}/{total} 轮"
        f" · 探索std {std_txt} · 平均回报 {rew_txt}"
        f" · ETA {info['eta'] or '—'}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    live_dir = export_dir / "live"
    live_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(live_dir / "progress.png", bbox_inches="tight")
    plt.close(fig)
    return {
        "iteration": it,
        "total": total,
        "eta": info["eta"],
        "mean_std": std_now if std_now is not None else info["std"],
        "mean_reward": reward_now,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT)
    ap.add_argument("--log-file", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=8.0)
    ap.add_argument("--duration", type=float, default=1800.0)
    ap.add_argument("--since", type=float, default=time.time() - 120.0)
    ap.add_argument("--stop-file", type=Path, default=None)
    args = ap.parse_args()

    live_dir = args.export_dir / "live"
    live_dir.mkdir(parents=True, exist_ok=True)
    run_dir = None
    t0 = time.time()
    print(f"[live] watching {args.run_root} + {args.log_file}", flush=True)
    while time.time() - t0 < args.duration:
        if args.stop_file and args.stop_file.exists():
            print("[live] stop file found -> exit", flush=True)
            break
        if run_dir is None:
            run_dir = _latest_run(args.run_root, args.since)
            if run_dir is None:
                time.sleep(1.5)
                continue
            print(f"[live] run_dir={run_dir}", flush=True)
        sc = _load_scalars(run_dir)
        info = _parse_log_tail(args.log_file)
        if "Train/mean_reward" in sc and sc["Train/mean_reward"][0]:
            info["iter"] = max(info["iter"] or 0, sc["Train/mean_reward"][0][-1])
        if not sc and info["iter"] is None:
            time.sleep(1.5)
            continue
        try:
            status = _render_dashboard(sc, info, args.export_dir)
            status["run_dir"] = str(run_dir)
            (live_dir / "status.json").write_text(
                json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as e:
            print(f"[live] dashboard failed: {e}", flush=True)
        img = None
        try:
            img = _capture_window_png()
        except Exception as e:
            print(f"[live] window capture failed: {e}", flush=True)
        if img is not None:
            img.save(live_dir / "window_latest.png")
        time.sleep(args.interval)
    print("[live] dashboard loop ended", flush=True)


if __name__ == "__main__":
    main()
