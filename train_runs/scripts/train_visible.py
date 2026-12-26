"""Visible-window wrapper around train_phys_rl (additive, does not modify the trainer).

Opens real MuJoCo passive-viewer desktop windows on the first K lanes while the
existing PPO / DAgger pipeline runs unchanged. Periodic window screenshots are
taken with pure Python (ctypes + PIL ImageGrab) -- no PowerShell screenshot
scripts. A heartbeat JSON is written for external monitoring.

Usage (same args as train_phys_rl.py, plus wrapper flags):
  python train_visible.py --view-lanes 2 --shot-every 20 --mode teacher ...
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import threading
import time
from pathlib import Path

TRAIN_RUNS = Path(r"D:\robomaster project\train_runs")
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT_PHYS = REPO / "tools" / "robomaster" / "world_track_phys"
for p in (str(WT_PHYS), str(REPO), str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import train_phys_rl as T  # noqa: E402

VIEWERS: list = []          # (handle, lane_index)
SHOT_DIR = TRAIN_RUNS / "preview" / "visible_train"
HEARTBEAT = TRAIN_RUNS / "visible_train_heartbeat.json"
_STOP = threading.Event()
_STATS = {"steps": 0, "resets": 0, "t0": time.time(), "shots": 0, "window_lost": 0}


def _enum_windows():
    """Return [(hwnd, title, (l, t, r, b))] for visible top-level windows."""
    user32 = ctypes.windll.user32
    out = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                    ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    def cb(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n == 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        r = RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        if r.right - r.left > 50 and r.bottom - r.top > 50:
            out.append((hwnd, buf.value, (r.left, r.top, r.right, r.bottom)))
        return True

    user32.EnumWindows(EnumWindowsProc(cb), 0)
    return out


def _shot_loop(interval_s: float):
    from PIL import ImageGrab
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    while not _STOP.wait(interval_s):
        wins = [w for w in _enum_windows() if "mujoco" in w[1].lower()]
        if not wins:
            _STATS["window_lost"] += 1
            continue
        ts = time.strftime("%H%M%S")
        for i, (hwnd, title, bbox) in enumerate(wins[:4]):
            try:
                # Foreground the window before grabbing (region grab is occlusion-sensitive).
                ctypes.windll.user32.ShowWindow(hwnd, 9)
                ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)
                ctypes.windll.user32.SetForegroundWindow(hwnd)
                ctypes.windll.user32.keybd_event(0x12, 0, 2, 0)
                time.sleep(0.3)
                img = ImageGrab.grab(bbox=bbox)
                img.save(SHOT_DIR / f"win{i}_{ts}.png")
                _STATS["shots"] += 1
            except Exception as e:  # noqa: BLE001
                print(f"[visible] shot failed: {e}", flush=True)


def _heartbeat_loop():
    while not _STOP.wait(10):
        HEARTBEAT.write_text(json.dumps({
            **_STATS, "elapsed_s": round(time.time() - _STATS["t0"], 1),
            "viewers": len(VIEWERS),
        }, indent=2), encoding="utf-8")


def _attach(env, k: int):
    lanes = env.lanes[:max(1, k)]
    for i, ln in enumerate(lanes):
        h = mujoco.viewer.launch_passive(ln.model, ln.data,
                                         show_left_ui=False, show_right_ui=False)
        try:
            # 2026-12-22: 相机改为跟随 lane 0 机器人（base_link），让桌面窗口里
            # 能直接看到机器人在 RMUC 场地上行驶；找不到 body 时回退到原点自由相机。
            track_id = -1
            try:
                track_id = mujoco.mj_name2id(ln.model, mujoco.mjtObj.mjOBJ_BODY,
                                             "base_link")
            except Exception:  # noqa: BLE001
                track_id = -1
            if track_id >= 0:
                h.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                h.cam.trackbodyid = int(track_id)
                h.cam.distance = 3.2
                h.cam.elevation = -28
                h.cam.azimuth = 90
            else:
                h.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                h.cam.distance = 4.0
                h.cam.elevation = -35
                h.cam.azimuth = 90
        except Exception:  # noqa: BLE001
            pass
        h.sync()
        VIEWERS.append((h, i))
        print(f"[visible] REAL MuJoCo desktop window opened on lane {i} "
              f"(cam={'tracking base_link' if track_id >= 0 else 'free@origin'})",
              flush=True)

    orig_step = env.step
    orig_reset = env.reset
    orig_close = env.close

    def step(*a, **kw):
        out = orig_step(*a, **kw)
        _STATS["steps"] += 1
        for h, _ in VIEWERS:
            try:
                if h.is_running():
                    h.sync()
                else:
                    _STATS["window_lost"] += 1
            except Exception:  # noqa: BLE001
                pass
        return out

    def reset(*a, **kw):
        out = orig_reset(*a, **kw)
        _STATS["resets"] += 1
        for h, _ in VIEWERS:
            try:
                if h.is_running():
                    h.sync()
            except Exception:  # noqa: BLE001
                pass
        return out

    def close(*a, **kw):
        _STOP.set()
        for h, _ in VIEWERS:
            try:
                h.close()
            except Exception:  # noqa: BLE001
                pass
        VIEWERS.clear()
        return orig_close(*a, **kw)

    env.step = step
    env.reset = reset
    env.close = close
    return env


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--view-lanes", type=int, default=2)
    ap.add_argument("--shot-every", type=float, default=20.0)
    known, rest = ap.parse_known_args()

    orig_make_env = T._make_env

    def patched(args, render_camera):
        env = orig_make_env(args, render_camera)
        return _attach(env, known.view_lanes)

    T._make_env = patched

    threading.Thread(target=_shot_loop, args=(known.shot_every,), daemon=True).start()
    threading.Thread(target=_heartbeat_loop, daemon=True).start()

    sys.argv = [sys.argv[0]] + rest
    try:
        T.main()
    finally:
        _STOP.set()
        HEARTBEAT.write_text(json.dumps({
            **_STATS, "elapsed_s": round(time.time() - _STATS["t0"], 1), "finished": True,
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()