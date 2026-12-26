#!/usr/bin/env python3
"""Real desktop MuJoCo window screenshots of the S1 gimbal at several yaw angles.

The window is a genuine `mujoco.viewer.launch_passive` GLFW window on the user's
Windows desktop; screenshots are taken with pure Python (ctypes + PIL ImageGrab)
of that window's screen rectangle -- no PowerShell capture scripts.

The model is only forward-kinematics posed (no physics stepping), so the robot
does not fall or drift while the shots are taken.

Usage:
  .venv-sim\\Scripts\\python.exe yaw_window_shots.py --xml <s1.xml> --tag before \
      --out-dir <dir> [--angles -90,0,60,180] [--views top,front,iso]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import pathlib
import time

import mujoco
import mujoco.viewer
import numpy as np
from PIL import ImageGrab

REPO_ROOT = pathlib.Path(r"D:\robomaster project\jumper-main\jumper-main")
MESH_DIR = REPO_ROOT / "assets" / "robomaster" / "meshes_v4"

VIEWS = {
    # top view aimed exactly at the yaw axis column (base frame z=0.035 -> world)
    "top": dict(azimuth=0.0, elevation=-89.9, distance=1.55, lookat=(0.0, 0.0, 0.108)),
    "front": dict(azimuth=0.0, elevation=-4.0, distance=1.90, lookat=(0.0, 0.0, 0.13)),
    "iso": dict(azimuth=35.0, elevation=-25.0, distance=2.10, lookat=(0.0, 0.0, 0.13)),
    "side": dict(azimuth=90.0, elevation=-4.0, distance=1.90, lookat=(0.0, 0.0, 0.13)),
}


def materialize(src: pathlib.Path, dst: pathlib.Path, fovy: float = 20.0) -> pathlib.Path:
    txt = src.read_text(encoding="utf-8")
    txt = txt.replace('meshdir="meshes_v4"', f'meshdir="{MESH_DIR.as_posix()}"', 1)
    extra_tex = (
        '    <texture name="floor_grid" type="2d" builtin="checker" '
        'rgb1="0.10 0.17 0.27" rgb2="0.15 0.24 0.36" width="256" height="256"/>\n'
        '    <material name="floor_mat" texture="floor_grid" texrepeat="12 12" reflectance="0.12"/>\n'
    )
    txt = txt.replace("<asset>", "<asset>\n" + extra_tex, 1)
    world_extra = (
        '    <light name="key_light" directional="true" pos="1.5 1.0 3.0" dir="-0.4 -0.4 -1.0" '
        'diffuse="0.85 0.88 0.92" specular="0.4 0.4 0.4" ambient="0.32 0.34 0.38"/>\n'
        '    <light name="fill_light" directional="true" pos="-1.0 1.5 2.0" dir="0.4 -0.5 -0.8" '
        'diffuse="0.35 0.38 0.42" ambient="0.08 0.09 0.10"/>\n'
        '    <geom name="preview_floor" type="plane" pos="0 0 0" size="4 4 0.05" '
        'material="floor_mat" contype="0" conaffinity="0"/>\n'
        '    <site name="yaw_axis_marker" type="cylinder" size="0.0015 0.20" pos="0 0 0.20" '
        'rgba="1 0.1 0.8 0.55"/>\n'
    )
    txt = txt.replace("<worldbody>", "<worldbody>\n" + world_extra, 1)
    txt = txt.replace(
        "</mujoco>",
        f'  <visual>\n    <global fovy="{fovy}"/>\n  </visual>\n</mujoco>',
        1,
    )
    dst.write_text(txt, encoding="utf-8")
    return dst


def enum_windows():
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


def foreground(hwnd):
    user32 = ctypes.windll.user32
    user32.ShowWindow(hwnd, 9)
    user32.keybd_event(0x12, 0, 0, 0)
    user32.SetForegroundWindow(hwnd)
    user32.keybd_event(0x12, 0, 2, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, type=pathlib.Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True, type=pathlib.Path)
    ap.add_argument("--angles", default="-90,0,60,180")
    ap.add_argument("--views", default="top,front,iso")
    ap.add_argument("--pitch-deg", type=float, default=0.0)
    ap.add_argument("--settle", type=float, default=0.6)
    ap.add_argument("--fovy", type=float, default=20.0)
    args = ap.parse_args()

    angles = [float(x) for x in args.angles.split(",") if x.strip()]
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    work = out_dir / f"_materialized_{args.tag}.xml"
    materialize(args.xml, work, fovy=args.fovy)

    model = mujoco.MjModel.from_xml_path(str(work))
    data = mujoco.MjData(model)
    yaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")])
    pitch_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")])

    handle = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    time.sleep(1.5)
    wins = [w for w in enum_windows() if "mujoco" in w[1].lower()]
    if not wins:
        print("[shots] ERROR: no MuJoCo window found on the desktop", flush=True)
        handle.close()
        return 2
    hwnd, title, bbox = max(wins, key=lambda w: (w[2][2] - w[2][0]) * (w[2][3] - w[2][1]))
    print(f"[shots] window '{title}' bbox={bbox}", flush=True)
    foreground(hwnd)

    manifest = {"xml": str(args.xml), "tag": args.tag, "window_title": title,
                "window_bbox": bbox, "shots": []}
    for vname in views:
        view = VIEWS[vname]
        for deg in angles:
            data.qpos[:] = model.qpos0
            data.qpos[yaw_qadr] = math.radians(deg)
            data.qpos[pitch_qadr] = math.radians(args.pitch_deg)
            mujoco.mj_forward(model, data)
            handle.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            handle.cam.lookat[:] = view["lookat"]
            handle.cam.distance = view["distance"]
            handle.cam.azimuth = view["azimuth"]
            handle.cam.elevation = view["elevation"]
            handle.sync()
            time.sleep(args.settle)
            foreground(hwnd)
            time.sleep(0.25)
            img = ImageGrab.grab(bbox=bbox)
            tag = f"yaw_{int(round(deg)):+d}".replace("+", "p").replace("-", "m")
            path = out_dir / f"{vname}_{tag}_{args.tag}.png"
            img.save(path)
            manifest["shots"].append({"view": vname, "yaw_deg": deg, "file": str(path),
                                      "size": list(img.size)})
            print(f"[shots] saved {path}", flush=True)

    (out_dir / f"manifest_{args.tag}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    handle.close()
    print("[shots] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
