#!/usr/bin/env python3
"""Plot the XY footprint of the U-arm bottom and the chassis top (PIL only, no GL).

Read-only.  Produces a top-down scatter of mesh vertices so the shape of the
gimbal seat can be inspected without a renderer.

Usage:
  .venv-sim\\Scripts\\python.exe plot_seat_footprint.py --xml <path> --out <png>
"""
from __future__ import annotations

import argparse
import pathlib

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def geom_verts_world(model, data, gid):
    mid = int(model.geom_dataid[gid])
    adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    v = np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    return v @ rot.T + np.asarray(data.geom_xpos[gid], dtype=np.float64)


def to_frame(verts, data, bid):
    o = np.asarray(data.xpos[bid], dtype=np.float64)
    r = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
    return (verts - o) @ r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--half-mm", type=float, default=80.0)
    ap.add_argument("--zmax-mm", type=float, default=30.0)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    yaw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")

    def verts(name, bid):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        return to_frame(geom_verts_world(model, data, gid), data, bid)

    uarm = verts("uarm_vis", yaw_id)
    base = np.vstack([verts("base_shell_vis", base_id), verts("base_trim_vis", base_id)])

    size = 1100
    scale = size / (2.0 * args.half_mm / 1000.0)  # px per metre
    img = Image.new("RGB", (size, size), (16, 18, 24))
    d = ImageDraw.Draw(img)

    def px(p):
        return (size / 2 + p[0] * scale, size / 2 - p[1] * scale)

    # grid every 10 mm
    for mm in range(-int(args.half_mm), int(args.half_mm) + 1, 10):
        x = size / 2 + mm / 1000.0 * scale
        d.line([(x, 0), (x, size)], fill=(40, 46, 58), width=1)
        d.line([(0, x), (size, x)], fill=(40, 46, 58), width=1)

    # chassis top region (base frame z above 0.030)
    bsel = base[base[:, 2] > 0.030]
    for p in bsel:
        x, y = px(p[:2])
        d.point((x, y), fill=(70, 110, 190))

    # U-arm vertices up to zmax, colour by height
    usel = uarm[uarm[:, 2] <= args.zmax_mm / 1000.0]
    zmin, zmax = float(uarm[:, 2].min()), float(uarm[:, 2].min()) + args.zmax_mm / 1000.0
    for p in usel:
        t = (p[2] - zmin) / max(1e-9, (zmax - zmin))
        col = (int(255 * t), int(230 - 120 * t), int(90 * (1 - t)))
        x, y = px(p[:2])
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=col)

    # axis crosshair at (0,0) of the yaw frame
    cx, cy = px((0.0, 0.0))
    d.line([(cx - 40, cy), (cx + 40, cy)], fill=(255, 60, 220), width=2)
    d.line([(cx, cy - 40), (cx, cy + 40)], fill=(255, 60, 220), width=2)
    d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=(255, 60, 220), width=2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
    print(f"[plot] wrote {args.out}  uarm_pts={len(usel)} chassis_pts={len(bsel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
