"""Render v4 CAD model preview images (front / close-up / hero / rear / side / top).

Same rendering pipeline as tools/robomaster/render_s1_v3_preview.py:
MuJoCo offscreen Renderer on a temp XML copy with a checker floor + 2 directional lights.

Usage (PowerShell):
  .venv-sim\\Scripts\\python.exe tools\\robomaster\\render_s1_v4_preview.py --out <dir> [--tag before] [--xml <model.xml>]
"""
from __future__ import annotations

import argparse
import pathlib

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v4_cad.xml"

VIEWS = {
    # name: (azimuth, elevation, distance, lookat, width, height)
    "front":        dict(azimuth=0,   elevation=-6,  distance=0.85, lookat=(0, 0, 0.12),            width=900, height=720),
    "front_close":  dict(azimuth=0,   elevation=-10, distance=0.60, lookat=(0.140, 0.0, 0.085),     width=900, height=720),
    "hero":         dict(azimuth=35,  elevation=-14, distance=0.95, lookat=(0, 0, 0.13),            width=900, height=720),
    "rear":         dict(azimuth=180, elevation=-6,  distance=0.85, lookat=(0, 0, 0.12),            width=900, height=720),
    "side":         dict(azimuth=90,  elevation=-8,  distance=0.95, lookat=(0, 0, 0.12),            width=900, height=720),
    "top":          dict(azimuth=35,  elevation=-35, distance=0.95, lookat=(0, 0, 0.10),            width=900, height=720),
}


def make_render_xml(xml_path: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    txt = xml_path.read_text(encoding="utf-8")
    # make meshdir absolute so the temp XML can live outside assets/robomaster
    txt = txt.replace('meshdir="meshes_v4"', f'meshdir="{(xml_path.parent / "meshes_v4").as_posix()}"', 1)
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
        '    <geom name="preview_floor" type="plane" pos="0 0 -0.0055" size="4 4 0.05" '
        'material="floor_mat" contype="0" conaffinity="0"/>\n'
    )
    txt = txt.replace("<worldbody>", "<worldbody>\n" + world_extra, 1)
    txt = txt.replace("</mujoco>", '  <visual>\n    <global offwidth="1280" offheight="1024"/>\n  </visual>\n</mujoco>', 1)
    tmp_path.write_text(txt, encoding="utf-8")
    return tmp_path


def render_view(xml: pathlib.Path, out_png: pathlib.Path, lookat=(0, 0, 0.13), distance=0.88,
                azimuth=135, elevation=-12, width=900, height=720) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    try:
        jn = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        if "gimbal_yaw" in jn:
            model.qpos0[jn.index("gimbal_yaw")] = 0.0
        if "gimbal_pitch" in jn:
            model.qpos0[jn.index("gimbal_pitch")] = 0.0
        mujoco.mj_resetData(model, data)
    except Exception:
        pass
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=cam)
    rgb = renderer.render()
    renderer.close()
    Image.fromarray(rgb).save(out_png)


def add_label(img: Image.Image, text: str, font_size: int = 26) -> Image.Image:
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([0, img.height - 40, img.width, img.height], fill=(0, 0, 0))
    draw.text((12, img.height - 36), text, fill=(255, 255, 255), font=font)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=str(DEFAULT_XML))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--views", default="front,front_close,hero,rear,side,top")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = make_render_xml(pathlib.Path(args.xml), out_dir / "_render_tmp.xml")
    for name in [v.strip() for v in args.views.split(",") if v.strip()]:
        kw = dict(VIEWS[name])
        suffix = f"_{args.tag}" if args.tag else ""
        out_png = out_dir / f"{name}{suffix}.png"
        render_view(tmp, out_png, **kw)
        print("[render]", out_png, flush=True)
    try:
        tmp.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()