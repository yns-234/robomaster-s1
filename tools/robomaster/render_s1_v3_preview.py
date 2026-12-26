"""Render v2 / v3 S1 preview images (hero + front + side) and a comparison sheet."""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT.parent / "exports" / "robomaster_model_v3"
V2 = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v2.xml"
V3 = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v3.xml"


def make_render_xml(xml_path: Path, tmp_path: Path) -> Path:
    txt = xml_path.read_text(encoding="utf-8")
    extra_tex = (
        '    <texture name="floor_grid" type="2d" builtin="checker" '
        'rgb1="0.10 0.17 0.27" rgb2="0.15 0.24 0.36" width="256" height="256"/>\n'
        '    <material name="floor_mat" texture="floor_grid" texrepeat="12 12" reflectance="0.12"/>\n'
    )
    if "<asset>" in txt:
        txt = txt.replace("<asset>", "<asset>\n" + extra_tex, 1)
    else:
        txt = txt.replace("<worldbody>", f'<asset>\n{extra_tex}  </asset>\n  <worldbody>', 1)
    world_extra = (
        '    <light name="key_light" directional="true" pos="1.5 1.0 3.0" dir="-0.4 -0.4 -1.0" '
        'diffuse="0.85 0.88 0.92" specular="0.4 0.4 0.4" ambient="0.32 0.34 0.38"/>\n'
        '    <light name="fill_light" directional="true" pos="-1.0 1.5 2.0" dir="0.4 -0.5 -0.8" '
        'diffuse="0.35 0.38 0.42" ambient="0.08 0.09 0.10"/>\n'
        '    <geom name="preview_floor" type="plane" pos="0 0 -0.0055" size="4 4 0.05" '
        'material="floor_mat" contype="0" conaffinity="0"/>\n'
    )
    # insert into the first worldbody after body open? Put before base_link so it is world-level.
    txt = txt.replace("<worldbody>", "<worldbody>\n" + world_extra, 1)
    # ensure enough offscreen framebuffer for 900x720 renders
    if "<visual>" in txt:
        txt = txt.replace("<visual>", '<visual>\n    <global offwidth="1280" offheight="1024"/>', 1)
    else:
        txt = txt.replace("</mujoco>", '  <visual>\n    <global offwidth="1280" offheight="1024"/>\n  </visual>\n</mujoco>', 1)
    tmp_path.write_text(txt, encoding="utf-8")
    return tmp_path


def render_view(xml: Path, out_png: Path, lookat=(0, 0, 0.13), distance=0.88,
                azimuth=135, elevation=-12, width=900, height=720) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    # put gimbal slightly pitched/yawed for a natural preview, then settle
    try:
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        if "gimbal_yaw" in names:
            model.qpos0[names.index("gimbal_yaw")] = -0.25
        if "gimbal_pitch" in names:
            model.qpos0[names.index("gimbal_pitch")] = 0.18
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


def add_label(img: Image.Image, text: str, font_size: int = 28) -> Image.Image:
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, img.width, 44], fill=(0, 0, 0))
    draw.text((12, 6), text, fill=(255, 255, 255), font=font)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / "_render_tmp"
    tmp.mkdir(exist_ok=True)
    results = {}
    for tag, src in (("v2", V2), ("v3", V3)):
        xml = make_render_xml(src, tmp / f"{tag}_render.xml")
        for view, kwargs in {
            "hero": dict(azimuth=35, elevation=-14, distance=0.95, lookat=(0, 0, 0.13)),
            "side": dict(azimuth=90, elevation=-8, distance=0.95, lookat=(0, 0, 0.12)),
            "front": dict(azimuth=0, elevation=-6, distance=0.85, lookat=(0, 0, 0.12)),
            "top": dict(azimuth=35, elevation=-35, distance=0.95, lookat=(0, 0, 0.10)),
        }.items():
            out = OUT_DIR / f"{tag}_{view}.png"
            render_view(xml, out, **kwargs)
            results[(tag, view)] = out
            print("rendered", out)
    # comparison sheet: v2 hero + v3 hero side-by-side, plus v3 multi-view strip
    hero_v2 = add_label(Image.open(results[("v2", "hero")]).convert("RGB"), "v2 旧模型（粗糙几何）")
    hero_v3 = add_label(Image.open(results[("v3", "hero")]).convert("RGB"), "v3 新模型（参考 CATIA 预览重建）")
    sheet = Image.new("RGB", (hero_v2.width + hero_v3.width, hero_v2.height), (0, 0, 0))
    sheet.paste(hero_v2, (0, 0))
    sheet.paste(hero_v3, (hero_v2.width, 0))
    sheet.save(OUT_DIR / "compare_v2_v3_hero.png")
    views = []
    for view, label in (("hero", "v3 前右 3/4"), ("side", "v3 侧面"), ("front", "v3 正面"), ("top", "v3 俯视")):
        im = add_label(Image.open(results[("v3", view)]).convert("RGB"), label)
        views.append(im.resize((675, 540)))
    strip = Image.new("RGB", (675 * 2, 540 * 2), (0, 0, 0))
    strip.paste(views[0], (0, 0)); strip.paste(views[1], (675, 0))
    strip.paste(views[2], (0, 540)); strip.paste(views[3], (675, 540))
    strip.save(OUT_DIR / "v3_multiview.png")
    print("wrote", OUT_DIR / "compare_v2_v3_hero.png", OUT_DIR / "v3_multiview.png")


if __name__ == "__main__":
    main()