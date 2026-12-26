"""One-off preview probe for the v5 physics model (not part of the repository).

Renders the model three ways per view so the collision simplification can be judged
against the CAD visuals: visuals only (geom group 1), collision primitives only
(group 3), and both overlaid. Also prints mesh / geom statistics as JSON.

Same floor + lighting injection as tools/robomaster/render_s1_v4_preview.py.

Usage (PowerShell, from the repo root):
  .venv-sim\\Scripts\\python.exe "D:\\robomaster project\\exports\\robomaster_model_v5\\preview\\render_v5_probe.py"
"""
from __future__ import annotations

import json
import pathlib

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = pathlib.Path(r"D:\robomaster project\jumper-main\jumper-main")
XML = REPO / "assets" / "robomaster" / "robomaster_s1_v5_phys.xml"
OUT = pathlib.Path(__file__).resolve().parent

VIEWS = {
    "hero":        dict(azimuth=35,  elevation=-14, distance=0.95, lookat=(0, 0, 0.13)),
    "side":        dict(azimuth=90,  elevation=-8,  distance=0.95, lookat=(0, 0, 0.12)),
    "front_close": dict(azimuth=0,   elevation=-10, distance=0.60, lookat=(0.14, 0.0, 0.085)),
    "top":         dict(azimuth=35,  elevation=-35, distance=0.95, lookat=(0, 0, 0.10)),
}
GROUP_SETS = {
    "visual":    [1],
    "collision": [3],
    "overlay":   [1, 3],
}
TILE_W, TILE_H = 600, 480


def make_render_xml() -> pathlib.Path:
    txt = XML.read_text(encoding="utf-8")
    txt = txt.replace('meshdir="meshes_v4"', f'meshdir="{(XML.parent / "meshes_v4").as_posix()}"', 1)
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
    if "<visual>" not in txt:
        txt = txt.replace("</mujoco>", '  <visual>\n    <global offwidth="1280" offheight="1024"/>\n  </visual>\n</mujoco>', 1)
    tmp = OUT / "_render_tmp_v5.xml"
    tmp.write_text(txt, encoding="utf-8")
    return tmp


def render(model, data, path: pathlib.Path, groups: list[int], **view) -> Image.Image:
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    for g in groups:
        opt.geomgroup[g] = 1
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = view["lookat"]
    cam.distance = view["distance"]
    cam.azimuth = view["azimuth"]
    cam.elevation = view["elevation"]
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)
    renderer.update_scene(data, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()
    img = Image.fromarray(rgb)
    img.save(path)
    return img


def label(img: Image.Image, text: str, font) -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 34], fill=(0, 0, 0))
    draw.text((10, 4), text, fill=(255, 255, 255), font=font)
    return img


def main() -> None:
    tmp = make_render_xml()
    m = mujoco.MjModel.from_xml_path(str(tmp))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    geom_type = mujoco.mjtGeom
    names = lambda obj, i: mujoco.mj_id2name(m, obj, i)  # noqa: E731
    stats = {
        "xml": str(XML),
        "nbody": int(m.nbody), "njnt": int(m.njnt), "nu": int(m.nu),
        "ngeom": int(m.ngeom), "nmesh": int(m.nmesh), "nsensor": int(m.nsensor),
        "total_mass_kg": float(sum(m.body_mass)),
        "meshes": {
            names(mujoco.mjtObj.mjOBJ_MESH, i): {
                "verts": int(m.mesh_vertnum[i]),
                "tris": int(m.mesh_facenum[i]),
            } for i in range(m.nmesh)
        },
        "geoms": [
            {
                "name": names(mujoco.mjtObj.mjOBJ_GEOM, i),
                "body": names(mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])),
                "type": geom_type(int(m.geom_type[i])).name.replace("mjGEOM_", "").lower(),
                "group": int(m.geom_group[i]),
                "contype": int(m.geom_contype[i]),
                "size": [float(x) for x in m.geom_size[i]],
                "pos": [float(x) for x in m.geom_pos[i]],
            } for i in range(m.ngeom)
        ],
    }
    (OUT / "v5_model_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("meshes", "geoms")}, ensure_ascii=False))
    print("mesh tris:", {k: v["tris"] for k, v in stats["meshes"].items()})
    print("geom types:", {g["type"] for g in stats["geoms"]}, "groups:", sorted({g["group"] for g in stats["geoms"]}))
    print("collision geoms:", sum(1 for g in stats["geoms"] if g["contype"] == 1))

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    except Exception:
        font = ImageFont.load_default()

    sheet = Image.new("RGB", (TILE_W * len(GROUP_SETS), TILE_H * len(VIEWS)), (0, 0, 0))
    for r, (vname, view) in enumerate(VIEWS.items()):
        for c, (gname, groups) in enumerate(GROUP_SETS.items()):
            img = render(m, d, OUT / f"{gname}_{vname}.png", groups, **view)
            img = label(img, f"{vname}  |  {gname}", font)
            sheet.paste(img, (c * TILE_W, r * TILE_H))
            print("[render]", gname, vname, flush=True)
    sheet.save(OUT / "v5_contact_sheet.png")
    print("[sheet]", OUT / "v5_contact_sheet.png")
    try:
        tmp.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()
