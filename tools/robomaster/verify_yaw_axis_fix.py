#!/usr/bin/env python3
"""Validate the v4 gimbal-yaw axis fix and render real MuJoCo before/after views.

The old `gimbal_yaw_link` origin was the CATIA placement-matrix origin
(-27.3038 mm, 0, 35 mm), not the centre of the U-arm bottom seat ring.  This
script compares the preserved before XML with the repaired live XML:

* zero-pose geometry of every geom must be unchanged (AABB/center delta ~ 0);
* the bottom seat-ring centre trajectory vs. yaw angle must collapse from a
  27.3038 mm-radius orbit to a fixed point on the true axis (0, 0, 35 mm);
* render top-down and front views at four yaw angles for visual comparison.

Usage:
  .venv-sim\\Scripts\\python.exe tools\\robomaster\\verify_yaw_axis_fix.py
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import tempfile
from datetime import datetime

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MESH_DIR = REPO_ROOT / "assets" / "robomaster" / "meshes_v4"
DEFAULT_BEFORE = (
    REPO_ROOT.parent.parent
    / "exports"
    / "robomaster_model_cad"
    / "previews"
    / "yaw_axis_center_fix"
    / "before"
    / "robomaster_s1_v4_cad_before.xml"
)
DEFAULT_AFTER = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v4_cad.xml"
DEFAULT_OUT = (
    REPO_ROOT.parent.parent
    / "exports"
    / "robomaster_model_cad"
    / "previews"
    / "yaw_axis_center_fix"
)
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def _materialized_xml(src: pathlib.Path, dst: pathlib.Path, for_render: bool) -> pathlib.Path:
    """Copy XML to dst with absolute meshdir; optionally add preview floor/lights."""
    txt = src.read_text(encoding="utf-8")
    txt = txt.replace('meshdir="meshes_v4"', f'meshdir="{MESH_DIR.as_posix()}"', 1)
    if for_render:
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
        txt = txt.replace(
            "</mujoco>",
            '  <visual>\n    <global offwidth="1280" offheight="1024"/>\n  </visual>\n</mujoco>',
            1,
        )
    dst.write_text(txt, encoding="utf-8")
    return dst


def _geom_world_verts(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> np.ndarray:
    mid = int(model.geom_dataid[gid])
    adr = int(model.mesh_vertadr[mid])
    num = int(model.mesh_vertnum[mid])
    v = np.asarray(model.mesh_vert[adr : adr + num], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    return v @ rot.T + np.asarray(data.geom_xpos[gid], dtype=np.float64)


def _geom_aabb(model: mujoco.MjModel, data: mujoco.MjData, names: list[str]) -> dict:
    out = {}
    for name in names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            continue
        v = _geom_world_verts(model, data, gid)
        out[name] = {
            "min": v.min(axis=0).tolist(),
            "max": v.max(axis=0).tolist(),
            "center": (0.5 * (v.min(axis=0) + v.max(axis=0))).tolist(),
        }
    return out


def _trajectory(xml_path: pathlib.Path, workdir: pathlib.Path, angles_deg: list[float]) -> dict:
    """Track the physical bottom-seat centre point (base local (0,0,0.035) at rest)."""
    xml = _materialized_xml(xml_path, workdir / f"_{xml_path.stem}_kin.xml", for_render=False)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    yaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")])
    yaw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")
    pitch_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gimbal_pitch_link")
    zeros = np.zeros(int(model.nq), dtype=np.float64)
    data.qpos[:] = zeros
    mujoco.mj_forward(model, data)
    base0 = np.asarray(data.xpos[base_id], dtype=np.float64).copy()
    pivot_local = np.asarray(model.body_pos[yaw_bid], dtype=np.float64).copy()
    # The U-arm bottom seat-ring centre at rest is base-local (0, 0, 0.035) m
    # (raw CAD bottom slice symmetric about x=0/y=0; uarm.stl local +27.307 mm
    # cancels the legacy -27.3038 mm placement origin). Track that material point.
    true_axis_world0 = base0 + np.array([0.0, 0.0, 0.035])
    O0 = np.asarray(data.xpos[yaw_bid], dtype=np.float64)
    R0 = np.asarray(data.xmat[yaw_bid], dtype=np.float64).reshape(3, 3)
    marker_local = R0.T @ (true_axis_world0 - O0)
    rows = []
    for deg in angles_deg:
        data.qpos[:] = zeros
        data.qpos[yaw_qadr] = math.radians(deg)
        mujoco.mj_forward(model, data)
        base = np.asarray(data.xpos[base_id], dtype=np.float64)
        yaw_pos = np.asarray(data.xpos[yaw_bid], dtype=np.float64)
        yaw_rot = np.asarray(data.xmat[yaw_bid], dtype=np.float64).reshape(3, 3)
        seat = yaw_pos + yaw_rot @ marker_local - base
        origin = yaw_pos - base
        pitch = np.asarray(data.xpos[pitch_bid], dtype=np.float64) - base
        rows.append(
            {
                "yaw_deg": float(deg),
                "seat_center_xy_mm": [float(seat[0] * 1000.0), float(seat[1] * 1000.0)],
                "seat_center_z_mm": float(seat[2] * 1000.0),
                "seat_center_radius_mm": float(math.hypot(seat[0], seat[1]) * 1000.0),
                "yaw_body_origin_xy_mm": [float(origin[0] * 1000.0), float(origin[1] * 1000.0)],
                "pitch_body_origin_xyz_mm": [float(x * 1000.0) for x in pitch],
            }
        )
    xy = np.array([r["seat_center_xy_mm"] for r in rows])
    start = xy[0]
    disp = np.linalg.norm(xy - start, axis=1)
    radius_each = np.linalg.norm(xy, axis=1)
    # Circle fit of seat-centre trajectory in XY (x^2+y^2 + A x + B y + C = 0)
    if len(xy) >= 3:
        A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
        b = -(xy[:, 0] ** 2 + xy[:, 1] ** 2)
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
        radius = math.sqrt(max(0.0, cx * cx + cy * cy - sol[2]))
    else:
        cx = cy = radius = float("nan")
    return {
        "xml": str(xml_path),
        "yaw_body_local_origin_m": pivot_local.tolist(),
        "rest_seat_center_in_yaw_body_local_m": marker_local.tolist(),
        "base0_m": base0.tolist(),
        "samples": rows,
        "orbit_fit_center_xy_mm": [float(cx), float(cy)],
        "orbit_fit_radius_mm": float(radius),
        "max_seat_center_displacement_mm": float(disp.max()),
        "max_seat_center_radius_from_true_axis_mm": float(radius_each.max()),
        "final_seat_center_xy_mm": xy[-1].tolist(),
    }


def _zero_pose_compare(model_a, model_b) -> dict:
    da, db = mujoco.MjData(model_a), mujoco.MjData(model_b)
    da.qpos[:] = 0.0
    db.qpos[:] = 0.0
    mujoco.mj_forward(model_a, da)
    mujoco.mj_forward(model_b, db)
    names_a = [
        mujoco.mj_id2name(model_a, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
        for i in range(model_a.ngeom)
    ]
    names_b = [
        mujoco.mj_id2name(model_b, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
        for i in range(model_b.ngeom)
    ]
    common = [n for n in names_a if n in set(names_b) and n != "preview_floor"]
    a = _geom_aabb(model_a, da, common)
    b = _geom_aabb(model_b, db, common)
    max_minmax = 0.0
    max_center = 0.0
    for n in common:
        amn, amx, ac = map(np.asarray, (a[n]["min"], a[n]["max"], a[n]["center"]))
        bmn, bmx, bc = map(np.asarray, (b[n]["min"], b[n]["max"], b[n]["center"]))
        max_minmax = max(max_minmax, float(np.max(np.abs(amn - bmn))), float(np.max(np.abs(amx - bmx))))
        max_center = max(max_center, float(np.max(np.abs(ac - bc))))
    return {
        "shared_geoms": len(common),
        "geom_names_identical": names_a == names_b,
        "ngeom_before": int(model_a.ngeom),
        "ngeom_after": int(model_b.ngeom),
        "nbody": [int(model_a.nbody), int(model_b.nbody)],
        "njnt": [int(model_a.njnt), int(model_b.njnt)],
        "nu": [int(model_a.nu), int(model_b.nu)],
        "total_mass_kg": [float(mujoco.mj_getTotalmass(model_a)), float(mujoco.mj_getTotalmass(model_b))],
        "max_aabb_minmax_delta_mm": float(max_minmax * 1000.0),
        "max_aabb_center_delta_mm": float(max_center * 1000.0),
        "zero_pose_visual_geometry_identical": bool(max_minmax < 1e-5),
    }


def _render_one(model_path: pathlib.Path, out_png: pathlib.Path, yaw_deg: float, view: dict) -> None:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")])
    data.qpos[:] = 0.0
    data.qpos[qadr] = math.radians(yaw_deg)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = view["lookat"]
    cam.distance = view["distance"]
    cam.azimuth = view["azimuth"]
    cam.elevation = view["elevation"]
    renderer = mujoco.Renderer(model, height=view["height"], width=view["width"])
    renderer.update_scene(data, camera=cam)
    rgb = renderer.render()
    renderer.close()
    Image.fromarray(rgb).save(out_png)


def _draw_centered_crosshair(img: Image.Image) -> Image.Image:
    """Top view is aimed exactly at the true axis; mark image centre with a small reticle."""
    out = img.copy()
    d = ImageDraw.Draw(out)
    cx, cy = out.width // 2, out.height // 2
    d.line([(cx - 26, cy), (cx + 26, cy)], fill=(255, 40, 200), width=3)
    d.line([(cx, cy - 26), (cx, cy + 26)], fill=(255, 40, 200), width=3)
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], outline=(255, 40, 200), width=3)
    return out


def _contact_sheet(
    before_files: dict[float, pathlib.Path],
    after_files: dict[float, pathlib.Path],
    angles: list[float],
    out_png: pathlib.Path,
    title: str,
    row_labels: tuple[str, str],
    reticle: bool = False,
) -> None:
    cell_w, cell_h = 640, 520
    left_w, top_h, row_label_h = 230, 112, 44
    sheet = Image.new("RGB", (left_w + cell_w * len(angles), top_h + (cell_h + row_label_h) * 2), (18, 22, 30))
    d = ImageDraw.Draw(sheet)
    f_title, f_sub, f_col, f_row = _font(34), _font(18), _font(25), _font(22)
    d.text((24, 16), title, fill=(235, 241, 250), font=f_title)
    if reticle:
        d.text((24, 58), "洋红十字 = 真实 yaw 轴心 (0,0) 的垂直投影", fill=(240, 130, 220), font=f_sub)
    for ci, deg in enumerate(angles):
        x = left_w + ci * cell_w
        label = f"yaw {deg:+.0f}°" if deg else "yaw 0°"
        d.text((x + 18, top_h - 32), label, fill=(185, 220, 255), font=f_col)
    for ri, (label, files) in enumerate(zip(row_labels, (before_files, after_files))):
        y0 = top_h + ri * (cell_h + row_label_h)
        d.rectangle([0, y0, left_w - 1, y0 + cell_h], fill=(29, 36, 48))
        words = label.split("\n")
        for wi, text in enumerate(words):
            fnt = f_row if wi == 0 else f_sub
            color = (255, 190, 150) if ri == 0 else (145, 240, 185)
            d.text((16, y0 + 26 + wi * 34), text, fill=color, font=fnt)
        for ci, deg in enumerate(angles):
            x = left_w + ci * cell_w
            im = Image.open(files[deg]).convert("RGB")
            if im.size != (cell_w, cell_h):
                im = im.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            if reticle:
                im = _draw_centered_crosshair(im)
            sheet.paste(im, (x, y0))
            d.rectangle([x, y0, x + cell_w - 1, y0 + cell_h - 1], outline=(70, 82, 100), width=1)
    sheet.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-xml", type=pathlib.Path, default=DEFAULT_BEFORE)
    ap.add_argument("--after-xml", type=pathlib.Path, default=DEFAULT_AFTER)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--angles", default="-90,0,60,180")
    args = ap.parse_args()
    angles = [float(x) for x in args.angles.split(",") if x.strip()]
    out_dir: pathlib.Path = args.out_dir
    before_dir, after_dir = out_dir / "before", out_dir / "after"
    before_dir.mkdir(parents=True, exist_ok=True)
    after_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        # kinematic comparison on un-lit XMLs
        b_kin = _materialized_xml(args.before_xml, tdir / "before_kin.xml", for_render=False)
        a_kin = _materialized_xml(args.after_xml, tdir / "after_kin.xml", for_render=False)
        mb = mujoco.MjModel.from_xml_path(str(b_kin))
        ma = mujoco.MjModel.from_xml_path(str(a_kin))
        geom_cmp = _zero_pose_compare(mb, ma)
        (tdir / "tb").mkdir(exist_ok=True)
        (tdir / "ta").mkdir(exist_ok=True)
        traj_b = _trajectory(args.before_xml, tdir / "tb", angles)
        traj_a = _trajectory(args.after_xml, tdir / "ta", angles)

        # render materialized lit copies
        b_render = _materialized_xml(args.before_xml, tdir / "before_render.xml", for_render=True)
        a_render = _materialized_xml(args.after_xml, tdir / "after_render.xml", for_render=True)
        # 4:3 cells (640x520): top-down centered exactly on true yaw axis (0,0,0.035)
        views = {
            "top": dict(
                azimuth=0.0,
                elevation=-89.0,
                distance=0.62,
                lookat=(0.0, 0.0, 0.035),
                width=640,
                height=520,
            ),
            "front": dict(
                azimuth=0.0,
                elevation=-3.0,
                distance=0.72,
                lookat=(0.0, 0.0, 0.075),
                width=640,
                height=520,
            ),
        }
        for vname, view in views.items():
            b_files, a_files = {}, {}
            for deg in angles:
                tag = f"yaw_{int(deg):+d}".replace("+", "p").replace("-", "m")
                bp = before_dir / f"{vname}_{tag}_before.png"
                ap_ = after_dir / f"{vname}_{tag}_after.png"
                _render_one(b_render, bp, deg, view)
                _render_one(a_render, ap_, deg, view)
                b_files[deg], a_files[deg] = bp, ap_
            title = (
                "云台 yaw 轴修正前后对比 · 俯视图（真实 MuJoCo 渲染）"
                if vname == "top"
                else "云台 yaw 轴修正前后对比 · 前视图（真实 MuJoCo 渲染）"
            )
            _contact_sheet(
                b_files,
                a_files,
                angles,
                out_dir / f"compare_{vname}_before_after.png",
                title=title,
                row_labels=(
                    "修正前 BEFORE\n旧轴 x=-27.304 mm\n底座绕整车中心画圈",
                    "修正后 AFTER\n真实轴心 x=0, y=0\n绕座圈中心原地旋转",
                ),
                reticle=(vname == "top"),
            )
            print("[verify] sheet", out_dir / f"compare_{vname}_before_after.png", flush=True)

    report = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "before_xml": str(args.before_xml),
        "after_xml": str(args.after_xml),
        "angles_deg": angles,
        "true_yaw_axis_base_frame_m": [0.0, 0.0, 0.035],
        "legacy_placement_origin_m": [-0.027303848266601562, 0.0, 0.035],
        "zero_pose_geometry_compare": geom_cmp,
        "before_trajectory": traj_b,
        "after_trajectory": traj_a,
        "expected_old_orbit_radius_mm": 27.303848266601562,
        "rendered_sheets": {
            "top": str(out_dir / "compare_top_before_after.png"),
            "front": str(out_dir / "compare_front_before_after.png"),
        },
    }
    (out_dir / "yaw_axis_validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "geom_identical": geom_cmp["zero_pose_visual_geometry_identical"],
        "max_aabb_delta_mm": geom_cmp["max_aabb_minmax_delta_mm"],
        "before_orbit_radius_mm": traj_b["orbit_fit_radius_mm"],
        "before_max_disp_mm": traj_b["max_seat_center_displacement_mm"],
        "before_max_radius_mm": traj_b["max_seat_center_radius_from_true_axis_mm"],
        "after_orbit_radius_mm": traj_a["orbit_fit_radius_mm"],
        "after_max_disp_mm": traj_a["max_seat_center_displacement_mm"],
        "after_max_radius_mm": traj_a["max_seat_center_radius_from_true_axis_mm"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()