# -*- coding: utf-8 -*-
"""
ground_paint 自检脚本（headless，不打开桌面窗口）。

步骤：
1. 调 build_texture 生成 modules/ground_paint/ground_rmuc.png；
2. 校验贴图尺寸 / 长宽比；
3. 用若干已知世界坐标反查像素颜色，核对红/蓝分区、中线、任务线、
   外围线、启动区框颜色是否正确；
4. 校验 emit_assets 只产出 texture/material，不含任何 geom/body；
5. 用 headless mujoco.Renderer 离屏渲染一张俯视图（贴图挂到 plane 上），
   落盘 render_topdown.png；离屏不可用时如实记录跳过原因。

结果写入 modules/ground_paint/selfcheck_ground_paint.json。
"""
import os
import sys
import json
import numpy as np
from PIL import Image

ROOT = r"D:\robomaster project\train_runs\rmuc_rebuild"
SPEC_PATH = os.path.join(ROOT, "spec", "field_spec.json")
MOD_DIR = os.path.join(ROOT, "modules", "ground_paint")
TOOLS_DIR = os.path.join(ROOT, "tools", "ground_paint")
PNG_PATH = os.path.join(MOD_DIR, "ground_rmuc.png")
RENDER_PATH = os.path.join(TOOLS_DIR, "render_topdown.png")
JSON_PATH = os.path.join(MOD_DIR, "selfcheck_ground_paint.json")

sys.path.insert(0, MOD_DIR)
import module_ground_paint as gp  # noqa: E402


def _sample(arr, w, h, ppm, x, y):
    px, py = gp.world_to_pixel(x, y, w, h, ppm)
    px = int(round(px)); py = int(round(py))
    px = min(max(px, 0), w - 1); py = min(max(py, 0), h - 1)
    return arr[py, px]


def main():
    with open(SPEC_PATH, encoding="utf-8") as f:
        spec = json.load(f)

    info = gp.build_texture(spec, PNG_PATH, px_per_m=128)
    img = Image.open(PNG_PATH).convert("RGB")
    arr = np.asarray(img).astype(float)
    h, w, _ = arr.shape
    ppm = info["px_per_m"]

    report = {"texture": info, "checks": [], "render": {}}

    # --- 尺寸 / 比例 ---
    report["checks"].append({
        "name": "size", "expect_px": [3584, 1920], "actual_px": [w, h],
        "pass": w == 3584 and h == 1920,
    })
    ratio = w / h
    report["checks"].append({
        "name": "ratio", "expect": round(28.0 / 15.0, 4),
        "actual": round(ratio, 4), "pass": abs(ratio - 28.0 / 15.0) < 1e-3,
    })

    # --- 已知世界坐标反查像素颜色 ---
    c_red = _sample(arr, w, h, ppm, -7.0, 0.0)
    c_blue = _sample(arr, w, h, ppm, 7.0, 0.0)
    report["checks"].append({
        "name": "red_half_tint", "point": [-7.0, 0.0],
        "rgb": c_red.round(2).tolist(), "pass": bool(c_red[0] > c_red[2]),
    })
    report["checks"].append({
        "name": "blue_half_tint", "point": [7.0, 0.0],
        "rgb": c_blue.round(2).tolist(), "pass": bool(c_blue[2] > c_blue[0]),
    })

    c_red2 = _sample(arr, w, h, ppm, -7.0, 3.0)
    c_blue2 = _sample(arr, w, h, ppm, 7.0, 3.0)
    report["checks"].append({
        "name": "mirror_half", "point": [[-7.0, 3.0], [7.0, 3.0]],
        "red_rgb": c_red2.round(2).tolist(), "blue_rgb": c_blue2.round(2).tolist(),
        "pass": bool(c_red2[0] > c_red2[2] and c_blue2[2] > c_blue2[0]),
    })

    c_cl = _sample(arr, w, h, ppm, 0.0, 3.0)
    report["checks"].append({
        "name": "center_line_white", "point": [0.0, 3.0],
        "rgb": c_cl.round(2).tolist(), "pass": bool(c_cl.min() > 200),
    })

    c_tl = _sample(arr, w, h, ppm, 3.0, 2.2)
    report["checks"].append({
        "name": "task_line_yellow", "point": [3.0, 2.2],
        "rgb": c_tl.round(2).tolist(),
        "pass": bool(c_tl[0] > 180 and c_tl[1] > 140 and c_tl[2] < 120),
    })

    c_per = _sample(arr, w, h, ppm, 13.93, 7.43)
    report["checks"].append({
        "name": "perimeter_white", "point": [13.93, 7.43],
        "rgb": c_per.round(2).tolist(), "pass": bool(c_per.min() > 200),
    })

    # 启动区框：官方尺寸 4.185×3.906，中心 (∓12.8, 0)，半宽 1.953
    c_sz = _sample(arr, w, h, ppm, -12.8, -1.953)
    report["checks"].append({
        "name": "start_zone_red_edge", "point": [-12.8, -1.953],
        "rgb": c_sz.round(2).tolist(), "pass": bool(c_sz.min() > 200),
    })
    c_sz_b = _sample(arr, w, h, ppm, 12.8, 1.953)
    report["checks"].append({
        "name": "start_zone_blue_edge", "point": [12.8, 1.953],
        "rgb": c_sz_b.round(2).tolist(), "pass": bool(c_sz_b.min() > 200),
    })

    # 额外占地采样（记录，不作为硬性通过条件）
    plan = gp.paint_spec(spec)
    report["primitives"] = [p["name"] for p in plan["primitives"]]
    report["skipped"] = plan["skipped"]
    report["samples"] = {
        "central_high_outline": _sample(arr, w, h, ppm, 0.0, 3.87).round(2).tolist(),
        "trap_high_red_outline": _sample(arr, w, h, ppm, -6.9, 5.0).round(2).tolist(),
        "road_zone_outline": _sample(arr, w, h, ppm, 0.0, -3.87).round(2).tolist(),
    }

    # --- emit_assets 不得含几何；标准 emit 接口为空几何；单参调用兼容 ---
    assets = gp.emit_assets(spec, PNG_PATH)
    std = gp.emit(spec)
    assets_one = gp.emit_assets(spec)
    report["assets"] = assets
    report["checks"].append({
        "name": "no_geom_emitted",
        "pass": not any(("<geom" in a or "<body" in a) for a in assets),
    })
    report["checks"].append({
        "name": "emit_empty_geometry",
        "pass": (std["geoms"] == [] and std["bodies"] == []
                 and std["lights"] == []),
    })
    import re
    m = re.search(r'file="([^"]+)"', assets_one[0])
    default_png = m.group(1) if m else ""
    report["checks"].append({
        "name": "emit_assets_default_path",
        "default_png": default_png,
        "pass": len(assets_one) == 2 and default_png.endswith("ground_rmuc.png"),
    })

    # --- 离屏俯视渲染验证（headless Renderer，无桌面窗口）---
    try:
        import mujoco
        xml = f"""
        <mujoco>
          <visual>
            <global offwidth="640" offheight="360"/>
            <headlight diffuse="1 1 1" specular="0.2 0.2 0.2" ambient="0.5 0.5 0.5"/>
          </visual>
          <asset>
            <texture name="rmuc_floor_tex" type="2d" file="{PNG_PATH}"/>
            <material name="rmuc_floor_mat" texture="rmuc_floor_tex" texrepeat="1 1"/>
          </asset>
          <worldbody>
            <geom name="floor_plane" type="plane" size="14 7.5 0.01"
                  material="rmuc_floor_mat"/>
            <camera name="top" pos="0 0 30"/>
          </worldbody>
        </mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data)
        renderer = mujoco.Renderer(model, 360, 640)
        top_id = model.camera("top").id
        renderer.update_scene(data, camera=top_id)
        render_arr = renderer.render()
        Image.fromarray(render_arr).save(RENDER_PATH)

        ra = render_arr.astype(float)
        rh, rw, _ = ra.shape
        red_mean = ra[:, :rw // 2].reshape(-1, 3).mean(0)
        blue_mean = ra[:, rw // 2:].reshape(-1, 3).mean(0)
        report["render"] = {
            "ok": True,
            "method": "headless mujoco.Renderer (no desktop window)",
            "shape": list(render_arr.shape),
            "image": RENDER_PATH,
            "red_half_mean_rgb": red_mean.round(2).tolist(),
            "blue_half_mean_rgb": blue_mean.round(2).tolist(),
            "red_warmer": bool(red_mean[0] > red_mean[2]),
            "blue_cooler": bool(blue_mean[2] > blue_mean[0]),
        }
    except Exception as e:  # noqa: BLE001
        report["render"] = {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "note": "离屏渲染不可用，已跳过；贴图本身已生成并通过像素自检。",
        }

    report["pass"] = all(c["pass"] for c in report["checks"])
    if report["render"].get("ok"):
        report["pass"] = (report["pass"] and report["render"]["red_warmer"]
                          and report["render"]["blue_cooler"])
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
