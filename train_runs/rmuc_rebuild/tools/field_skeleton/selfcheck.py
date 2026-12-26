# -*- coding: utf-8 -*-
"""
field_skeleton 自检脚本（headless，不打开桌面窗口）。

步骤：
1. 读 spec/field_spec.json，调 modules/field_skeleton/module_field_skeleton.emit(spec)；
2. 拼最小场景（floor plane + 本模块 geoms + lights），用 mujoco.MjModel.from_xml_string
   headless 编译并 mj_forward；
3. 实测每个实体 geom 的世界 AABB，核对：
   - 围挡内表面精确位于 x=±14.0 / y=±7.5，顶高 2.4 m，底部落地 z=0；
   - 灯带位置/高度/径向边界，红蓝色值与 spec 一致；
   - 全部实体 contype=1 conaffinity=1、margin=0；
   - 无悬空（z_min≤1e-6 或与其它静态 geom AABB 相交）；
   - 战场内部净空 (-14,14)×(-7.5,7.5) 内无任何骨架 geom；
   - 灯光仅为 <light>，无发光几何体冒充；启动区未 emit 任何 geom。

结果写入 modules/field_skeleton/selfcheck_field_skeleton.json。
"""
import os
import sys
import json
import importlib.util

ROOT = r"D:\robomaster project\train_runs\rmuc_rebuild"
SPEC_PATH = os.path.join(ROOT, "spec", "field_spec.json")
MOD_DIR = os.path.join(ROOT, "modules", "field_skeleton")
MOD_PATH = os.path.join(MOD_DIR, "module_field_skeleton.py")
JSON_PATH = os.path.join(MOD_DIR, "selfcheck_field_skeleton.json")

sys.path.insert(0, MOD_DIR)
spec_mod = importlib.util.spec_from_file_location("module_field_skeleton", MOD_PATH)
mod = importlib.util.module_from_spec(spec_mod)
spec_mod.loader.exec_module(mod)

EPS = 1e-6


def _aabb(pos, half):
    return {
        "min": [pos[i] - half[i] for i in range(3)],
        "max": [pos[i] + half[i] for i in range(3)],
    }


def _overlap(a, b):
    for i in range(3):
        if a["max"][i] <= b["min"][i] + EPS or b["max"][i] <= a["min"][i] + EPS:
            return False
    return True


def main():
    with open(SPEC_PATH, encoding="utf-8") as f:
        spec = json.load(f)

    field = spec["field"]
    lx = float(field["len_x"]); ly = float(field["wid_y"])
    h = float(field["fence_h"]); t = float(field["fence_t"])
    strip = field["light_strip"]
    sh = float(strip["height"]); st = float(strip["thickness"])
    hx, hy = lx / 2.0, ly / 2.0

    res = mod.emit(spec)
    geoms_xml = res["geoms"]
    lights_xml = res["lights"]

    xml = f"""
<mujoco model="field_skeleton_selfcheck">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="25 25 0.1" contype="1" conaffinity="1"
          friction="1.0 0.005 0.0001"/>
{chr(10).join(geoms_xml)}
{chr(10).join(lights_xml)}
  </worldbody>
</mujoco>
"""

    report = {"module": "field_skeleton", "checks": [], "geoms": [], "lights": []}

    # --- 1) 编译 ---
    compile_ok = True
    compile_error = ""
    try:
        import mujoco
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as e:  # noqa: BLE001
        compile_ok = False
        compile_error = f"{type(e).__name__}: {e}"

    report["checks"].append({
        "name": "compile_headless",
        "pass": compile_ok,
        "error": compile_error,
        "note": "MjModel.from_xml_string + mj_forward，无桌面窗口、无 GPU 渲染",
    })

    if not compile_ok:
        report["pass"] = False
        with open(JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    # --- 2) 实体 geom 清单与 AABB ---
    import numpy as np
    entity = []
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
        if name == "floor":
            continue
        gtype = int(model.geom_type[i])
        pos = [float(v) for v in data.geom_xpos[i]]
        half = [float(v) for v in model.geom_size[i]]
        aabb = _aabb(pos, half)
        entity.append({
            "name": name, "type": gtype, "pos": pos, "half": half, "aabb": aabb,
            "contype": int(model.geom_contype[i]),
            "conaffinity": int(model.geom_conaffinity[i]),
            "margin": float(model.geom_margin[i]),
            "friction": [float(v) for v in model.geom_friction[i]],
        })

    report["ngeom_entity"] = len(entity)
    report["checks"].append({
        "name": "geom_count",
        "expect": 10,
        "actual": len(entity),
        "pass": len(entity) == 10,
        "note": "4 面围挡 + 6 段灯带（2 端墙整段 + 4 长边半段）",
    })

    by_name = {e["name"]: e for e in entity}

    # --- 3) 围挡内表面 / 高度 / 落地 ---
    # 期望边界（解析推导）
    expect_fence = {
        "fence_west":   {"x": [-hx - t, -hx], "y": [-hy - t, hy + t], "z": [0.0, h]},
        "fence_east":   {"x": [hx, hx + t],    "y": [-hy - t, hy + t], "z": [0.0, h]},
        "fence_south":  {"x": [-hx - t, hx + t], "y": [-hy - t, -hy], "z": [0.0, h]},
        "fence_north":  {"x": [-hx - t, hx + t], "y": [hy, hy + t],  "z": [0.0, h]},
    }
    axis = ["x", "y", "z"]
    for fname, exp in expect_fence.items():
        e = by_name.get(fname)
        ok = e is not None
        detail = {}
        if e:
            a = e["aabb"]
            for ai, ax in enumerate(axis):
                lo_ok = abs(a["min"][ai] - exp[ax][0]) < EPS
                hi_ok = abs(a["max"][ai] - exp[ax][1]) < EPS
                detail[ax] = {"min": round(a["min"][ai], 4), "max": round(a["max"][ai], 4),
                              "expect_min": exp[ax][0], "expect_max": exp[ax][1],
                              "pass": lo_ok and hi_ok}
                ok = ok and lo_ok and hi_ok
        report["checks"].append({
            "name": f"fence_bounds_{fname}", "pass": bool(ok), "bounds": detail,
        })

    # 内侧净空面精确值（任务硬性要求）
    inner_expect = {
        "fence_west":  ("x", "max", -hx),
        "fence_east":  ("x", "min", hx),
        "fence_south": ("y", "max", -hy),
        "fence_north": ("y", "min", hy),
    }
    for fname, (ax, side, val) in inner_expect.items():
        e = by_name.get(fname)
        actual = e["aabb"][side][axis.index(ax)] if e else None
        ok = e is not None and abs(actual - val) < EPS
        report["checks"].append({
            "name": f"fence_inner_face_{fname}",
            "axis": ax, "side": side, "expect": val, "actual": round(actual, 6) if actual is not None else None,
            "pass": bool(ok),
        })

    # 围挡顶高 2.4 / 落地 z=0
    for fname in expect_fence:
        e = by_name.get(fname)
        ok = e is not None and abs(e["aabb"]["max"][2] - h) < EPS and e["aabb"]["min"][2] <= EPS
        report["checks"].append({
            "name": f"fence_grounded_{fname}",
            "expect_z_min": 0.0, "expect_z_max": h,
            "actual_z_min": round(e["aabb"]["min"][2], 6) if e else None,
            "actual_z_max": round(e["aabb"]["max"][2], 6) if e else None,
            "pass": bool(ok),
        })

    # --- 4) 灯带边界 / 色值 ---
    strip_z0, strip_z1 = h - sh, h
    expect_strip = {
        "lightstrip_west_red":  {"x": [-hx - st, -hx], "y": [-hy - t, hy + t], "red": True},
        "lightstrip_east_blue": {"x": [hx, hx + st],   "y": [-hy - t, hy + t], "red": False},
        "lightstrip_north_red": {"x": [-hx, 0.0],      "y": [hy, hy + st],     "red": True},
        "lightstrip_north_blue": {"x": [0.0, hx],      "y": [hy, hy + st],     "red": False},
        "lightstrip_south_red": {"x": [-hx, 0.0],      "y": [-hy - st, -hy],   "red": True},
        "lightstrip_south_blue": {"x": [0.0, hx],      "y": [-hy - st, -hy],   "red": False},
    }
    for sname, exp in expect_strip.items():
        e = by_name.get(sname)
        ok = e is not None
        detail = {}
        if e:
            a = e["aabb"]
            detail["x"] = {"min": round(a["min"][0], 4), "max": round(a["max"][0], 4),
                           "expect": exp["x"], "pass": abs(a["min"][0] - exp["x"][0]) < EPS
                           and abs(a["max"][0] - exp["x"][1]) < EPS}
            detail["y"] = {"min": round(a["min"][1], 4), "max": round(a["max"][1], 4),
                           "expect": exp["y"], "pass": abs(a["min"][1] - exp["y"][0]) < EPS
                           and abs(a["max"][1] - exp["y"][1]) < EPS}
            detail["z"] = {"min": round(a["min"][2], 4), "max": round(a["max"][2], 4),
                           "expect": [strip_z0, strip_z1],
                           "pass": abs(a["min"][2] - strip_z0) < EPS and abs(a["max"][2] - strip_z1) < EPS}
            ok = detail["x"]["pass"] and detail["y"]["pass"] and detail["z"]["pass"]
        report["checks"].append({"name": f"strip_bounds_{sname}", "pass": bool(ok), "bounds": detail})

    # 灯带色值（从编译后 geom 的 rgba 读回）
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if name in expect_strip:
            rgba = [round(float(v), 4) for v in model.geom_rgba[i]]
            exp_rgba = strip["red_rgba"] if expect_strip[name]["red"] else strip["blue_rgba"]
            ok = all(abs(rgba[k] - float(exp_rgba[k])) < EPS for k in range(4))
            report["checks"].append({
                "name": f"strip_rgba_{name}", "actual": rgba, "expect": exp_rgba, "pass": bool(ok),
            })

    # --- 5) 碰撞属性 / margin ---
    for e in entity:
        ok = e["contype"] == 1 and e["conaffinity"] == 1 and abs(e["margin"]) < EPS
        report["checks"].append({
            "name": f"collision_attr_{e['name']}",
            "contype": e["contype"], "conaffinity": e["conaffinity"], "margin": e["margin"],
            "pass": bool(ok),
        })

    # --- 6) 悬空检查：z_min≤1e-6 或与其它实体静态 geom AABB 相交 ---
    for e in entity:
        grounded = e["aabb"]["min"][2] <= EPS
        touches = any(e["name"] != o["name"] and _overlap(e["aabb"], o["aabb"]) for o in entity)
        ok = grounded or touches
        report["checks"].append({
            "name": f"no_floating_{e['name']}",
            "z_min": round(e["aabb"]["min"][2], 6),
            "grounded": bool(grounded), "touches_other": bool(touches), "pass": bool(ok),
        })

    # --- 7) 战场内部净空：实体 AABB 不得进入 (-14,14)×(-7.5,7.5) ---
    interior = {"min": [-hx, -hy, 0.0], "max": [hx, hy, h]}
    for e in entity:
        intrude = (_overlap(e["aabb"], interior))
        # 共面边界不算侵入：仅当 AABB 严格越过边界进入开区间才算
        a = e["aabb"]
        strict = (a["min"][0] < hx - EPS and a["max"][0] > -hx + EPS
                  and a["min"][1] < hy - EPS and a["max"][1] > -hy + EPS)
        report["checks"].append({
            "name": f"interior_clearance_{e['name']}",
            "aabb_min": [round(v, 4) for v in a["min"]],
            "aabb_max": [round(v, 4) for v in a["max"]],
            "intrudes_interior": bool(strict), "pass": bool(not strict),
        })

    # --- 8) 灯光：仅 <light>，不含 geom/body ---
    light_ok = len(lights_xml) == 3 and all("<light" in s and "<geom" not in s and "<body" not in s
                                            for s in lights_xml)
    report["lights"] = lights_xml
    report["checks"].append({
        "name": "lights_only_light_tag", "count": len(lights_xml), "pass": bool(light_ok),
        "note": "氛围光仅 MuJoCo <light>，不参与碰撞；无发光几何体冒充灯光",
    })

    # --- 9) 启动区：不得 emit 任何 geom ---
    start_zone_geom = [g for g in geoms_xml if "start_zone" in g.lower()]
    report["checks"].append({
        "name": "start_zone_paint_only",
        "emitted_geoms": len(start_zone_geom),
        "pass": len(start_zone_geom) == 0,
        "note": "start_zone_red/blue paint_only=true；框线由 ground_paint 模块地面贴图提供",
    })

    # --- 10) 实体清单落盘 ---
    for e in entity:
        report["geoms"].append({
            "name": e["name"], "contype": e["contype"], "conaffinity": e["conaffinity"],
            "margin": e["margin"], "aabb_min": [round(v, 4) for v in e["aabb"]["min"]],
            "aabb_max": [round(v, 4) for v in e["aabb"]["max"]],
        })

    report["pass"] = all(c["pass"] for c in report["checks"])
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[field_skeleton selfcheck] pass={report['pass']} "
          f"ngeom={len(entity)} checks={len(report['checks'])}")
    if not report["pass"]:
        for c in report["checks"]:
            if not c["pass"]:
                print("  FAIL:", c["name"], {k: v for k, v in c.items() if k != "name"})


if __name__ == "__main__":
    main()
