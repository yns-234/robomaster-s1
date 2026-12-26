# -*- coding: utf-8 -*-
"""
headless 自检（trap_road 子模块）。

只做编译 / 几何数值自检，不打开任何桌面可视窗口，不做 GPU 渲染。
产物：同目录 ``selfcheck_trap_road.json``。

检查项：
  1. 最小场景（floor plane + 本模块 geoms/assets）编译成功（mujoco headless）；
  2. geom 清单与世界 AABB（由本地顶点/盒体几何换算，不依赖模型 mesh 包围球半径）；
  3. 悬空检查：z_min ≤ 1e-6 或与其它静态 geom AABB 相接/相交；
  4. 碰撞属性：contype=1 / conaffinity=1 / margin=0；
  5. 战场范围检查：AABB 落在 x∈[-14,14]、y∈[-7.5,7.5]；
  6. 与中央高地（x∈[-4.465,4.465]、y∈[-3.87,3.87]）2D AABB 不重叠；
  7. mesh 闭合性：面索引合法、体积为正、边流形（每条边 ≥2 面）。
"""

import json
import sys
import importlib.util
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = ROOT / "spec" / "field_spec.json"
OUT_JSON = HERE / "selfcheck_trap_road.json"

FIELD_X = (-14.0, 14.0)
FIELD_Y = (-7.5, 7.5)
CENTRAL = {"x": (-4.465, 4.465), "y": (-3.87, 3.87)}


def _load_module():
    spec_mod = importlib.util.spec_from_file_location(
        "module_trap_road", HERE / "module_trap_road.py")
    mod = importlib.util.module_from_spec(spec_mod)
    sys.modules["module_trap_road"] = mod
    spec_mod.loader.exec_module(mod)
    return mod


def _mesh_volume(verts, faces):
    v = np.array(verts, dtype=float)
    vol = 0.0
    for f in faces:
        a, b, c = v[f[0]], v[f[1]], v[f[2]]
        vol += np.dot(a, np.cross(b, c)) / 6.0
    return float(vol)


def _edge_manifold(verts, faces):
    edge_count = {}
    for f in faces:
        for i in range(3):
            a, b = f[i], f[(i + 1) % 3]
            e = (min(a, b), max(a, b))
            edge_count[e] = edge_count.get(e, 0) + 1
    bad = [e for e, n in edge_count.items() if n < 2]
    return len(bad) == 0, len(edge_count), bad


def _aabb_at(local_aabb, pos):
    (x0, y0, z0), (x1, y1, z1) = local_aabb
    px, py, pz = pos
    return [round(x0 + px, 5), round(y0 + py, 5), round(z0 + pz, 5)], \
           [round(x1 + px, 5), round(y1 + py, 5), round(z1 + pz, 5)]


def main() -> int:
    mod = _load_module()
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    res = mod.emit(spec)
    assets, geoms = res["assets"], res["geoms"]

    mods = spec["modules"]
    trap_r = mods["trap_high_red"]
    trap_b = mods["trap_high_blue"]
    road = mods["road_zone"]
    fly = mods["fly_ramp"]

    # 本地几何 AABB 复算（与 module 内构造函数一致）
    _, _, trap_aabb = mod.trap_frustum(
        trap_r["size_xy"][0], trap_r["size_xy"][1], trap_r["height"],
        43.0, 10.0, 20.0)
    _, _, bump_aabb = mod.road_bump(
        road["bumps"]["spacing"], road["size_xy"][1] / 2.0 - 0.15,
        road["bumps"]["height"])
    _, _, fly_aabb, _ = mod.fly_ramp_prism(
        fly["size_xy"][0], fly["size_xy"][1], fly["platform_h"],
        fly["height"], fly["slope_len"], fly["slope_deg"])

    deck_h = road["height"]
    local_rows = []
    local_rows.append(("trap_red_frustum", trap_aabb,
                       [trap_r["center"][0], trap_r["center"][1], 0.0]))
    local_rows.append(("trap_blue_frustum", trap_aabb,
                       [trap_b["center"][0], trap_b["center"][1], 0.0]))
    local_rows.append(("road_deck",
                       ((-road["size_xy"][0] / 2, -road["size_xy"][1] / 2, -deck_h / 2.0),
                        ( road["size_xy"][0] / 2,  road["size_xy"][1] / 2, deck_h / 2.0)),
                       [road["center"][0], road["center"][1], deck_h / 2.0]))
    n_b = road["bumps"]["count"]
    for i in range(n_b):
        xi = road["center"][0] + (i - (n_b - 1) / 2.0) * road["bumps"]["spacing"]
        local_rows.append((f"road_bump_{i:02d}", bump_aabb,
                           [xi, road["center"][1], deck_h]))
    local_rows.append(("flyramp_body", fly_aabb,
                       [fly["center"][0], fly["center"][1], 0.0]))

    xml = f"""
<mujoco model="trap_road_selfcheck">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <asset>
{chr(10).join(assets)}
  </asset>
  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" size="25 25 0.1" contype="1" conaffinity="1"
          friction="0.9 0.005 0.0001" rgba="0.74 0.77 0.80 1"/>
{chr(10).join(geoms)}
  </worldbody>
</mujoco>
"""

    report = {"compile": {"ok": False}, "geoms": [], "mesh_checks": [],
              "checks": {}, "pass": False}

    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        report["compile"]["ok"] = True
        report["compile"]["ngeom_total"] = int(model.ngeom)
    except Exception as e:  # noqa: BLE001
        report["compile"]["error"] = repr(e)
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print("[selfcheck] COMPILE FAILED:", repr(e))
        return 1

    # 模型侧属性（按名匹配）
    model_props = {}
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
        if name == "floor":
            continue
        model_props[name] = {
            "contype": int(model.geom_contype[i]),
            "conaffinity": int(model.geom_conaffinity[i]),
            "margin": float(model.geom_margin[i]),
            "friction": [round(float(v), 5) for v in model.geom_friction[i]],
            "pos_model": [round(float(v), 5) for v in data.geom_xpos[i]],
        }

    rows = []
    for name, laabb, pos in local_rows:
        amin, amax = _aabb_at(laabb, pos)
        mp = model_props[name]
        rows.append({
            "name": name,
            "pos": [round(float(v), 5) for v in pos],
            "aabb_min": amin,
            "aabb_max": amax,
            "contype": mp["contype"],
            "conaffinity": mp["conaffinity"],
            "margin": mp["margin"],
            "friction": mp["friction"],
            "model_xpos": mp["pos_model"],
        })

    def rests(r, others):
        if r["aabb_min"][2] <= 1e-6:
            return True, "z_min<=0"
        for o in others:
            if o["name"] == r["name"]:
                continue
            x_over = r["aabb_min"][0] < o["aabb_max"][0] - 1e-6 and \
                     r["aabb_max"][0] > o["aabb_min"][0] + 1e-6
            y_over = r["aabb_min"][1] < o["aabb_max"][1] - 1e-6 and \
                     r["aabb_max"][1] > o["aabb_min"][1] + 1e-6
            z_touch = o["aabb_max"][2] >= r["aabb_min"][2] - 1e-6 and \
                      o["aabb_min"][2] <= r["aabb_max"][2] + 1e-6
            if x_over and y_over and z_touch:
                return True, f"rests_on:{o['name']}"
        return False, "floating"

    def in_field(r):
        return (r["aabb_min"][0] >= FIELD_X[0] - 1e-6 and
                r["aabb_max"][0] <= FIELD_X[1] + 1e-6 and
                r["aabb_min"][1] >= FIELD_Y[0] - 1e-6 and
                r["aabb_max"][1] <= FIELD_Y[1] + 1e-6)

    def overlaps_central(r):
        x_over = r["aabb_min"][0] < CENTRAL["x"][1] and r["aabb_max"][0] > CENTRAL["x"][0]
        y_over = r["aabb_min"][1] < CENTRAL["y"][1] and r["aabb_max"][1] > CENTRAL["y"][0]
        return x_over and y_over

    for r in rows:
        ok, why = rests(r, rows)
        r["supported"] = ok
        r["support_note"] = why
        r["in_field"] = in_field(r)
        r["central_overlap"] = overlaps_central(r)
        r["contype_ok"] = r["contype"] == 1 and r["conaffinity"] == 1
        r["margin_ok"] = abs(r["margin"]) < 1e-9

    # mesh 闭合性复核
    trap_v, trap_f, _ = mod.trap_frustum(
        trap_r["size_xy"][0], trap_r["size_xy"][1], trap_r["height"],
        43.0, 10.0, 20.0)
    bump_v, bump_f, _ = mod.road_bump(
        road["bumps"]["spacing"], road["size_xy"][1] / 2.0 - 0.15,
        road["bumps"]["height"])
    fly_v, fly_f, _, _ = mod.fly_ramp_prism(
        fly["size_xy"][0], fly["size_xy"][1], fly["platform_h"],
        fly["height"], fly["slope_len"], fly["slope_deg"])
    for label, (verts, faces) in [
        ("trap_frustum", (trap_v, trap_f)),
        ("road_bump", (bump_v, bump_f)),
        ("fly_ramp", (fly_v, fly_f)),
    ]:
        vol = _mesh_volume(verts, faces)
        manifold, n_edges, bad = _edge_manifold(verts, faces)
        idx_ok = all(0 <= f[k] < len(verts) for f in faces for k in range(3))
        report["mesh_checks"].append({
            "mesh": label,
            "n_verts": len(verts), "n_faces": len(faces),
            "volume_m3": round(vol, 6),
            "index_valid": idx_ok,
            "edge_manifold": manifold,
            "n_edges": n_edges,
            "bad_edges": bad,
            "closed": idx_ok and vol > 0 and manifold,
        })

    checks = {
        "compile": report["compile"]["ok"],
        "all_contype_ok": all(r["contype_ok"] for r in rows),
        "all_margin_ok": all(r["margin_ok"] for r in rows),
        "all_supported": all(r["supported"] for r in rows),
        "all_in_field": all(r["in_field"] for r in rows),
        "no_central_overlap": all(not r["central_overlap"] for r in rows),
        "all_mesh_closed": all(m["closed"] for m in report["mesh_checks"]),
        "geom_count": len(rows),
    }
    report["geoms"] = rows
    report["checks"] = checks
    report["pass"] = all(checks.values())

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[selfcheck] pass={report['pass']} geoms={len(rows)} "
          f"checks={checks}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
