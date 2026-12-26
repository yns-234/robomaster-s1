# -*- coding: utf-8 -*-
"""
run_selfcheck_structures.py
============================
structures 模块 headless 自检脚本（无桌面窗口、无 GPU 渲染）。

检查项（对应 CONTRACT §5 与本任务验收标准）：
  1. 用 emit() 结果拼最小场景（floor plane + 本模块 geoms），MjModel 编译成功；
  2. geom 清单、世界 AABB（box 按旋转矩阵展开，cylinder 按半径/半高）；
  3. 悬空检查：静态 geom z_min ≤ 1e-6，或与另一静态 geom 的 AABB 相交/贴合；
  4. 碰撞属性：contype=1 conaffinity=1，margin=0，接触参数符合 building_shell 推荐值；
  5. 战场范围检查：AABB 落在 x∈[-14,14]、y∈[-7.5,7.5]；
  6. 中央高地不重叠检查：不与 x∈[-4.465,4.465]、y∈[-3.87,3.87]、z∈[0,0.40] 箱体相交；
  7. 无重名 geom。

运行：
  python run_selfcheck_structures.py
产物：selfcheck_structures.json（与本脚本同目录）。
"""

import json
import math
import os
import sys
import importlib.util

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SPEC_PATH = os.path.join(ROOT, "spec", "field_spec.json")
OUT_PATH = os.path.join(HERE, "selfcheck_structures.json")

# 战场范围（CONTRACT §2）
FIELD_X = (-14.0, 14.0)
FIELD_Y = (-7.5, 7.5)
# 中央高地（spec central_high size_xy 8.93 × 7.74，高 0.40）
HIGH_BOX = {"x": (-4.465, 4.465), "y": (-3.87, 3.87), "z": (0.0, 0.40)}

EXPECTED_CONTACT = {
    "contype": 1, "conaffinity": 1, "condim": 3,
    "friction": [0.5, 0.005, 0.0001],
    "solref": [0.008, 1.0],
    "solimp": [0.95, 0.99, 0.001, 0.5, 2],
    "margin": 0.0,
}


def load_module():
    spec_mod = importlib.util.spec_from_file_location(
        "module_structures", os.path.join(HERE, "module_structures.py"))
    mod = importlib.util.module_from_spec(spec_mod)
    sys.modules["module_structures"] = mod
    spec_mod.loader.exec_module(mod)
    return mod


def geom_aabb(data, model, i):
    """返回 geom 世界系 AABB (min[3], max[3])。box 按旋转矩阵展开。"""
    pos = np.array(data.geom_xpos[i])
    size = np.array(model.geom_size[i])
    gtype = int(model.geom_type[i])
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        half = np.abs(data.geom_xmat[i].reshape(3, 3)) @ size
    else:
        half = np.array([size[0], size[0], size[1] if len(size) > 1 else size[0]])
    return (pos - half).tolist(), (pos + half).tolist()


def aabb_overlap(a_min, a_max, b_min, b_max, tol=1e-6):
    for k in range(3):
        if a_max[k] < b_min[k] - tol or b_max[k] < a_min[k] - tol:
            return False
    return True


def main() -> int:
    spec = json.loads(open(SPEC_PATH, encoding="utf-8").read())
    mod = load_module()
    res = mod.emit(spec)
    geoms_xml = "\n".join(res["geoms"])

    xml = f"""
<mujoco model="rmuc_structures_selfcheck">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" size="25 25 0.1" contype="1" conaffinity="1"/>
{geoms_xml}
  </worldbody>
</mujoco>
"""

    report = {"compile_ok": False, "ngeom": 0, "checks": {}, "geoms": [], "pass": False}

    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        report["compile_ok"] = True
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        _write(report)
        return 1

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
             for i in range(model.ngeom)]

    # 重名检查
    dup = sorted({n for n in names if names.count(n) > 1})

    rows = []
    floating = []
    ghost = []
    bad_contact = []
    out_of_field = []
    high_overlap = []

    aabbs = []
    for i in range(model.ngeom):
        if names[i] == "floor":
            continue
        gmin, gmax = geom_aabb(data, model, i)
        aabbs.append((names[i], gmin, gmax))
        rows.append({
            "name": names[i],
            "type": int(model.geom_type[i]),
            "pos": [round(float(v), 4) for v in data.geom_xpos[i]],
            "aabb_min": [round(v, 4) for v in gmin],
            "aabb_max": [round(v, 4) for v in gmax],
            "contype": int(model.geom_contype[i]),
            "conaffinity": int(model.geom_conaffinity[i]),
            "margin": float(model.geom_margin[i]),
            "friction": [round(float(v), 5) for v in model.geom_friction[i]],
            "solref": [round(float(v), 5) for v in model.geom_solref[i]],
            "solimp": [round(float(v), 5) for v in model.geom_solimp[i]],
        })

        # 碰撞属性
        if model.geom_contype[i] < 1 or model.geom_conaffinity[i] < 1:
            ghost.append(names[i])
        if abs(model.geom_margin[i]) > 1e-9:
            bad_contact.append((names[i], "margin", float(model.geom_margin[i])))
        fr = [round(float(v), 5) for v in model.geom_friction[i]]
        sr = [round(float(v), 5) for v in model.geom_solref[i]]
        si = [round(float(v), 5) for v in model.geom_solimp[i]]
        if fr != EXPECTED_CONTACT["friction"]:
            bad_contact.append((names[i], "friction", fr))
        if sr != EXPECTED_CONTACT["solref"]:
            bad_contact.append((names[i], "solref", sr))
        if si != EXPECTED_CONTACT["solimp"]:
            bad_contact.append((names[i], "solimp", si))

        # 战场范围
        if (gmin[0] < FIELD_X[0] - 1e-6 or gmax[0] > FIELD_X[1] + 1e-6 or
                gmin[1] < FIELD_Y[0] - 1e-6 or gmax[1] > FIELD_Y[1] + 1e-6):
            out_of_field.append(names[i])

        # 中央高地重叠
        if not (gmax[0] < HIGH_BOX["x"][0] or gmin[0] > HIGH_BOX["x"][1] or
                gmax[1] < HIGH_BOX["y"][0] or gmin[1] > HIGH_BOX["y"][1] or
                gmax[2] < HIGH_BOX["z"][0] or gmin[2] > HIGH_BOX["z"][1]):
            high_overlap.append(names[i])

    # 悬空检查：z_min ≤ 1e-6 或与其他静态 geom AABB 相交/贴合
    for idx, (nm, gmin, gmax) in enumerate(aabbs):
        if gmin[2] <= 1e-6:
            continue
        supported = False
        for jdx, (onm, omin, omax) in enumerate(aabbs):
            if jdx == idx:
                continue
            if aabb_overlap(gmin, gmax, omin, omax):
                supported = True
                break
        if not supported:
            floating.append(nm)

    report["ngeom"] = len(aabbs)
    report["geoms"] = rows
    report["checks"] = {
        "compile_ok": report["compile_ok"],
        "no_duplicate_names": len(dup) == 0,
        "duplicate_names": dup,
        "all_colliding": len(ghost) == 0,
        "non_colliding_geoms": ghost,
        "contact_params_match": len(bad_contact) == 0,
        "bad_contact": bad_contact,
        "no_floating": len(floating) == 0,
        "floating_geoms": floating,
        "inside_field": len(out_of_field) == 0,
        "out_of_field_geoms": out_of_field,
        "no_highland_overlap": len(high_overlap) == 0,
        "highland_overlap_geoms": high_overlap,
    }
    report["pass"] = all([
        report["compile_ok"],
        len(dup) == 0,
        len(ghost) == 0,
        len(bad_contact) == 0,
        len(floating) == 0,
        len(out_of_field) == 0,
        len(high_overlap) == 0,
    ])
    _write(report)
    print(f"[selfcheck structures] ngeom={report['ngeom']} pass={report['pass']} "
          f"floating={len(floating)} ghost={len(ghost)} out_field={len(out_of_field)} "
          f"high_overlap={len(high_overlap)} bad_contact={len(bad_contact)}")
    return 0 if report["pass"] else 2


def _write(report):
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
