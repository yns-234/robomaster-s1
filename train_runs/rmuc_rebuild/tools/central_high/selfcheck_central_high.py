# -*- coding: utf-8 -*-
"""
central_high 自检脚本（headless，不打开桌面窗口）。

步骤：
1. 加载 spec，调 module_central_high.emit() 取 geom XML 行；
2. 拼成最小场景（floor plane + 本模块 geoms），mujoco.MjModel.from_xml_string 编译成功；
3. 逐 geom 统计世界 AABB、contype/conaffinity、margin、摩擦/接触参数；
4. 悬空检查：静态 geom z_min ≤ 1e-6 或与另一静态 geom AABB 相交；
5. 战场范围检查：AABB 落在 x∈[-14,14]、y∈[-7.5,7.5]；
6. 隧道净空实测（**已作废，2026-12-22 用户纠正**）：改为"实心平台 / 无隧道"自检：
   6a. 名称黑名单：任何 geom 名不得含 tunnel / corridor / roof / arch / portal；
   6b. 平台实心性：footprint 内 z∈{0.05,0.20,0.35} 的采样点必须全部落在
       central_platform 的 AABB 内（无空洞）；
   6c. 地面层不可通行（负向实测）：把 0.24 m 宽 × 0.30 m 高 × 0.30 m 长的探测盒
       （S1 包络近似）放在 z=0.15，在平台 footprint 内沿 x / y 网格扫描，
       **必须 100% 被阻挡**（与 central_platform 重叠）——证明不存在可穿过的走廊；
   6d. 外侧地面通道可通行（正向实测）：探测盒底面抬到 z=0.02（避开 11 mm 路面凸起），
       沿 y=+6.95（Z1 北侧走廊）与 y=-6.85（Z2 南侧公路区）扫 x∈[-12,12]，
       不得与本模块任何 geom 重叠；
7. 结果落盘 modules/central_high/selfcheck_central_high.json。

不做：不打开 MuJoCo 可视窗口、不做离屏渲染（本任务未授权）、不安装新包。
"""
import json
import math
import os
import sys

import numpy as np
import mujoco

ROOT = r"D:\robomaster project\train_runs\rmuc_rebuild"
SPEC_PATH = os.path.join(ROOT, "spec", "field_spec.json")
MOD_DIR = os.path.join(ROOT, "modules", "central_high")
JSON_PATH = os.path.join(MOD_DIR, "selfcheck_central_high.json")

sys.path.insert(0, MOD_DIR)
import module_central_high as mod  # noqa: E402

FIELD_X = 14.0
FIELD_Y = 7.5
EPS = 1e-6

# 探测盒尺寸（S1 包络近似：车宽 0.24 m、高约 0.30 m）
PROBE_X = 0.30
PROBE_Y = 0.24
PROBE_Z = 0.30


def build_xml(geom_lines: list[str], extra_probe: dict | None = None) -> str:
    """拼最小场景 XML；extra_probe 为隧道净空探测盒（静态 body + geom）。"""
    probe_body = ""
    if extra_probe is not None:
        px, py, pz = extra_probe["pos"]
        probe_body = (
            f'    <body name="probe_body" pos="{px:.4f} {py:.4f} {pz:.4f}">\n'
            f'      <geom name="probe_box" type="box" '
            f'size="{PROBE_X/2:.4f} {PROBE_Y/2:.4f} {PROBE_Z/2:.4f}" '
            f'contype="1" conaffinity="1" condim="3" '
            f'friction="0.4 0.005 0.0001" margin="0" rgba="0.9 0.2 0.2 0.6"/>\n'
            f'    </body>'
        )
    geoms = "\n".join(geom_lines)
    probe_line = probe_body
    return f"""
<mujoco model="central_high_selfcheck">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="{FIELD_X} {FIELD_Y} 0.1"
          contype="1" conaffinity="1" condim="3" friction="0.85 0.005 0.0001"
          solref="0.008 1" solimp="0.95 0.99 0.001 0.5 2" margin="0"
          rgba="0.74 0.77 0.80 1"/>
{geoms}
{probe_line}
  </worldbody>
</mujoco>
"""


def geom_aabb(model, data, i: int) -> tuple[np.ndarray, np.ndarray]:
    """返回世界 AABB (min, max)；box 用旋转矩阵半extents，其余按球近似。"""
    pos = np.array(data.geom_xpos[i])
    size = np.array(model.geom_size[i])
    gtype = int(model.geom_type[i])
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        half = np.abs(data.geom_xmat[i].reshape(3, 3)) @ size
    elif gtype == mujoco.mjtGeom.mjGEOM_PLANE:
        half = np.array([size[0], size[1], 0.0])
    else:
        r = float(np.max(size))
        half = np.array([r, r, r])
    return pos - half, pos + half


def aabb_intersect(a_min, a_max, b_min, b_max) -> bool:
    return bool(np.all(a_min <= b_max + EPS) and np.all(b_min <= a_max + EPS))


def aabb_separation(a_min, a_max, b_min, b_max) -> tuple[bool, np.ndarray]:
    """返回 (是否严格穿透, 各轴间隙)。间隙 >0 分离，<0 穿透深度，=0 贴合。"""
    gap = np.array([
        max(b_min[k] - a_max[k], a_min[k] - b_max[k]) for k in range(3)
    ])
    overlap = bool(np.all(gap < -EPS))
    return overlap, gap


def main() -> int:
    with open(SPEC_PATH, encoding="utf-8") as f:
        spec = json.load(f)

    result: dict = {"module": "central_high", "season": "RMUC 2025"}

    # ---- 1. emit 调用 ----
    emitted = mod.emit(spec)
    geom_lines = emitted.get("geoms", [])
    result["emit"] = {
        "n_geoms": len(geom_lines),
        "n_bodies": len(emitted.get("bodies", [])),
        "n_assets": len(emitted.get("assets", [])),
        "n_lights": len(emitted.get("lights", [])),
    }

    # ---- 2. 编译 ----
    compile_ok = True
    compile_error = ""
    model = data = None
    try:
        xml = build_xml(geom_lines)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as e:  # noqa: BLE001
        compile_ok = False
        compile_error = f"{type(e).__name__}: {e}"
    result["compile"] = {"ok": compile_ok, "error": compile_error}

    geom_rows: list[dict] = []
    if compile_ok:
        mujoco.mj_forward(model, data)
        n = model.ngeom
        aabbs = []
        for i in range(n):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
            gmin, gmax = geom_aabb(model, data, i)
            aabbs.append((gmin, gmax))
            row = {
                "name": name,
                "type": int(model.geom_type[i]),
                "pos": [round(float(v), 4) for v in data.geom_xpos[i]],
                "aabb_min": [round(float(v), 4) for v in gmin],
                "aabb_max": [round(float(v), 4) for v in gmax],
                "contype": int(model.geom_contype[i]),
                "conaffinity": int(model.geom_conaffinity[i]),
                "margin": float(model.geom_margin[i]),
                "friction": [round(float(v), 5) for v in model.geom_friction[i]],
                "solref": [round(float(v), 5) for v in model.geom_solref[i]],
                "solimp": [round(float(v), 5) for v in model.geom_solimp[i]],
            }
            geom_rows.append(row)

        # ---- 4. 悬空检查（排除 floor）----
        floating = []
        for i, row in enumerate(geom_rows):
            if row["name"] == "floor":
                continue
            gmin, gmax = aabbs[i]
            rests_on_ground = gmin[2] <= EPS
            touches_other = False
            for j, (omin, omax) in enumerate(aabbs):
                if j == i or geom_rows[j]["name"] == "floor":
                    continue
                if aabb_intersect(gmin, gmax, omin, omax):
                    touches_other = True
                    break
            if not rests_on_ground and not touches_other:
                floating.append(row["name"])
        result["floating_check"] = {"floating_suspects": floating, "pass": len(floating) == 0}

        # ---- 5. 战场范围 ----
        out_of_bounds = []
        for row in geom_rows:
            mn, mx = row["aabb_min"], row["aabb_max"]
            if (mn[0] < -FIELD_X - EPS or mx[0] > FIELD_X + EPS or
                    mn[1] < -FIELD_Y - EPS or mx[1] > FIELD_Y + EPS):
                out_of_bounds.append(row["name"])
        result["bounds_check"] = {
            "bounds": {"x": [-FIELD_X, FIELD_X], "y": [-FIELD_Y, FIELD_Y]},
            "out_of_bounds": out_of_bounds, "pass": len(out_of_bounds) == 0,
        }

        # ---- 碰撞属性检查 ----
        ghost = [r["name"] for r in geom_rows
                 if r["contype"] < 1 or r["conaffinity"] < 1]
        bad_margin = [r["name"] for r in geom_rows if abs(r["margin"]) > EPS]
        result["collision_check"] = {
            "non_colliding_statics": ghost,
            "margin_nonzero": bad_margin,
            "pass": len(ghost) == 0 and len(bad_margin) == 0,
        }

        # ---- 静态 geom 相互穿透检查（允许贴合，不允许穿透 >1e-6）----
        own_penetration = []
        for c in range(data.ncon):
            con = data.contact[c]
            g1, g2 = int(con.geom1), int(con.geom2)
            n1 = geom_rows[g1]["name"]
            n2 = geom_rows[g2]["name"]
            if n1 == "floor" or n2 == "floor":
                continue
            if con.dist < -EPS:
                own_penetration.append({
                    "pair": [n1, n2], "dist": round(float(con.dist), 6),
                })
        result["own_penetration_check"] = {
            "penetrating_pairs": own_penetration, "pass": len(own_penetration) == 0,
        }

    result["geoms"] = geom_rows

    # ---- 6. 实心平台 / 无隧道 自检（2026-12-22 纠正后替代原隧道净空检查）----
    solid_report: dict = {"name_blacklist_hits": [], "solidity": {},
                          "blocked_test": {}, "corridor_test": {}, "pass": False}
    if compile_ok:
        # 6a. 名称黑名单
        bad_tokens = ("tunnel", "corridor", "roof", "arch", "portal", "through")
        solid_report["name_blacklist_hits"] = [
            r["name"] for r in geom_rows
            if any(tok in r["name"].lower() for tok in bad_tokens)
        ]

        # 6b. 平台实心性：采样点是否全部在 central_platform AABB 内
        plat = next((r for r in geom_rows if r["name"] == "central_platform"), None)
        if plat is None:
            solid_report["solidity"] = {"error": "central_platform geom not found"}
        else:
            pmn, pmx = plat["aabb_min"], plat["aabb_max"]
            xs = np.linspace(pmn[0] + 0.05, pmx[0] - 0.05, 13)
            ys = np.linspace(pmn[1] + 0.05, pmx[1] - 0.05, 11)
            zs = [0.05, 0.20, 0.35]
            total = 0
            inside = 0
            for x in xs:
                for y in ys:
                    for z in zs:
                        total += 1
                        if (pmn[0] <= x <= pmx[0] and pmn[1] <= y <= pmx[1]
                                and pmn[2] <= z <= pmx[2]):
                            inside += 1
            solid_report["solidity"] = {
                "platform_aabb_min": pmn, "platform_aabb_max": pmx,
                "samples": total, "inside": inside,
                "solid_ratio": round(inside / total, 6),
                "pass": inside == total,
            }

        # 6c. 地面层不可通行（负向）：探测盒必须全部被 central_platform 阻挡
        blocked_samples = []
        n_blocked = 0
        n_total = 0
        if plat is not None:
            pmn, pmx = plat["aabb_min"], plat["aabb_max"]
            xs_b = np.linspace(pmn[0] + 0.30, pmx[0] - 0.30, 15)
            ys_b = [-3.0, -2.2, -1.0, 0.0, 1.0, 2.2, 3.0]
            for yc in ys_b:
                for x in xs_b:
                    n_total += 1
                    probe = {"pos": (float(x), float(yc), PROBE_Z / 2.0)}
                    p_min = np.array([x - PROBE_X / 2, yc - PROBE_Y / 2, 0.0])
                    p_max = np.array([x + PROBE_X / 2, yc + PROBE_Y / 2, PROBE_Z])
                    hit = []
                    for row in geom_rows:
                        if row["name"] == "floor":
                            continue
                        gmin = np.array(row["aabb_min"])
                        gmax = np.array(row["aabb_max"])
                        overlap, _gap = aabb_separation(p_min, p_max, gmin, gmax)
                        if overlap:
                            hit.append(row["name"])
                    if "central_platform" in hit:
                        n_blocked += 1
                    blocked_samples.append({
                        "x": round(float(x), 4), "y": float(yc),
                        "blocked_by_platform": "central_platform" in hit,
                        "overlapping_geoms": hit,
                    })
        blocked_ratio = (n_blocked / n_total) if n_total else 0.0
        solid_report["blocked_test"] = {
            "probe": {"x": PROBE_X, "y": PROBE_Y, "z": PROBE_Z, "center_z": PROBE_Z / 2},
            "samples": n_total, "blocked_by_platform": n_blocked,
            "blocked_ratio": round(blocked_ratio, 6),
            "pass": n_total > 0 and n_blocked == n_total,
            "detail": blocked_samples,
        }

        # 6d. 外侧地面通道可通行（正向）：y=+6.95 / y=-6.85，底面抬到 z=0.02
        corridor_rows = []
        corridor_ok = True
        for yc, label in ((6.95, "Z1_north_ground_corridor"),
                          (-6.85, "Z2_south_road_zone")):
            n_clear = 0
            n_cnt = 0
            hits: list[dict] = []
            for x in np.arange(-12.0, 12.0001, 0.5):
                n_cnt += 1
                p_min = np.array([x - PROBE_X / 2, yc - PROBE_Y / 2, 0.02])
                p_max = np.array([x + PROBE_X / 2, yc + PROBE_Y / 2, 0.02 + PROBE_Z])
                overlapping = []
                for row in geom_rows:
                    if row["name"] == "floor":
                        continue
                    overlap, _gap = aabb_separation(
                        p_min, p_max, np.array(row["aabb_min"]), np.array(row["aabb_max"]))
                    if overlap:
                        overlapping.append(row["name"])
                if not overlapping:
                    n_clear += 1
                else:
                    hits.append({"x": round(float(x), 3), "geoms": overlapping})
            ok = n_clear == n_cnt
            corridor_ok = corridor_ok and ok
            corridor_rows.append({
                "corridor": label, "y": yc, "x_range": [-12.0, 12.0],
                "samples": n_cnt, "clear": n_clear, "blocked": hits, "pass": ok,
            })
        solid_report["corridor_test"] = {"rows": corridor_rows, "pass": corridor_ok}

        solid_report["pass"] = bool(
            not solid_report["name_blacklist_hits"]
            and solid_report["solidity"].get("pass", False)
            and solid_report["blocked_test"]["pass"]
            and solid_report["corridor_test"]["pass"]
        )
    result["solid_platform_check"] = solid_report

    # ---- 总体结论 ----
    checks = [
        result["compile"]["ok"],
        result["floating_check"]["pass"] if compile_ok else False,
        result["bounds_check"]["pass"] if compile_ok else False,
        result["collision_check"]["pass"] if compile_ok else False,
        result["own_penetration_check"]["pass"] if compile_ok else False,
        solid_report["pass"],
    ]
    result["pass"] = bool(all(checks))

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "pass": result["pass"],
        "n_geoms": result["emit"]["n_geoms"],
        "compile": result["compile"]["ok"],
        "floating": result["floating_check"]["floating_suspects"] if compile_ok else None,
        "out_of_bounds": result["bounds_check"]["out_of_bounds"] if compile_ok else None,
        "ghost": result["collision_check"]["non_colliding_statics"] if compile_ok else None,
        "penetration": result["own_penetration_check"]["penetrating_pairs"] if compile_ok else None,
        "name_blacklist_hits": solid_report["name_blacklist_hits"],
        "solidity": {k: v for k, v in solid_report["solidity"].items()
                     if k in ("samples", "inside", "solid_ratio", "pass")},
        "blocked_test": {k: v for k, v in solid_report["blocked_test"].items()
                         if k != "detail"},
        "corridor_test": solid_report["corridor_test"]["rows"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
