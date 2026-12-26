# -*- coding: utf-8 -*-
"""
module_structures.py
=====================
RMUC 2025 战场静态建筑实体建模子模块。

覆盖 6 类、共 12 个官方场地结构（红/蓝各一）：
  - base_red / base_blue              基地（底座 + 闭合倾斜护甲板）
  - outpost_red / outpost_blue        前哨站（底板 + 圆柱主体）
  - fort_red / fort_blue               堡垒（底座 + 上部护墙 + 外侧斜坡支墙）
  - radar_base_red / radar_base_blue   雷达基座（立柱 + 高台平台 + 周边围栏）
  - dart_station_red / dart_station_blue 飞镖发射站（立柱台座 + 滑台平台）
  - energy_mechanism_red / _blue      能量机关（底座圆柱 + 立柱 + 顶部转盘）

硬约束（CONTRACT.md §3 / 本任务验收标准）：
  - 全部为真实碰撞实体：contype="1" conaffinity="1"，可视几何与碰撞几何一致；
  - 接触参数取自 tools/phys_params/contact_params.json 的 building_shell 表面推荐值
    （friction / solref / solimp / margin=0 / condim=3）；
  - 静态几何不得悬空：立柱/底座落地，高台由真实立柱支撑到地面；
  - 全部落在战场 x∈[-14,14]、y∈[-7.5,7.5] 内，且不与中央高地重叠；
  - 不打开 MuJoCo 可视窗口；自检仅 headless 编译 + 数值 AABB 检查。

坐标约定：原点=战场中心；+x=蓝方，-x=红方；+y=宽边；z 向上，地面 z=0；单位米。
"""

import math

# ---------------------------------------------------------------------------
# 接触物理参数（来源：tools/phys_params/contact_params.json -> building_shell）
#   friction   = [0.5, 0.005, 0.0001]  滑动/滚动/扭转
#   solref     = [0.008, 1.0]
#   solimp     = [0.95, 0.99, 0.001, 0.5, 2]
#   margin     = 0.0 （平地/障碍不留接触壳，避免悬空）
#   condim     = 3
# ---------------------------------------------------------------------------
_CONTACT = (
    'contype="1" conaffinity="1" condim="3" '
    'friction="0.5 0.005 0.0001" '
    'solref="0.008 1" solimp="0.95 0.99 0.001 0.5 2" margin="0"'
)

# 团队配色（assumption：手册未给 RGB，按红蓝队伍语义取值）
_RGBA = {
    "red":  {"shell": [0.72, 0.24, 0.20, 1.0], "trim": [0.42, 0.16, 0.14, 1.0]},
    "blue": {"shell": [0.22, 0.36, 0.74, 1.0], "trim": [0.15, 0.23, 0.44, 1.0]},
}
_NEUTRAL = [0.38, 0.38, 0.42, 1.0]

# 手册未给、由建模采用的辅助尺寸（assumption，详见 PARAMS_structures.json）
_AUX = {
    "base_plinth_h": 0.12,      # 基地底座台座高
    "outpost_plate_t": 0.05,    # 前哨站底板厚
    "fort_plinth_h": 0.25,      # 堡垒底座高
    "fort_length_x": 1.20,      # 堡垒沿 x 长度（手册未给）
    "radar_plat_t": 0.08,       # 雷达平台板厚
    "radar_fence_t": 0.04,      # 雷达围栏板厚
    "dart_plat_t": 0.08,        # 飞镖站滑台板厚
    "dart_pedestal_xy": [0.40, 0.30],  # 飞镖站台座截面
    "energy_col_r": 0.15,        # 能量机关立柱半径
    "energy_turret_h": 0.10,     # 能量机关顶部转盘厚
}

# 模块键 -> (geom 名前缀, 团队标签)
_TAG = {
    "base_red": ("base", "red"), "base_blue": ("base", "blue"),
    "outpost_red": ("outpost", "red"), "outpost_blue": ("outpost", "blue"),
    "fort_red": ("fort", "red"), "fort_blue": ("fort", "blue"),
    "radar_base_red": ("radar", "red"), "radar_base_blue": ("radar", "blue"),
    "dart_station_red": ("dart", "red"), "dart_station_blue": ("dart", "blue"),
    "energy_mechanism_red": ("energy", "red"), "energy_mechanism_blue": ("energy", "blue"),
}


def _row(name: str, gtype: str, size: str, pos: list, rgba: list,
         euler: str | None = None) -> str:
    """生成一行 worldbody 下的静态 geom XML（4 空格缩进）。"""
    rgba_s = " ".join(f"{v:.4f}" for v in rgba)
    euler_attr = f' euler="{euler}"' if euler else ""
    return (
        f'    <geom name="{name}" type="{gtype}" size="{size}" '
        f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"{euler_attr} '
        f'rgba="{rgba_s}" {_CONTACT}/>'
    )


# ---------------------------------------------------------------------------
# 1. 基地 base_red / base_blue
# ---------------------------------------------------------------------------
def _emit_base(key: str, m: dict, geoms: list) -> None:
    prefix, side = _TAG[key]
    cx, cy = m["center"]
    top_w = 1.090            # 顶宽（y 向，2025 图4-9）
    total_len = 1.611        # 总长（x 向，2025 图4-9）
    h_max = float(m["height"])                 # 闭合最大高 1.181 m
    ang_deg = float(m["armor_angle_closed_deg"])  # 闭合倾角 27.5°
    t = float(m["plate_t"])                    # 装甲板厚 0.13 m
    plinth_h = _AUX["base_plinth_h"]

    shell = _RGBA[side]["shell"]
    trim = _RGBA[side]["trim"]

    # 底座台座（落地静态体）
    geoms.append(_row(
        f"{prefix}_{side}_plinth", "box",
        f"{total_len/2:.4f} {top_w/2:.4f} {plinth_h/2:.4f}",
        [cx, cy, plinth_h / 2], trim,
    ))

    # 闭合护甲板：四面向内倾斜 27.5°，顶高 = h_max
    h_arm = h_max - plinth_h
    th = math.radians(ang_deg)
    inset = h_arm * math.tan(th)          # 顶部相对底部的水平内收量
    arm_len = h_arm / math.cos(th)        # 板沿斜面的长度
    z_c = plinth_h + h_arm / 2
    half = arm_len / 2

    # ±y 两侧长护甲板（绕 x 轴倾斜）
    y_off = top_w / 2 - inset / 2
    geoms.append(_row(
        f"{prefix}_{side}_armor_y_pos", "box",
        f"{total_len/2:.4f} {t/2:.4f} {half:.4f}",
        [cx, cy + y_off, z_c], shell,
        euler=f"0 0 {ang_deg}",
    ))
    geoms.append(_row(
        f"{prefix}_{side}_armor_y_neg", "box",
        f"{total_len/2:.4f} {t/2:.4f} {half:.4f}",
        [cx, cy - y_off, z_c], shell,
        euler=f"0 0 {-ang_deg}",
    ))

    # ±x 两端护甲板（绕 y 轴倾斜）
    x_off = total_len / 2 - inset / 2
    geoms.append(_row(
        f"{prefix}_{side}_armor_x_pos", "box",
        f"{t/2:.4f} {top_w/2:.4f} {half:.4f}",
        [cx + x_off, cy, z_c], shell,
        euler=f"0 {-ang_deg} 0",
    ))
    geoms.append(_row(
        f"{prefix}_{side}_armor_x_neg", "box",
        f"{t/2:.4f} {top_w/2:.4f} {half:.4f}",
        [cx - x_off, cy, z_c], shell,
        euler=f"0 {ang_deg} 0",
    ))


# ---------------------------------------------------------------------------
# 2. 前哨站 outpost_red / outpost_blue
# ---------------------------------------------------------------------------
def _emit_outpost(key: str, m: dict, geoms: list) -> None:
    prefix, side = _TAG[key]
    cx, cy = m["center"]
    diameter = float(m["diameter"])
    h_max = float(m["height"])
    plate_x, plate_y = m["base_plate"]
    plate_t = _AUX["outpost_plate_t"]

    shell = _RGBA[side]["shell"]

    # 落地底板 0.650 × 0.300 m
    geoms.append(_row(
        f"{prefix}_{side}_plate", "box",
        f"{plate_x/2:.4f} {plate_y/2:.4f} {plate_t/2:.4f}",
        [cx, cy, plate_t / 2], _NEUTRAL,
    ))
    # 圆柱主体 Ø0.553 m，最大高 1.431 m
    r = diameter / 2
    body_h = h_max - plate_t
    geoms.append(_row(
        f"{prefix}_{side}_body", "cylinder",
        f"{r:.4f} {body_h/2:.4f}",
        [cx, cy, plate_t + body_h / 2], shell,
    ))


# ---------------------------------------------------------------------------
# 3. 堡垒 fort_red / fort_blue
# ---------------------------------------------------------------------------
def _emit_fort(key: str, m: dict, geoms: list) -> None:
    prefix, side = _TAG[key]
    cx, cy = m["center"]
    top_w = float(m["top_width"])        # 顶宽 1.129 m
    inner_w = float(m["inner_width"])    # 内层宽 0.653 m
    h_total = float(m["height"])         # 总高 1.956 m
    upper_h = float(m["upper_h"])       # 上台高 1.131 m
    slope_deg = float(m["slope_deg"])    # 坡角 20°
    t = float(m["plate_t"])              # 板厚 0.15 m
    L = _AUX["fort_length_x"]
    plinth_h = _AUX["fort_plinth_h"]

    shell = _RGBA[side]["shell"]
    trim = _RGBA[side]["trim"]

    # 底座（落地）
    geoms.append(_row(
        f"{prefix}_{side}_plinth", "box",
        f"{L/2:.4f} {top_w/2:.4f} {plinth_h/2:.4f}",
        [cx, cy, plinth_h / 2], trim,
    ))

    # 上部护墙：高 upper_h，立于底座之上；内面间距 = inner_w
    parapet_z0 = h_total - upper_h
    wall_y = inner_w / 2 + t / 2
    for sgn, tag in ((1, "pos"), (-1, "neg")):
        geoms.append(_row(
            f"{prefix}_{side}_wall_{tag}", "box",
            f"{L/2:.4f} {t/2:.4f} {upper_h/2:.4f}",
            [cx, cy + sgn * wall_y, parapet_z0 + upper_h / 2], shell,
        ))

    # 外侧斜坡支墙：坡角 20°，从地面撑到护墙底部，与护墙组成堡垒外墙
    ramp_h = parapet_z0
    ramp_ang = math.radians(slope_deg)
    ramp_len = ramp_h / math.cos(ramp_ang)
    # 旋转后 AABB 的 z 向半高；抬升中心使斜板底角恰好落地、不穿入地面
    half_z = abs(math.sin(ramp_ang)) * (t / 2) + math.cos(ramp_ang) * (ramp_len / 2) + 1e-3
    outer_y = top_w / 2
    inner_y = wall_y + t / 2
    ramp_y = (outer_y + inner_y) / 2
    for sgn, tag in ((1, "pos"), (-1, "neg")):
        geoms.append(_row(
            f"{prefix}_{side}_ramp_{tag}", "box",
            f"{L/2:.4f} {t/2:.4f} {ramp_len/2:.4f}",
            [cx, cy + sgn * ramp_y, half_z], trim,
            euler=f"0 0 {sgn * slope_deg}",
        ))


# ---------------------------------------------------------------------------
# 4. 雷达基座 radar_base_red / radar_base_blue
# ---------------------------------------------------------------------------
def _emit_radar(key: str, m: dict, geoms: list) -> None:
    prefix, side = _TAG[key]
    cx, cy = m["center"]
    pw, ph = m["platform_xy"]
    pz = float(m["platform_z"])      # 平台距地 2.50 m
    fence_h = float(m["fence_h"])    # 围栏高 1.10 m
    col_d = float(m["column_d"])     # 立柱 Ø0.15 m
    plat_t = _AUX["radar_plat_t"]
    fence_t = _AUX["radar_fence_t"]

    shell = _RGBA[side]["shell"]
    trim = _RGBA[side]["trim"]

    # 真实支撑立柱：从地面直达平台底面（禁止悬空）
    col_h = pz - plat_t
    geoms.append(_row(
        f"{prefix}_{side}_column", "cylinder",
        f"{col_d/2:.4f} {col_h/2:.4f}",
        [cx, cy, col_h / 2], _NEUTRAL,
    ))
    # 高台平台 1.20 × 1.20 m
    geoms.append(_row(
        f"{prefix}_{side}_platform", "box",
        f"{pw/2:.4f} {ph/2:.4f} {plat_t/2:.4f}",
        [cx, cy, pz - plat_t / 2], trim,
    ))
    # 周边围栏（立于平台顶面，板厚 assumption）
    fx = pw / 2 - fence_t / 2
    fy = ph / 2 - fence_t / 2
    z_f = pz + fence_h / 2
    geoms.append(_row(
        f"{prefix}_{side}_fence_n", "box",
        f"{pw/2:.4f} {fence_t/2:.4f} {fence_h/2:.4f}",
        [cx, cy + fy, z_f], shell,
    ))
    geoms.append(_row(
        f"{prefix}_{side}_fence_s", "box",
        f"{pw/2:.4f} {fence_t/2:.4f} {fence_h/2:.4f}",
        [cx, cy - fy, z_f], shell,
    ))
    geoms.append(_row(
        f"{prefix}_{side}_fence_e", "box",
        f"{fence_t/2:.4f} {ph/2:.4f} {fence_h/2:.4f}",
        [cx + fx, cy, z_f], shell,
    ))
    geoms.append(_row(
        f"{prefix}_{side}_fence_w", "box",
        f"{fence_t/2:.4f} {ph/2:.4f} {fence_h/2:.4f}",
        [cx - fx, cy, z_f], shell,
    ))


# ---------------------------------------------------------------------------
# 5. 飞镖发射站 dart_station_red / dart_station_blue
# ---------------------------------------------------------------------------
def _emit_dart(key: str, m: dict, geoms: list) -> None:
    prefix, side = _TAG[key]
    cx, cy = m["center"]
    sx, sy = m["slide_xy"]
    h = float(m["height"])
    plat_t = _AUX["dart_plat_t"]
    px, py = _AUX["dart_pedestal_xy"]

    shell = _RGBA[side]["shell"]

    # 落地台座
    ped_h = h - plat_t
    geoms.append(_row(
        f"{prefix}_{side}_pedestal", "box",
        f"{px/2:.4f} {py/2:.4f} {ped_h/2:.4f}",
        [cx, cy, ped_h / 2], _NEUTRAL,
    ))
    # 滑台平台 1.000 × 0.600 m，台面高 1.000 m
    geoms.append(_row(
        f"{prefix}_{side}_platform", "box",
        f"{sx/2:.4f} {sy/2:.4f} {plat_t/2:.4f}",
        [cx, cy, h - plat_t / 2], shell,
    ))


# ---------------------------------------------------------------------------
# 6. 能量机关 energy_mechanism_red / _blue
# ---------------------------------------------------------------------------
def _emit_energy(key: str, m: dict, geoms: list) -> None:
    prefix, side = _TAG[key]
    cx, cy = m["center"]
    diameter = float(m["diameter"])
    h_total = float(m["height"])
    base_h = float(m["base_h"])
    col_r = _AUX["energy_col_r"]
    turret_h = _AUX["energy_turret_h"]

    shell = _RGBA[side]["shell"]
    trim = _RGBA[side]["trim"]

    r = diameter / 2
    # 底座圆柱（落地），高 0.30 m
    geoms.append(_row(
        f"{prefix}_{side}_base", "cylinder",
        f"{r:.4f} {base_h/2:.4f}",
        [cx, cy, base_h / 2], trim,
    ))
    # 立柱
    col_h = h_total - base_h - turret_h
    geoms.append(_row(
        f"{prefix}_{side}_column", "cylinder",
        f"{col_r:.4f} {col_h/2:.4f}",
        [cx, cy, base_h + col_h / 2], _NEUTRAL,
    ))
    # 顶部转盘 Ø1.40 m
    geoms.append(_row(
        f"{prefix}_{side}_turntable", "cylinder",
        f"{r:.4f} {turret_h/2:.4f}",
        [cx, cy, h_total - turret_h / 2], shell,
    ))


_DISPATCH = {
    "base_red": _emit_base, "base_blue": _emit_base,
    "outpost_red": _emit_outpost, "outpost_blue": _emit_outpost,
    "fort_red": _emit_fort, "fort_blue": _emit_fort,
    "radar_base_red": _emit_radar, "radar_base_blue": _emit_radar,
    "dart_station_red": _emit_dart, "dart_station_blue": _emit_dart,
    "energy_mechanism_red": _emit_energy, "energy_mechanism_blue": _emit_energy,
}


def emit(spec: dict) -> dict:
    """标准模块接口：返回 worldbody 静态几何 XML 行。

    返回 ``{"geoms": [...], "bodies": [], "assets": [], "lights": []}``。
    所有实体 geom 均挂在 worldbody 下（无 joint），contype/conaffinity=1，
    接触参数取自 contact_params.json 的 building_shell 推荐值。
    """
    geoms: list[str] = []
    mods = (spec.get("modules", {}) or {})
    for key, fn in _DISPATCH.items():
        m = mods.get(key)
        if not m:
            continue
        fn(key, m, geoms)
    return {"geoms": geoms, "bodies": [], "assets": [], "lights": []}
