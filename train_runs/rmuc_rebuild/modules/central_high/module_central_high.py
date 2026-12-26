# -*- coding: utf-8 -*-
"""
module_central_high.py
======================
中央高地（实心抬升平台）+ 坡道 + 大资源岛 子模块（RMUC 2025 官方战场重建）。

覆盖 spec 键：
- ``central_high``：实心平台 8.930 × 7.740 × 0.400 m（official），两侧坡道
  （坡角 10.5° official，宽 1.600 m assumption）；
- ``resource_island``：大资源岛 2.775 × 0.800 × 0.530 m，矿石槽 0.640 × 0.220 m，
  坐落在中央高地平台顶面 z = 0.400 上。

【2026-12-22 用户硬性纠正 —— 本模块不再建任何隧道/穿廊】
此前版本按规则手册文字（高地隧道宽 1.600 m、高 1.079 m）在平台下方建了两条沿 x
贯通的"地面层走廊 + 侧墙 + 顶板"。用户明确纠正：参考图里中央高地是一个**实心抬升
平台**（上面有机器人），**不存在穿过它的隧道走廊**，任何通行必须从高地外侧地面绕行。
因此本版本：
- 删除全部 tunnel / through-corridor / roof slab / tunnel wall 几何；
- 平台改为**一整块实心 box**（``central_platform``，8.930 × 7.740 × 0.400 m）；
- 手册文字里的隧道数值只保留在 spec / PARAMS 里作记录，``enabled=false``，不建模。
该判断与手册文字的冲突已如实记录在 reports/10_central_high.md 与总报告的
"改掉的错误判断"清单中。

硬约束（与 CONTRACT.md 第 3 节一致）：
- 全部实体 geom ``contype="1" conaffinity="1"``，可视几何 = 碰撞几何；
- 静态 geom 不加 joint，底部落地或与其它静态 geom 贴合，不悬空；
- 不打开 MuJoCo 可视窗口；本模块只产出 XML 行，编译/几何自检由 headless 脚本完成。

坐标约定（全体一致）：
- 原点 = 战场中心；+x = 蓝方，-x = 红方；+y = 宽边方向；z 向上，地面 z = 0；
- 战场净空 x ∈ [-14, 14]，y ∈ [-7.5, 7.5]，单位米。

接触参数：取自 ``tools/phys_params/contact_params.json``：
- 平台：``high_ground``（friction 0.7 …）；
- 资源岛：``building_shell``（friction 0.5 …）；
- 坡道：``ramp_surface``（friction 0.8 …）；
- 全部 margin = 0、condim = 3、solref/solimp 用标定推荐值。
"""

import json
import math
import os

# ---------------------------------------------------------------------------
# 路径 / 标定接触参数加载
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_CONTACT_PARAMS = os.path.join(
    _REPO_ROOT, "tools", "phys_params", "contact_params.json")


def _load_surface_attrs() -> dict:
    """从 contact_params.json 读取三类表面的标定接触属性；失败回退安全默认值。"""
    default = {
        "high_ground": {
            "friction": "0.7 0.005 0.0001", "solref": "0.008 1",
            "solimp": "0.95 0.99 0.001 0.5 2", "margin": "0", "condim": "3"},
        "building_shell": {
            "friction": "0.5 0.005 0.0001", "solref": "0.008 1",
            "solimp": "0.95 0.99 0.001 0.5 2", "margin": "0", "condim": "3"},
        "ramp_surface": {
            "friction": "0.8 0.005 0.0001", "solref": "0.008 1",
            "solimp": "0.95 0.99 0.001 0.5 2", "margin": "0", "condim": "3"},
    }
    try:
        with open(_CONTACT_PARAMS, encoding="utf-8") as f:
            cp = json.load(f)
        surfaces = cp.get("surfaces", {})
        out = {}
        for key in default:
            s = surfaces.get(key, {})
            fr = " ".join(str(v) for v in s.get("friction", {}).get("value", [])) or \
                default[key]["friction"]
            sr = " ".join(str(v) for v in s.get("solref", {}).get("value", [])) or \
                default[key]["solref"]
            si = " ".join(str(v) for v in s.get("solimp", {}).get("value", [])) or \
                default[key]["solimp"]
            out[key] = {
                "friction": fr, "solref": sr, "solimp": si,
                "margin": str(s.get("margin", {}).get("value", 0)),
                "condim": str(s.get("condim", {}).get("value", 3)),
            }
        return out
    except Exception:
        return default


_SURF = _load_surface_attrs()

# 颜色（assumption：手册未给场地色块，按中性灰区分模块）
_RGBA_DECK = "0.62 0.64 0.66 1"
_RGBA_RAMP = "0.55 0.57 0.60 1"
_RGBA_ISLAND = "0.70 0.55 0.35 1"
_RGBA_SLOT = "0.55 0.40 0.22 1"

# ---------------------------------------------------------------------------
# 几何 assumption 派生量（手册未给，标 assumption；理由见 PARAMS_central_high.json）
# ---------------------------------------------------------------------------
_RAMP_T = 0.080      # 坡道板厚（m）
_SLOT_RIM_H = 0.080  # 矿石槽沿口高度（m）
_SLOT_RIM_T = 0.030  # 矿石槽沿口壁厚（m）


def _attrs(surface: str) -> str:
    a = _SURF[surface]
    return (f'contype="1" conaffinity="1" condim="{a["condim"]}" '
            f'friction="{a["friction"]}" solref="{a["solref"]}" '
            f'solimp="{a["solimp"]}" margin="{a["margin"]}"')


def _box(name: str, pos, size, rgba: str, surface: str, euler=None) -> str:
    """生成 worldbody 下静态 box geom（4 空格缩进；可视=碰撞同一体）。"""
    euler_attr = ""
    if euler is not None:
        euler_attr = f' euler="{euler[0]:.5f} {euler[1]:.5f} {euler[2]:.5f}"'
    return (
        f'    <geom name="{name}" type="box" '
        f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}"{euler_attr} '
        f'{_attrs(surface)} rgba="{rgba}"/>'
    )


def _central(spec: dict) -> dict:
    mods = spec.get("modules", {}) or {}
    ch = mods.get("central_high", {}) or {}
    island = mods.get("resource_island", {}) or {}
    return {"ch": ch, "island": island}


def emit(spec: dict) -> dict:
    """标准模块接口。

    返回::

        {"geoms": [...], "bodies": [], "assets": [], "lights": []}

    geoms：1 块实心平台 + 2 条坡道 + 资源岛主体 + 矿石槽 4 道沿口。
    **不含任何隧道 / 穿廊 / 顶板 / 隧道墙几何**（2026-12-22 用户硬性纠正）。
    """
    p = _central(spec)
    ch, island = p["ch"], p["island"]

    # ---- 官方尺寸（spec 优先，回退官方值）----
    cx, cy = (ch.get("center", [0.0, 0.0]) or [0.0, 0.0])
    lx, ly = (ch.get("size_xy", [8.930, 7.740]) or [8.930, 7.740])
    h = float(ch.get("height", 0.400))
    ramps = ch.get("ramps", []) or []
    ramp_w = float(ramps[0].get("width", 1.600)) if ramps else 1.600
    ramp_deg = float(ramps[0].get("angle_deg", 10.5)) if ramps else 10.5

    is_lx, is_ly = (island.get("size_xy", [2.775, 0.800]) or [2.775, 0.800])
    is_h = float(island.get("height", 0.530))
    slot_x, slot_y = (island.get("ore_slot", [0.640, 0.220]) or [0.640, 0.220])
    is_cx, is_cy = (island.get("center", [0.0, 0.0]) or [0.0, 0.0])

    half_x = lx / 2.0
    half_y = ly / 2.0

    geoms: list[str] = []

    # ------------------------------------------------------------------
    # 1) 实心抬升平台（一整块 box，顶面 z = h = 0.400，底面落地 z = 0）
    #    机器人无法穿过，只能从外侧地面绕行。
    # ------------------------------------------------------------------
    geoms.append(_box(
        "central_platform",
        pos=(cx, cy, h / 2.0),
        size=(half_x, half_y, h / 2.0),
        rgba=_RGBA_DECK, surface="high_ground",
    ))

    # ------------------------------------------------------------------
    # 2) 两侧坡道（box + euler，坡角 10.5°，由平台边缘降到地面）
    #    坡顶贴平台边缘 y=±half_y、z=h；坡底落地 z=0。
    # ------------------------------------------------------------------
    theta = math.radians(ramp_deg)
    run = h / math.tan(theta)          # 水平投影长度
    slope_len = h / math.sin(theta)    # 斜面长度
    ramp_half_w = ramp_w / 2.0

    ramp_specs = []
    for r in ramps:
        side = r.get("side", "+y")
        if side == "-y":
            ramp_specs.append((-1, "neg"))
        else:
            ramp_specs.append((1, "pos"))
    if not ramp_specs:
        ramp_specs = [(1, "pos"), (-1, "neg")]

    for sign, tag in ramp_specs:
        top_y = cy + sign * half_y
        bottom_y = cy + sign * (half_y + run)
        ramp_center_y = (top_y + bottom_y) / 2.0
        # euler：+y 侧下坡转向 -x 轴旋转 -θ；-y 侧镜像 +θ
        euler_x = -sign * theta
        geoms.append(_box(
            f"central_ramp_{tag}",
            pos=(cx, ramp_center_y, h / 2.0),
            size=(ramp_half_w, slope_len / 2.0, _RAMP_T / 2.0),
            rgba=_RGBA_RAMP, surface="ramp_surface",
            euler=(euler_x, 0.0, 0.0),
        ))

    # ------------------------------------------------------------------
    # 3) 大资源岛（坐落在平台顶面 z=h 上）
    #    主体 2.775 × 0.800 × 0.530；矿石槽 0.640 × 0.220，槽沿 4 道薄壁。
    # ------------------------------------------------------------------
    island_base_z = h
    island_center_z = island_base_z + is_h / 2.0
    geoms.append(_box(
        "resisland_body",
        pos=(is_cx, is_cy, island_center_z),
        size=(is_lx / 2.0, is_ly / 2.0, is_h / 2.0),
        rgba=_RGBA_ISLAND, surface="building_shell",
    ))

    slot_hx = slot_x / 2.0
    slot_hy = slot_y / 2.0
    slot_top_z = island_base_z + is_h
    rim_center_z = slot_top_z + _SLOT_RIM_H / 2.0
    # 两侧长沿（沿 x）
    for sign, tag in ((1, "pos"), (-1, "neg")):
        geoms.append(_box(
            f"resisland_slot_side_{tag}",
            pos=(is_cx, is_cy + sign * slot_hy, rim_center_z),
            size=(slot_hx, _SLOT_RIM_T / 2.0, _SLOT_RIM_H / 2.0),
            rgba=_RGBA_SLOT, surface="building_shell",
        ))
    # 两端短沿（沿 y）
    for sign, tag in ((1, "pos"), (-1, "neg")):
        geoms.append(_box(
            f"resisland_slot_end_{tag}",
            pos=(is_cx + sign * slot_hx, is_cy, rim_center_z),
            size=(_SLOT_RIM_T / 2.0, slot_hy, _SLOT_RIM_H / 2.0),
            rgba=_RGBA_SLOT, surface="building_shell",
        ))

    return {"geoms": geoms, "bodies": [], "assets": [], "lights": []}
