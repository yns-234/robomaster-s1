# -*- coding: utf-8 -*-
"""
module_d_structures.py  (Wave-3 子任务 A2 · 建筑类结构件细节增量)
=====================================================================

在既有 ``modules/structures`` 产出的 46 个建筑静态 geom（基地/前哨站/堡垒/
雷达基座/飞镖发射站/能量机关，红蓝各一套）之上，**只做贴装增量**：落地锚座、
护墙压顶条、平台周向肋条、底座周向螺栓座、转盘分度指示块等真实碰撞细节件。

硬约束（WAVE3_CONTRACT §1）：
  - 可视 = 碰撞：每个新 geom ``contype="1" conaffinity="1" condim="3"
    margin="0"``，接触参数取 building_shell 标定值；
  - 贴装件与既有 geom 面相贴合（间隙 ≤ 1 mm），不嵌入；不造 <0.30 m 窄缝；
  - 落地件底面 z=0，贴装件由既有建筑 geom 承托，不悬空；
  - 不进入 keep-clear Z1/Z2 走廊；不越界 |x|≤14.17、|y|≤7.67、z∈[0,4.0]；
  - 不新建隧道/穿廊/顶板；不修改任何既有模块。

窄缝规避设计（C6）：机器人包络 0.30×0.24×0.30 m，校验器把"两块均 ≥0.10 m
高、且至少一块落地（min z ≤ 0.45 m）的实体"之间 <0.30 m 的间隙判为卡死槽。
因此：贴装在悬挑平台/高台边缘、下方有落地实体的细节件，其水平间隙必然 <0.30 m，
本模块**一律不建**；只保留 (a) 落地低矮锚座（高 <0.10 m，不构成卡高），
(b) 承托墙/柱本身落地、且与其它落地实体水平间距 ≥0.30 m 的压顶/肋条，
(c) 高台上不落地围栏之间的肋条（双方底面 z>0.45 m，不构成卡位）。

坐标约定：原点=战场中心；+x=蓝方，-x=红方；+y=宽边；z 向上，地面 z=0；单位米。
geom 名称一律前缀 ``dstruct_``。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# ---------------------------------------------------------------------------
# 接触物理参数（tools/phys_params/contact_params.json -> building_shell）
#   friction = [0.5, 0.005, 0.0001]
#   solref   = [0.008, 1.0]
#   solimp   = [0.95, 0.99, 0.001, 0.5, 2]
#   margin   = 0.0 ; condim = 3
# ---------------------------------------------------------------------------
_CONTACT = (
    'contype="1" conaffinity="1" condim="3" '
    'friction="0.5 0.005 0.0001" '
    'solref="0.008 1" solimp="0.95 0.99 0.001 0.5 2" margin="0"'
)

_PARAMS = json.loads(
    (Path(__file__).resolve().parent / "PARAMS_d_structures.json").read_text(encoding="utf-8")
)

_RGBA = {
    "red":  {"shell": [0.72, 0.24, 0.20, 1.0], "trim": [0.42, 0.16, 0.14, 1.0]},
    "blue": {"shell": [0.22, 0.36, 0.74, 1.0], "trim": [0.15, 0.23, 0.44, 1.0]},
}
_NEUTRAL = [0.38, 0.38, 0.42, 1.0]
_GREEN = [0.20, 0.75, 0.35, 1.0]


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


def _side(key: str) -> str:
    return "red" if key.endswith("_red") else "blue"


# ---------------------------------------------------------------------------
# 1. 基地 base_red / base_blue —— 两端落地锚座（低矮，高 <0.10 m）
# ---------------------------------------------------------------------------
def _emit_base(key: str, m: dict, geoms: list) -> None:
    side = _side(key)
    cx, cy = m["center"]
    L = 1.611            # official 总长（x 向）
    p = _PARAMS["base_foot"]
    fx = p["size_x"]["value"]
    fy = p["size_y"]["value"]
    fh = p["height"]["value"]
    rgba = _RGBA[side]["trim"]

    idx = 0
    for sx in (-1, 1):
        foot_x = cx + sx * (L / 2 + fx / 2)
        geoms.append(_row(
            f"dstruct_base_{side}_foot_{idx}", "box",
            f"{fx/2:.4f} {fy/2:.4f} {fh/2:.4f}",
            [foot_x, cy, fh / 2], rgba,
        ))
        idx += 1


# ---------------------------------------------------------------------------
# 2. 前哨站 outpost_red / outpost_blue —— 底板两端落地锚垫（低矮）
# ---------------------------------------------------------------------------
def _emit_outpost(key: str, m: dict, geoms: list) -> None:
    side = _side(key)
    cx, cy = m["center"]
    plate_x, _ = m["base_plate"]
    p = _PARAMS["outpost_pad"]
    px = p["size_x"]["value"]
    py = p["size_y"]["value"]
    ph = p["height"]["value"]
    rgba = _RGBA[side]["trim"]

    idx = 0
    for sx in (-1, 1):
        pad_x = cx + sx * (plate_x / 2 + px / 2)
        geoms.append(_row(
            f"dstruct_outpost_{side}_pad_{idx}", "box",
            f"{px/2:.4f} {py/2:.4f} {ph/2:.4f}",
            [pad_x, cy, ph / 2], rgba,
        ))
        idx += 1


# ---------------------------------------------------------------------------
# 3. 堡垒 fort_red / fort_blue —— 护墙压顶条
# ---------------------------------------------------------------------------
def _emit_fort(key: str, m: dict, geoms: list) -> None:
    side = _side(key)
    cx, cy = m["center"]
    inner_w = float(m["inner_width"])
    t = float(m["plate_t"])
    h_total = float(m["height"])
    L = 1.20                       # assumption（沿用 structures 模块沿 x 长度）

    cap = _PARAMS["fort_cap"]
    ch = cap["height"]["value"]
    ct = cap["thickness_y"]["value"]
    shell = _RGBA[side]["shell"]

    wall_y = inner_w / 2 + t / 2
    idx = 0
    for sgn in (-1, 1):
        geoms.append(_row(
            f"dstruct_fort_{side}_cap_{idx}", "box",
            f"{L/2:.4f} {ct/2:.4f} {ch/2:.4f}",
            [cx, cy + sgn * wall_y, h_total + ch / 2], shell,
        ))
        idx += 1


# ---------------------------------------------------------------------------
# 4. 雷达基座 radar_base_red / radar_base_blue —— 立柱落地锚座
# ---------------------------------------------------------------------------
def _emit_radar(key: str, m: dict, geoms: list) -> None:
    side = _side(key)
    cx, cy = m["center"]

    anc = _PARAMS["radar_anchor"]
    ab = anc["size_xy"]["value"]
    ah = anc["height"]["value"]
    off = anc["offset"]["value"]

    trim = _RGBA[side]["trim"]

    # 立柱落地锚座（4 块，落地 z=0，高 0.06 m <0.10 m）
    # 注：高台平台贴边界围栏（距场地边界墙 <0.30 m），按 C6 卡位规则不在平台
    # 边缘加周向肋条/挡条；平台顶面细节本版本不建，见 reports/22 未建模清单。
    idx = 0
    for sx in (-1, 1):
        for sy in (-1, 1):
            geoms.append(_row(
                f"dstruct_radar_{side}_anchor_{idx}", "box",
                f"{ab/2:.4f} {ab/2:.4f} {ah/2:.4f}",
                [cx + sx * off, cy + sy * off, ah / 2], trim,
            ))
            idx += 1


# ---------------------------------------------------------------------------
# 5. 能量机关 energy_mechanism_red / _blue —— 底座螺栓座 + 转盘分度指示块
# ---------------------------------------------------------------------------
def _emit_energy(key: str, m: dict, geoms: list) -> None:
    side = _side(key)
    cx, cy = m["center"]
    diameter = float(m["diameter"])
    h_total = float(m["height"])
    base_h = float(m["base_h"])

    boss = _PARAMS["energy_boss"]
    bb = boss["size_xy"]["value"]
    bh = boss["height"]["value"]
    ring_r = boss["ring_radius"]["value"]
    n_boss = int(boss["count"]["value"])

    rim = _PARAMS["energy_rim"]
    rx = rim["size_x"]["value"]
    ry = rim["size_y"]["value"]
    rh = rim["height"]["value"]
    rim_r = rim["ring_radius"]["value"]
    n_rim = int(rim["count"]["value"])

    trim = _RGBA[side]["trim"]
    shell = _RGBA[side]["shell"]

    # 底座周向螺栓压板（均布于 ring_r 圆；与立柱水平间距 ≥0.30 m）
    idx = 0
    for k in range(n_boss):
        ang = 2 * math.pi * k / n_boss
        bx = cx + ring_r * math.cos(ang)
        by = cy + ring_r * math.sin(ang)
        geoms.append(_row(
            f"dstruct_energy_{side}_boss_{idx}", "box",
            f"{bb/2:.4f} {bb/2:.4f} {bh/2:.4f}",
            [bx, by, base_h + bh / 2], trim,
        ))
        idx += 1

    # 转盘周向分度指示块（5 块，72° 均布；复现官方 5 臂分度）
    idx = 0
    for k in range(n_rim):
        ang = 2 * math.pi * k / n_rim + math.pi / 2
        bx = cx + rim_r * math.cos(ang)
        by = cy + rim_r * math.sin(ang)
        geoms.append(_row(
            f"dstruct_energy_{side}_rim_{idx}", "box",
            f"{rx/2:.4f} {ry/2:.4f} {rh/2:.4f}",
            [bx, by, h_total + rh / 2], shell,
        ))
        idx += 1


_DISPATCH = {
    "base_red": _emit_base, "base_blue": _emit_base,
    "outpost_red": _emit_outpost, "outpost_blue": _emit_outpost,
    "fort_red": _emit_fort, "fort_blue": _emit_fort,
    "radar_base_red": _emit_radar, "radar_base_blue": _emit_radar,
    "dart_station_red": None, "dart_station_blue": None,
    "energy_mechanism_red": _emit_energy, "energy_mechanism_blue": _emit_energy,
}


def emit(spec: dict) -> dict:
    """标准模块接口：返回 worldbody 静态几何 XML 行。

    返回 ``{"geoms": [...], "bodies": [], "assets": [], "lights": []}``。
    所有实体 geom 挂在 worldbody 下（无 joint），contype/conaffinity=1，
    接触参数取自 contact_params.json 的 building_shell 推荐值。
    """
    geoms: list[str] = []
    mods = (spec.get("modules", {}) or {})
    for key, fn in _DISPATCH.items():
        m = mods.get(key)
        if not m or fn is None:
            continue
        fn(key, m, geoms)
    return {"geoms": geoms, "bodies": [], "assets": [], "lights": []}
