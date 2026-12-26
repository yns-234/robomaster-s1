# -*- coding: utf-8 -*-
"""
module_d_highland.py
====================
Wave-3 A4 · 高地 / 公路细节增量细化（边缘 LED 灯带版 R2，2026-12-23 用户拍板）。

职责（只做增量，不重建既有模块）：
- 在中央高地平台顶面四边贴装 LED 灯带（南北两边在两条中央坡道处断开）；
- 在两侧梯形高地顶面中线各贴装一条 LED 灯带。

【2026-12-22 用户硬性纠正 · 最高优先级约束】
  - 中央高地是**实心抬升平台**，**没有隧道**；本模块绝不新增隧道 / 穿廊 / 顶板 /
    隧道墙几何，也不在平台内部开洞。
  - 公路区是**地面层**，无 0.40 m 抬升 deck；本模块不引入任何 deck 几何。

【为什么只建灯带】
  官方 2025 截图（ref_images/RMUC2025_user_screenshot_20261222.png）显示平台与高地
  顶面**没有护栏、没有立柱**，边缘只有贴边的红/蓝 LED 灯带；用户 2026-12-23 确认
  截图中那两条带灯带的长条结构就是中央高地的边/坡道。因此旧版的护栏 / 防滑条 / 压条
  全部不建，改为边缘灯带（旧版备份为 module_d_highland.py.bak_wave3_v1）。

硬规则（WAVE3_CONTRACT.md §1）：
  - 每个新 geom 都是真实碰撞实体：``contype=1 conaffinity=1 condim=3 margin=0``；
  - 接触参数取 ``tools/phys_params/contact_params.json`` → surfaces.high_ground；
  - 灯带底面与平台/高地顶面共面贴合（间隙 0），不悬空、不嵌入；
  - 不进入 keep-clear Z1/Z2；与既有 geom 间隙 ≥0.30 m 或贴合；
  - 全部在 |x|≤14.17、|y|≤7.67、z∈[0,4.0] 包络内。

数值出处见同目录 ``PARAMS_d_highland.json``（official / assumption / derived + ref）。
"""

from __future__ import annotations

import json
from pathlib import Path

_PARAMS_PATH = Path(__file__).with_name("PARAMS_d_highland.json")

_DEFAULT_CONTACT = {
    "friction": "0.7 0.005 0.0001",
    "solref": "0.008 1",
    "solimp": "0.95 0.99 0.001 0.5 2",
    "margin": "0",
    "condim": "3",
}


def _load_params() -> dict:
    try:
        return json.loads(_PARAMS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _pf(params: dict, key: str, default):
    entry = params.get(key) or {}
    return entry.get("value", default)


def emit(spec: dict) -> dict:
    """标准模块接口：返回 ``{"geoms", "bodies", "assets", "lights"}``。"""
    params = _load_params()
    mods = spec.get("modules", {}) or {}
    ch = mods.get("central_high", {}) or {}

    size_xy = _pf(params, "central_size_xy", [8.93, 7.74])
    hx = float(ch.get("size_xy", size_xy)[0]) / 2.0
    hy = float(ch.get("size_xy", size_xy)[1]) / 2.0
    top_z = float(ch.get("height", _pf(params, "central_height", 0.4)))

    w = float(_pf(params, "strip_width", 0.04))
    h = float(_pf(params, "strip_height", 0.02))
    inset = float(_pf(params, "edge_inset", 0.02))
    ramp_gap = float(_pf(params, "ramp_gap", 0.30))
    ramp_w = float(_pf(params, "ramp_width", 1.6))

    red = " ".join(str(v) for v in _pf(params, "strip_rgba_red", [0.95, 0.35, 0.10, 1.0]))
    blue = " ".join(str(v) for v in _pf(params, "strip_rgba_blue", [0.10, 0.75, 0.85, 1.0]))
    emission = float(_pf(params, "strip_emission", 0.55))

    contact = dict(_DEFAULT_CONTACT)
    for k, v in (_pf(params, "contact", {}) or {}).items():
        contact[k] = " ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)

    assets = [
        f'    <material name="dhigh_mat_red" rgba="{red}" metallic="0.0" '
        f'roughness="0.35" emission="{emission}"/>',
        f'    <material name="dhigh_mat_blue" rgba="{blue}" metallic="0.0" '
        f'roughness="0.35" emission="{emission}"/>',
    ]

    geoms: list[str] = []
    zc = top_z + h / 2.0
    zh = h / 2.0

    def _box(name: str, x0: float, x1: float, y0: float, y1: float, mat: str) -> None:
        geoms.append(
            f'    <geom name="{name}" type="box" '
            f'pos="{(x0 + x1) / 2.0:.4f} {(y0 + y1) / 2.0:.4f} {zc:.4f}" '
            f'size="{(x1 - x0) / 2.0:.4f} {(y1 - y0) / 2.0:.4f} {zh:.4f}" '
            f'contype="1" conaffinity="1" condim="{contact["condim"]}" '
            f'friction="{contact["friction"]}" solref="{contact["solref"]}" '
            f'solimp="{contact["solimp"]}" margin="{contact["margin"]}" '
            f'material="{mat}"/>'
        )

    # ---- 1) 中央高地平台顶面四边 ------------------------------------------ #
    # 东西两边：通长（y 方向），贴装在平台顶面边缘内侧。
    _box("dhigh_central_west", -(hx - inset), -(hx - inset - w),
         -(hy - inset), +(hy - inset), "dhigh_mat_red")
    _box("dhigh_central_east", +(hx - inset - w), +(hx - inset),
         -(hy - inset), +(hy - inset), "dhigh_mat_blue")

    # 南北两边：在两条中央坡道（x∈[-ramp_w/2, +ramp_w/2]）两侧各留 ramp_gap 断开。
    x_in = hx - inset - w            # 与东西灯带内缘共面（贴合，不重叠）
    x_cut = ramp_w / 2.0 + ramp_gap
    for tag, y0, y1 in (("north", +(hy - inset - w), +(hy - inset)),
                        ("south", -(hy - inset), -(hy - inset - w))):
        _box(f"dhigh_central_{tag}_w", -x_in, -x_cut, y0, y1, "dhigh_mat_red")
        _box(f"dhigh_central_{tag}_e", +x_cut, +x_in, y0, y1, "dhigh_mat_blue")

    # ---- 2) 两侧梯形高地顶面中线 ------------------------------------------ #
    for tag, key, mat in (("red", "trap_red_top", "dhigh_mat_red"),
                          ("blue", "trap_blue_top", "dhigh_mat_blue")):
        top = _pf(params, key, None)
        if not top:
            continue
        tx0, tx1 = float(top["x"][0]) + inset, float(top["x"][1]) - inset
        tyc = (float(top["y"][0]) + float(top["y"][1])) / 2.0
        _box(f"dhigh_trap_{tag}_ridge", tx0, tx1, tyc - w / 2.0, tyc + w / 2.0, mat)

    return {"geoms": geoms, "bodies": [], "assets": assets, "lights": []}
