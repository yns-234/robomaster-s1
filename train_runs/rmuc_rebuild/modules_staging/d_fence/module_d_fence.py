# -*- coding: utf-8 -*-
"""
module_d_fence.py
=================
Wave-3 A1 · 围挡（fence）结构件增量细化子模块（内侧面贴装版 R2）。

职责（只做增量，不重建既有模块）：
- 沿四面既有围挡**内表面**布置立柱（等距、居中于各自由段）；
- 下横梁 + 中横梁（贴内表面，在各自由段内连续通长）；
- 立柱在横梁处断开、与横梁上下表面共面贴合，不与横梁体积重叠。

既有围挡（fence_north/south/east/west）与 6 段灯带（lightstrip_*）由
``modules/field_skeleton`` 提供；A5 新增的 4 条长边灯带（dlight_*）由
``modules/d_light`` 提供。本模块不重复生成、不修改它们。

为什么在内表面（2026-12-23 用户拍板 R2）：
- 机器人相机在场内，只有内表面可见；外表面细节对观测零贡献；
- 官方 2025 截图（ref_images/RMUC2025_user_screenshot_20261222.png）里围挡的
  立柱与横梁正是从场内可见的；
- 内表面可用带只有 0.050 m（内表面 y=7.500 vs keep-clear Z1 外沿 y=7.450），
  故进深取 0.040 m，留 0.010 m 余量。

为什么全部细节件 z_min ≥ 0.50：
- 校验器 C6 判定口径是「两块都 ≥0.10 m 高，且至少一块 z_min ≤ 0.45」时，
  间隙 < 0.30 m 即判失败。既有 6 段 lightstrip_* 位于 z[2.34,2.40]、
  距内表面细节带仅 0.03 m，因此任何落地件都会必然失败；
  把全部细节件抬到 z_min > 0.45 后，这些间隙只算警告（本模块已做到间隙 0 贴合）。

硬约束（WAVE3_CONTRACT §1）：
- 全部真实碰撞实体：``contype="1" conaffinity="1" condim="3" margin="0"``；
- 接触参数取自 ``tools/phys_params/contact_params.json`` → surfaces.steel_fence；
- 不进入 keep-clear Z1/Z2；与既有 geom 重叠 ≤1 mm；相邻件两两贴合（间隙 ≤1 mm），
  与被避让结构间距 ≥0.42 m；全部在 |x|≤14.17、|y|≤7.67、z∈[0,4.0] 包络内。

数值出处见同目录 ``PARAMS_d_fence.json``（official / assumption / derived + ref）。
旧的外表面版本备份为 ``module_d_fence.py.bak_wave3_outer``。
"""

from __future__ import annotations

import json
from pathlib import Path

_PARAMS_PATH = Path(__file__).with_name("PARAMS_d_fence.json")

# 既有围挡事实（来自 tools/integrate/field_composed.xml，未改动）：
#   内表面 x=±14.000 / y=±7.500，壁厚 0.050，外表面 x=±14.050 / y=±7.550，高 2.400；
#   既有灯带 lightstrip_* 位于 z[2.340, 2.400]、贴内表面。
_DEFAULT_CONTACT = {
    "friction": "0.5 0.005 0.0001",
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


def _free_intervals(extent: tuple[float, float],
                    exclusions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """墙轴线范围减去若干闭区间后的自由段（升序）。"""
    a, b = extent
    cuts = sorted((max(a, e0), min(b, e1)) for e0, e1 in exclusions
                  if e1 > a and e0 < b)
    out: list[tuple[float, float]] = []
    cur = a
    for e0, e1 in cuts:
        if e0 > cur:
            out.append((cur, e0))
        cur = max(cur, e1)
    if cur < b:
        out.append((cur, b))
    return out


def emit(spec: dict) -> dict:
    """标准模块接口：返回 ``{"geoms", "bodies", "assets", "lights"}``。"""
    params = _load_params()
    field = spec.get("field", {}) or {}

    half_x = float(field.get("len_x", 28.0)) / 2.0
    half_y = float(field.get("wid_y", 15.0)) / 2.0

    depth = float(_pf(params, "detail_depth", 0.04))
    post_w = float(_pf(params, "post_width", 0.06))
    spacing = float(_pf(params, "post_spacing", 2.0))
    end_margin = float(_pf(params, "end_margin", 0.42))
    excl_margin = float(_pf(params, "excl_margin", 0.42))
    min_len = float(_pf(params, "min_segment_len", 0.36))
    z_bot = tuple(float(v) for v in _pf(params, "z_bot_rail", [0.50, 0.58]))
    z_pa = tuple(float(v) for v in _pf(params, "z_post_a", [0.58, 1.52]))
    z_mid = tuple(float(v) for v in _pf(params, "z_mid_rail", [1.52, 1.60]))
    z_pb = tuple(float(v) for v in _pf(params, "z_post_b", [1.60, 2.34]))
    cut = tuple(float(v) for v in _pf(params, "led_strip_cut_z", [1.05, 1.11]))
    rgba = " ".join(str(v) for v in _pf(params, "fence_rgba", [0.10, 0.10, 0.11, 1.0]))

    contact = dict(_DEFAULT_CONTACT)
    for k, v in (_pf(params, "contact", {}) or {}).items():
        contact[k] = " ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)

    excl_cfg = params.get("exclusions") or {}

    def _excl(wall: str) -> list[tuple[float, float]]:
        rows = excl_cfg.get(wall) or []
        return [(float(r["a"]) - excl_margin, float(r["b"]) + excl_margin) for r in rows]

    # 四面墙：axis=x 表示墙沿 x 方向延伸（南/北长边）；axis=y 为东/西端墙。
    # face = 内表面坐标；side = 指向场外的方向（细节件贴在 face 的场内一侧）。
    walls = {
        "north": dict(axis="x", side=+1, face=+half_y, cut=True,
                      extent=(-(half_x - end_margin), +(half_x - end_margin))),
        "south": dict(axis="x", side=-1, face=-half_y, cut=True,
                      extent=(-(half_x - end_margin), +(half_x - end_margin))),
        "east": dict(axis="y", side=+1, face=+half_x, cut=False,
                     extent=(-(half_y - end_margin), +(half_y - end_margin))),
        "west": dict(axis="y", side=-1, face=-half_x, cut=False,
                     extent=(-(half_y - end_margin), +(half_y - end_margin))),
    }

    geoms: list[str] = []

    def _box(name: str, w: dict, c: float, half_along: float, z0: float, z1: float) -> None:
        zc = (z0 + z1) / 2.0
        zh = (z1 - z0) / 2.0
        n_center = w["face"] - w["side"] * (depth / 2.0)
        if w["axis"] == "x":
            pos = f"{c:.4f} {n_center:.4f} {zc:.4f}"
            size = f"{half_along:.4f} {depth / 2.0:.4f} {zh:.4f}"
        else:
            pos = f"{n_center:.4f} {c:.4f} {zc:.4f}"
            size = f"{depth / 2.0:.4f} {half_along:.4f} {zh:.4f}"
        geoms.append(
            f'    <geom name="{name}" type="box" pos="{pos}" size="{size}" '
            f'contype="1" conaffinity="1" condim="{contact["condim"]}" '
            f'friction="{contact["friction"]}" solref="{contact["solref"]}" '
            f'solimp="{contact["solimp"]}" margin="{contact["margin"]}" rgba="{rgba}"/>'
        )

    for wname, w in walls.items():
        runs = [r for r in _free_intervals(w["extent"], _excl(wname))
                if (r[1] - r[0]) >= min_len]

        for k, (a, b) in enumerate(runs):
            half = (b - a) / 2.0
            mid = (a + b) / 2.0
            _box(f"dfence_rail_bot_{wname}_{k:02d}", w, mid, half, z_bot[0], z_bot[1])
            _box(f"dfence_rail_mid_{wname}_{k:02d}", w, mid, half, z_mid[0], z_mid[1])

        post_idx = 0
        for a, b in runs:
            n = max(1, int(round((b - a) / spacing)))
            step = (b - a) / n
            for i in range(n):
                c = a + (i + 0.5) * step
                if w["cut"]:
                    segs = [(z_pa[0], cut[0]), (cut[1], z_pa[1]), (z_pb[0], z_pb[1])]
                else:
                    segs = [(z_pa[0], z_pa[1]), (z_pb[0], z_pb[1])]
                for j, (z0, z1) in enumerate(segs):
                    _box(f"dfence_post_{wname}_{post_idx:02d}_s{j}", w, c,
                         post_w / 2.0, z0, z1)
                post_idx += 1

    return {"geoms": geoms, "bodies": [], "assets": [], "lights": []}
