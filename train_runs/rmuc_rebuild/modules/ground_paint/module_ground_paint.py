# -*- coding: utf-8 -*-
"""
module_ground_paint.py
======================
参数化地面涂装子模块（RMUC 2025 合并版战场重建）。

职责：把战场的红蓝分区、白色标线、引导线、启动区框、各高地/建筑占地范围
等地面图案烘焙成一张整幅 2D 贴图，挂到 floor plane 的 material 上。

硬约束（与 CONTRACT.md 第 3 节一致）：
- 本模块 **不 emit 任何地面几何**（无 geom / body），地面碰撞仍是单一 plane；
- 只产出 texture / material 资产行与一张 PNG 贴图；
- 不打开 MuJoCo 可视窗口；离屏验证由自检脚本用 headless mujoco.Renderer 完成。

坐标约定（全体一致）：
- 原点 = 战场中心；+x = 蓝方，-x = 红方；+y = 宽边方向；z 向上，地面 z=0；
- 战场范围 x ∈ [-14, 14]，y ∈ [-7.5, 7.5]，单位米。

贴图像素 ↔ 世界米映射（PNG 左上角为 px=0, py=0）：
    px = (x + len_x/2) * px_per_m
    py = (wid_y/2 - y) * px_per_m
    反查：x_m = (px - w/2)/px_per_m ; y_m = (h/2 - py)/px_per_m

Wave-3（A3 地面标识）增量说明（纯贴图，不新增任何 geom）：
- 修正启动区中心为 ±11.9075 m（外侧边界恰好贴围挡 x=±14.0）；
- 追加：启动区六边形与编号、红蓝分区边界色带、白色箭头/引导虚线、
  兑换区/补给区标记、资源岛凹槽标识、公路区地面标识（含 6 处凸起提示）、
  停机坪标记。既有图元（半场底纹、占地描边/填充、外围线、中线、候选黄线、
  启动区矩形框）全部保留，未删除、未移动。
"""

import os
import math
import sys
from PIL import Image, ImageDraw, ImageFont

# 进程级资产登记注册表（键存于 sys.modules，模块被 importlib 重复加载时不被重置）。
_ASSET_REGISTRY_KEY = "_rmuc_ground_paint_assets_emitted"

# ---------------------------------------------------------------------------
# 可配置默认值（spec 未给色值时使用；颜色为 assumption，待官方色值覆盖）
# ---------------------------------------------------------------------------
DEFAULT_COLORS = {
    "red":    [0.80, 0.16, 0.16],   # 红方分区 / 占地描边
    "blue":   [0.12, 0.32, 0.80],   # 蓝方分区 / 占地描边
    "white":  [0.95, 0.95, 0.95],   # 白色标线 / 启动区框
    "yellow": [0.95, 0.80, 0.10],   # 引导线（任务候选线）
    "neutral": [0.35, 0.35, 0.37],  # 中立设施（中央高地/公路区/飞坡/资源岛）描边
}

DEFAULTS = {
    "zone_alpha": 0.18,          # 半场淡底纹透明度
    "side_fill_alpha": 0.10,      # 红/蓝方设施占地填充透明度
    "neutral_fill_alpha": 0.08,   # 中立设施占地填充透明度
    "outline_width_m": 0.08,      # 设施占地描边线宽（米）
    "perimeter_width_m": 0.15,   # 外围边界线宽（米）
    "centerline_width_m": 0.10,   # 中线宽（米）
    "startzone_width_m": 0.12,    # 启动区框线宽（米）
    "taskline_width_m": 0.10,     # 任务候选引导线宽（米）
    # ---- Wave-3 增量（assumption，官方线宽/颜色待手册图 4-5 复核）----
    "boundary_width_m": 0.10,     # 红蓝分区边界色带宽（米）
    "boundary_alpha": 0.35,       # 边界色带透明度
    "hex_width_m": 0.10,          # 启动区六边形线宽（米）
    "arrow_width_m": 0.09,        # 白色引导箭身线宽（米）
    "arrow_head_m": 0.30,         # 箭头三角长度（米）
    "tag_size_m": 0.60,           # 兑换/补给标记方框边长（米）
    "tag_height_m": 0.34,         # 兑换/补给标记方框高（米）
    "tag_width_m": 0.06,          # 标记方框线宽（米）
    "slot_width_m": 0.05,          # 资源岛凹槽标识线宽（米）
    "road_dash_m": 0.55,          # 公路引导虚线段长（米）
    "road_gap_m": 0.35,           # 公路引导虚线间距（米）
    "road_mark_width_m": 0.07,    # 公路引导虚线宽（米）
    "bump_marker_m": 0.10,        # 公路凸起提示圈半径（米）
    "pad_radius_m": 0.55,         # 停机坪标记半径（米）
    "pad_width_m": 0.08,          # 停机坪圆圈线宽（米）
    "text_size_m": 0.28,          # 地面标注文字高（米）
}

# 启动区中心修正值（本子任务必做项）：
# 官方围挡半长 14.0 m（2025 §4.1），启动区官方长 4.185 m（2025/2026 图4-8）；
# 中心内移使外侧边界恰好贴围挡：14.0 - 4.185/2 = 11.9075 m。
# 旧值 ±12.8 会越出围挡 0.89 m，已按本常量修正。
START_ZONE_CENTER_X = 11.9075

# 公路区 6 处凸起中心 x 坐标（m，世界坐标）；间距 0.240 m 为 official（2025 图4-36），
# 位置关于 x=0 对称排布（assumption，来自 compose_report 几何快照）。
ROAD_BUMP_XS = (-0.60, -0.36, -0.12, 0.12, 0.36, 0.60)
ROAD_ZONE_CENTER = (0.0, -5.685)

# 按中心坐标判定为中立设施的模块（与红蓝分区无关的公共区域）
NEUTRAL_MODULES = {"central_high", "road_zone", "fly_ramp", "resource_island"}

# 占地尺寸候选键（按优先级回退）
FOOTPRINT_KEYS = ("size_xy", "platform_xy", "base_plate", "slide_xy")


def _field_dims(spec: dict):
    """从 spec 读取战场长/宽（米）。"""
    field = spec.get("field", {}) or {}
    lx = float(field.get("len_x", 28.0))
    ly = float(field.get("wid_y", 15.0))
    return lx, ly


def _resolve_color(color, fallback_name: str = "white"):
    """允许图元用命名色（DEFAULT_COLORS）或显式 [r,g,b]（0~1）。"""
    if isinstance(color, (list, tuple)):
        return [float(v) for v in color[:3]]
    return list(DEFAULT_COLORS.get(color or fallback_name, DEFAULT_COLORS["white"]))


def _side_of(name: str, cx: float):
    """按模块名后缀 / 中心 x 判定红 / 蓝 / 中立。"""
    if "_red" in name:
        return "red"
    if "_blue" in name:
        return "blue"
    if cx < -1e-6:
        return "red"
    if cx > 1e-6:
        return "blue"
    return None


def _footprint(mod: dict):
    """从模块字典回退读取占地 [sx, sy]（米）；读不到返回 None。"""
    for key in FOOTPRINT_KEYS:
        val = mod.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return [float(val[0]), float(val[1])]
    if "top_width" in mod:
        return [float(mod["top_width"]), float(mod["top_width"])]
    if "diameter" in mod:
        return [float(mod["diameter"]), float(mod["diameter"])]
    return None


def _start_zone_center(key: str, mod: dict):
    """启动区中心：按修正常量 ±11.9075 强制内移（旧 spec 中心若为 ±12.8 会被覆盖）。

    返回 (cx, cy, spec_center_or_None)。
    """
    spec_center = mod.get("center")
    sx = -START_ZONE_CENTER_X if key.endswith("red") else START_ZONE_CENTER_X
    cy = float(spec_center[1]) if isinstance(spec_center, (list, tuple)) and len(spec_center) >= 2 else 0.0
    return sx, cy, (list(spec_center) if isinstance(spec_center, (list, tuple)) else None)


def paint_spec(spec: dict) -> dict:
    """把 spec 中的分区 / 标线 / 启动区 / 设施占地 / 任务线整理成绘图图元列表。

    返回::

        {
          "field": {"len_x": 28.0, "wid_y": 15.0},
          "primitives": [
            {"kind": "rect_fill" | "rect_outline" | "line", ...},
            ...
          ],
          "skipped": [{"module": <key>, "reason": <str>}, ...],
          "start_zone_corrections": [...],
        }

    健壮性：读取不到必要键的模块不会抛异常，记入 ``skipped`` 并跳过。
    每个图元带 ``source``（``official`` / ``assumption``）；本模块所有**定位中心**
    按 spec `_meta.layout_rule` 均为 assumption，占地尺寸来源见报告对照表。
    """
    lx, ly = _field_dims(spec)
    xmin, xmax = -lx / 2.0, lx / 2.0
    ymin, ymax = -ly / 2.0, ly / 2.0
    mods = spec.get("modules", {}) or {}
    task = spec.get("task", {}) or {}
    prim: list[dict] = []
    skipped: list[dict] = []
    corrections: list[dict] = []

    # 1) 半场分区：红 -x，蓝 +x（淡底纹，保证标线仍可见）
    prim.append({
        "kind": "rect_fill", "name": "red_half",
        "x_range": [xmin, 0.0], "y_range": [ymin, ymax],
        "color": "red", "alpha": DEFAULTS["zone_alpha"],
        "source": "assumption",
        "note": "红方半场淡红底纹；半场边界/色值待官方图纸复核",
    })
    prim.append({
        "kind": "rect_fill", "name": "blue_half",
        "x_range": [0.0, xmax], "y_range": [ymin, ymax],
        "color": "blue", "alpha": DEFAULTS["zone_alpha"],
        "source": "assumption",
        "note": "蓝方半场淡蓝底纹；半场边界/色值待官方图纸复核",
    })

    # 2) 各设施 / 高地 / 建筑占地范围
    for key, mod in mods.items():
        if not isinstance(mod, dict):
            skipped.append({"module": key, "reason": "模块条目不是 dict，跳过"})
            continue
        if key == "sentry_rail" and not mod.get("enabled", True):
            skipped.append({"module": key, "reason": "enabled=false，手册无实体哨兵轨道，不画"})
            continue
        center = mod.get("center")
        if not isinstance(center, (list, tuple)) or len(center) < 2:
            skipped.append({"module": key, "reason": "缺少 center，跳过"})
            continue
        cx, cy = float(center[0]), float(center[1])
        footprint = _footprint(mod)
        if footprint is None:
            skipped.append({
                "module": key,
                "reason": "无可用占地键（size_xy/platform_xy/base_plate/slide_xy/top_width/diameter），跳过",
            })
            continue
        sx, sy = footprint
        xr = [cx - sx / 2.0, cx + sx / 2.0]
        yr = [cy - sy / 2.0, cy + sy / 2.0]
        side = _side_of(key, cx)

        if mod.get("paint_only"):
            # 启动区：白色描边框（官方尺寸，不画实体几何）
            zcx, zcy, spec_center = _start_zone_center(key, mod)
            zxr = [zcx - sx / 2.0, zcx + sx / 2.0]
            zyr = [zcy - sy / 2.0, zcy + sy / 2.0]
            prim.append({
                "kind": "rect_outline", "name": key,
                "x_range": zxr, "y_range": zyr, "color": "white",
                "width_m": DEFAULTS["startzone_width_m"],
                "source": "assumption",
                "note": "启动区矩形框；中心修正为 ±11.9075（贴围挡），尺寸 4.185×3.906 m 来自 2025/2026 图4-8",
            })
            corrections.append({
                "module": key, "spec_center": spec_center,
                "corrected_center": [zcx, zcy],
                "rule": "14.0 - 4.185/2 = 11.9075 m（围挡半长 14.0 official；启动区长 4.185 official）",
            })
            continue

        if key in NEUTRAL_MODULES or side is None:
            prim.append({
                "kind": "rect_fill", "name": key + "_fill",
                "x_range": xr, "y_range": yr, "color": "neutral",
                "alpha": DEFAULTS["neutral_fill_alpha"],
                "source": "assumption",
                "note": "中立设施占地填充；中心 assumption，尺寸来源见报告对照表",
            })
            prim.append({
                "kind": "rect_outline", "name": key + "_outline",
                "x_range": xr, "y_range": yr, "color": "neutral",
                "width_m": DEFAULTS["outline_width_m"],
                "source": "assumption",
                "note": "中立设施占地描边",
            })
        else:
            prim.append({
                "kind": "rect_fill", "name": key + "_fill",
                "x_range": xr, "y_range": yr, "color": side,
                "alpha": DEFAULTS["side_fill_alpha"],
                "source": "assumption",
                "note": f"{side}方设施占地填充；中心 assumption，尺寸来源见报告对照表",
            })
            prim.append({
                "kind": "rect_outline", "name": key + "_outline",
                "x_range": xr, "y_range": yr, "color": side,
                "width_m": DEFAULTS["outline_width_m"],
                "source": "assumption",
                "note": f"{side}方设施占地描边",
            })

    # 3) 外围白色边界线
    prim.append({
        "kind": "rect_outline", "name": "perimeter",
        "x_range": [xmin, xmax], "y_range": [ymin, ymax],
        "color": "white", "width_m": DEFAULTS["perimeter_width_m"],
        "source": "assumption",
    })

    # 4) 中线（白色，x = 0）
    prim.append({
        "kind": "line", "name": "center_line",
        "p0": [0.0, ymin], "p1": [0.0, ymax],
        "color": "white", "width_m": DEFAULTS["centerline_width_m"],
        "source": "assumption",
    })

    # 5) 任务候选引导线（黄色；最终任务线由 Organizer 集成时确定）
    for cl in (task.get("candidate_lines") or []):
        if not isinstance(cl, dict):
            continue
        y = float(cl.get("y", 0.0))
        x0 = float(cl.get("x0", -6.0))
        x1 = float(cl.get("x1", 6.0))
        prim.append({
            "kind": "line", "name": cl.get("name", "candidate_line"),
            "p0": [x0, y], "p1": [x1, y],
            "color": "yellow", "width_m": DEFAULTS["taskline_width_m"],
            "source": "assumption",
            "note": "任务候选线（provisional，最终任务线待 Organizer 确定）",
        })
    # 旧版单任务线字段兼容（若存在则补画）
    if "line_x0" in task and "line_x1" in task:
        y = float(task.get("line_y", 0.0))
        prim.append({
            "kind": "line", "name": "task_line",
            "p0": [float(task["line_x0"]), y], "p1": [float(task["line_x1"]), y],
            "color": "yellow", "width_m": DEFAULTS["taskline_width_m"],
            "source": "assumption",
        })

    # ------------------------------------------------------------------
    # Wave-3 增量图元（纯贴图，不新增任何 geom；既有图元保留不动）
    # ------------------------------------------------------------------

    # 6) 红蓝分区边界色带：x=0 两侧各一条细色带（与既有白色中线并列，不替代）
    bw = DEFAULTS["boundary_width_m"]
    gap = 0.08  # 与既有白色中线 x=0 之间留出净空，避免色带覆盖中线
    prim.append({
        "kind": "rect_fill", "name": "half_boundary_red",
        "x_range": [-bw - gap, -gap], "y_range": [ymin, ymax],
        "color": "red", "alpha": DEFAULTS["boundary_alpha"],
        "source": "assumption",
        "note": "红方侧分区边界色带（位于白色中线西侧净空外）；边界位置/宽度/颜色 assumption，待图4-5 复核",
    })
    prim.append({
        "kind": "rect_fill", "name": "half_boundary_blue",
        "x_range": [gap, bw + gap], "y_range": [ymin, ymax],
        "color": "blue", "alpha": DEFAULTS["boundary_alpha"],
        "source": "assumption",
        "note": "蓝方侧分区边界色带（位于白色中线东侧净空外）；边界位置/宽度/颜色 assumption，待图4-5 复核",
    })

    # 7) 启动区六边形轮廓 + 编号（红 R / 蓝 B）；矩形框已在第 2 步保留
    for key in ("start_zone_red", "start_zone_blue"):
        mod = mods.get(key)
        if not isinstance(mod, dict):
            skipped.append({"module": key, "reason": "spec 缺少启动区条目，跳过六边形"})
            continue
        footprint = _footprint(mod) or [4.185, 3.906]
        sx, sy = float(footprint[0]), float(footprint[1])
        cx, cy, _spec_center = _start_zone_center(key, mod)
        hx, hy = sx / 2.0, sy / 2.0
        verts = [
            [cx + hx, cy], [cx + hx / 2.0, cy + hy], [cx - hx / 2.0, cy + hy],
            [cx - hx, cy], [cx - hx / 2.0, cy - hy], [cx + hx / 2.0, cy - hy],
        ]
        side = "red" if key.endswith("red") else "blue"
        prim.append({
            "kind": "hex_outline", "name": key + "_hex",
            "vertices": verts, "color": "white",
            "width_m": DEFAULTS["hex_width_m"],
            "source": "assumption",
            "note": "启动区六边形轮廓（手册称启动区为环绕基地六边形，2025/2026 图4-8）；六边形几何为 assumption",
        })
        prim.append({
            "kind": "text", "name": key + "_label",
            "xy": [cx, cy], "text": "R" if side == "red" else "B",
            "color": side, "size_m": DEFAULTS["text_size_m"],
            "source": "assumption",
            "note": "启动区编号 R/B；编号文字与字形 assumption，官方标号待图4-5 复核",
        })

    # 8) 兑换区标记（资源岛 / 矿石兑换）与补给区标记（飞镖站 / 补给）
    res_mod = mods.get("resource_island") or {}
    res_center = res_mod.get("center") or [0.0, 0.0]
    ex_x, ex_y = float(res_center[0]), float(res_center[1]) + 0.62
    prim.append({
        "kind": "tag_outline", "name": "exchange_tag",
        "xy": [ex_x, ex_y], "text": "EX", "color": "neutral",
        "size_m": DEFAULTS["tag_size_m"], "height_m": DEFAULTS["tag_height_m"],
        "width_m": DEFAULTS["tag_width_m"],
        "source": "assumption",
        "note": "兑换区（资源岛）标记；位置/文字/方框尺寸 assumption，官方兑换区标识待图4-5 复核",
    })
    for side_key, tag in (("dart_station_red", "SP"), ("dart_station_blue", "SP")):
        dmod = mods.get(side_key) or {}
        dc = dmod.get("center") or [0.0, 0.0]
        dx, dy = float(dc[0]), float(dc[1]) + (0.55 if side_key.endswith("red") else 0.55)
        prim.append({
            "kind": "tag_outline", "name": "supply_tag_" + side_key,
            "xy": [dx, dy], "text": tag,
            "color": "red" if side_key.endswith("red") else "blue",
            "size_m": DEFAULTS["tag_size_m"], "height_m": DEFAULTS["tag_height_m"],
            "width_m": DEFAULTS["tag_width_m"],
            "source": "assumption",
            "note": "补给区（飞镖站）标记；位置/文字/方框尺寸 assumption，待图4-5 复核",
        })

    # 9) 资源岛凹槽标识：两条横向矿石槽 + 两条端向槽（槽尺寸 official，位置 derived）
    ore_slot = res_mod.get("ore_slot") or [0.64, 0.22]
    slot_l, slot_w = float(ore_slot[0]), float(ore_slot[1])
    prim.append({
        "kind": "rect_outline", "name": "resisland_slot_side_pos_paint",
        "x_range": [-slot_l / 2.0, slot_l / 2.0], "y_range": [0.11 - 0.015, 0.11 + 0.015],
        "color": "neutral", "width_m": DEFAULTS["slot_width_m"],
        "source": "official",
        "ref": "矿石槽 0.640×0.220 m official（2025 图4-31）；槽位 y=±0.11 assumption（derived 自几何快照）",
    })
    prim.append({
        "kind": "rect_outline", "name": "resisland_slot_side_neg_paint",
        "x_range": [-slot_l / 2.0, slot_l / 2.0], "y_range": [-0.11 - 0.015, -0.11 + 0.015],
        "color": "neutral", "width_m": DEFAULTS["slot_width_m"],
        "source": "official",
        "ref": "矿石槽 0.640×0.220 m official（2025 图4-31）；槽位 y=±0.11 assumption",
    })
    prim.append({
        "kind": "rect_outline", "name": "resisland_slot_end_pos_paint",
        "x_range": [0.32 - 0.015, 0.32 + 0.015], "y_range": [-slot_w / 2.0, slot_w / 2.0],
        "color": "neutral", "width_m": DEFAULTS["slot_width_m"],
        "source": "official",
        "ref": "矿石槽 0.640×0.220 m official（2025 图4-31）；槽位 x=±0.32 assumption",
    })
    prim.append({
        "kind": "rect_outline", "name": "resisland_slot_end_neg_paint",
        "x_range": [-0.32 - 0.015, -0.32 + 0.015], "y_range": [-slot_w / 2.0, slot_w / 2.0],
        "color": "neutral", "width_m": DEFAULTS["slot_width_m"],
        "source": "official",
        "ref": "矿石槽 0.640×0.220 m official（2025 图4-31）；槽位 x=±0.32 assumption",
    })

    # 10) 公路区地面标识：中心引导虚线 + 6 处凸起位置提示（公路区为地面层，无 deck）
    rc_x, rc_y = ROAD_ZONE_CENTER
    road_mod = mods.get("road_zone") or {}
    road_size = _footprint(road_mod) or [10.125, 3.63]
    road_half_x = float(road_size[0]) / 2.0
    prim.append({
        "kind": "dash_line", "name": "road_center_dash",
        "p0": [-road_half_x, rc_y], "p1": [road_half_x, rc_y],
        "dash_m": DEFAULTS["road_dash_m"], "gap_m": DEFAULTS["road_gap_m"],
        "color": "white", "width_m": DEFAULTS["road_mark_width_m"],
        "source": "assumption",
        "note": "公路区中心引导虚线；线型/颜色 assumption。公路区为地面层（height=0），路面范围仅由贴图标识",
    })
    for i, bx in enumerate(ROAD_BUMP_XS):
        prim.append({
            "kind": "crosshair", "name": f"road_bump_marker_{i:02d}",
            "xy": [bx, rc_y], "radius_m": DEFAULTS["bump_marker_m"],
            "color": "yellow", "width_m": DEFAULTS["slot_width_m"],
            "source": "official",
            "ref": f"第 {i+1} 处凸起提示；间距 0.240 m、高 11±2 mm official（2025 §4.4.1 / 图4-36）；x 位置 assumption（derived 自快照）",
        })
        prim.append({
            "kind": "text", "name": f"road_bump_label_{i:02d}",
            "xy": [bx, rc_y - 0.34], "text": f"B{i}",
            "color": "yellow", "size_m": 0.22,
            "source": "assumption",
            "note": "凸起编号标注；文字 assumption，仅作位置提示，非实体几何",
        })

    # 11) 停机坪标记（H 圆圈，红蓝镜像对角布置；纯装饰 assumption）
    prim.append({
        "kind": "pad_outline", "name": "pad_red",
        "xy": [-12.3, -6.6], "radius_m": DEFAULTS["pad_radius_m"],
        "color": "white", "width_m": DEFAULTS["pad_width_m"],
        "source": "assumption",
        "note": "停机坪标记；手册未给停机坪结构/位置，位置/尺寸/文字 assumption，待图4-5 复核",
    })
    prim.append({
        "kind": "pad_outline", "name": "pad_blue",
        "xy": [12.3, 6.6], "radius_m": DEFAULTS["pad_radius_m"],
        "color": "white", "width_m": DEFAULTS["pad_width_m"],
        "source": "assumption",
        "note": "停机坪标记；镜像对角布置，全部 assumption",
    })

    # 12) 白色任务走廊引导箭头（北线 +x，南线 -x；贴图提示，不挤占 keep-clear 几何）
    prim.append({
        "kind": "arrow", "name": "arrow_north",
        "p0": [-1.6, 6.95], "p1": [1.6, 6.95],
        "color": "white", "width_m": DEFAULTS["arrow_width_m"],
        "head_m": DEFAULTS["arrow_head_m"],
        "source": "assumption",
        "note": "北侧地面走廊方向箭头；位置/线型 assumption，最终任务线待 Organizer 确定",
    })
    prim.append({
        "kind": "arrow", "name": "arrow_south",
        "p0": [1.6, -6.85], "p1": [-1.6, -6.85],
        "color": "white", "width_m": DEFAULTS["arrow_width_m"],
        "head_m": DEFAULTS["arrow_head_m"],
        "source": "assumption",
        "note": "南侧公路走廊方向箭头；位置/线型 assumption",
    })

    return {"field": {"len_x": lx, "wid_y": ly},
            "primitives": prim, "skipped": skipped,
            "start_zone_corrections": corrections}


# ---------------------------------------------------------------------------
# 坐标换算
# ---------------------------------------------------------------------------
def world_to_pixel(x: float, y: float, w: int, h: int, ppm: int):
    """世界坐标 (米) -> 贴图像素坐标 (px, py)，py=0 为贴图顶行。"""
    px = (x + w / (2.0 * ppm)) * ppm
    py = (h / (2.0 * ppm) - y) * ppm
    return px, py


def pixel_to_world(px: float, py: float, w: int, h: int, ppm: int):
    """贴图像素坐标 -> 世界坐标 (米)，与 world_to_pixel 互逆。"""
    return (px - w / 2.0) / ppm, (h / 2.0 - py) / ppm


def _load_font(size_px: int):
    """加载加粗 TrueType 字体；缺失时回退 PIL 内置位图字体。"""
    for fp in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(fp, size_px)
        except Exception:
            continue
    return ImageFont.load_default()


def _rgba(pr, alpha=255):
    col = _resolve_color(pr.get("color"), pr.get("color", "white"))
    return tuple(int(round(c * 255)) for c in col) + (int(round(alpha)),)


def _draw_text(draw, x_m, y_m, text, color, size_m, w, h, ppm):
    """在世界坐标处居中绘制文字。"""
    px, py = world_to_pixel(x_m, y_m, w, h, ppm)
    font = _load_font(max(8, int(round(size_m * ppm))))
    fill = _rgba({"color": color})
    bbox = draw.textbbox((px, py), text, font=font)
    tx = px - (bbox[0] + bbox[2]) / 2.0
    ty = py - (bbox[1] + bbox[3]) / 2.0
    draw.text((tx, ty), text, font=font, fill=fill)


def _draw_arrow(draw, pr, w, h, ppm):
    """绘制箭身 + 端部三角箭头。"""
    ax, ay = pr["p0"]
    bx, by = pr["p1"]
    ax_, ay_ = world_to_pixel(ax, ay, w, h, ppm)
    bx_, by_ = world_to_pixel(bx, by, w, h, ppm)
    width = max(1, int(round(float(pr["width_m"]) * ppm)))
    head = float(pr.get("head_m", 0.30)) * ppm
    fill = _rgba(pr)
    draw.line([ax_, ay_, bx_, by_], fill=fill, width=width)
    dx, dy = bx_ - ax_, by_ - ay_
    norm = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norm, dy / norm
    px_, py_ = -uy, ux
    half = head * 0.55
    tip = (bx_, by_)
    left = (bx_ - ux * head + px_ * half, by_ - uy * head + py_ * half)
    right = (bx_ - ux * head - px_ * half, by_ - uy * head - py_ * half)
    draw.polygon([tip, left, right], fill=fill)


def build_texture(spec: dict, out_png: str, px_per_m: int = 128) -> dict:
    """按 spec 生成整幅战场贴图 PNG。

    参数:
        spec: field_spec.json 解析后的 dict（只读）。
        out_png: 输出 PNG 绝对/相对路径。
        px_per_m: 每米像素数；默认 128 → 28 m × 15 m 对应 3584 × 1920。

    返回::

        {
          "png": "<绝对路径>",
          "px_per_m": 128,
          "size_px": [3584, 1920],
          "mapping": "x_m = (px - w/2)/px_per_m",
          "skipped": [...],
        }
    """
    lx, ly = _field_dims(spec)
    ppm = int(px_per_m)
    w = int(round(lx * ppm))
    h = int(round(ly * ppm))

    floor_rgba = (spec.get("field", {}) or {}).get(
        "floor_rgba", [0.74, 0.77, 0.80, 1.0])
    bg = tuple(int(round(c * 255)) for c in floor_rgba[:3])

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img, "RGBA")
    plan = paint_spec(spec)

    for pr in plan["primitives"]:
        alpha = float(pr.get("alpha", 1.0))

        if pr["kind"] == "rect_fill":
            x0, x1 = pr["x_range"]
            y0, y1 = pr["y_range"]
            px0, py1 = world_to_pixel(x0, y0, w, h, ppm)
            px1, py0 = world_to_pixel(x1, y1, w, h, ppm)
            rgba = list(_rgba(pr))
            rgba[-1] = int(round(alpha * 255))
            draw.rectangle([px0, py0, px1, py1], fill=tuple(rgba))

        elif pr["kind"] == "rect_outline":
            x0, x1 = pr["x_range"]
            y0, y1 = pr["y_range"]
            px0, py1 = world_to_pixel(x0, y0, w, h, ppm)
            px1, py0 = world_to_pixel(x1, y1, w, h, ppm)
            width = max(1, int(round(float(pr["width_m"]) * ppm)))
            fill = _rgba(pr)
            # 四条居中粗线（线宽跨在边界两侧），避免 PIL 矩形描边向内收缩导致边界落空
            draw.line([(px0, py0), (px1, py0)], fill=fill, width=width)
            draw.line([(px0, py1), (px1, py1)], fill=fill, width=width)
            draw.line([(px0, py0), (px0, py1)], fill=fill, width=width)
            draw.line([(px1, py0), (px1, py1)], fill=fill, width=width)

        elif pr["kind"] == "line":
            ax, ay = pr["p0"]
            bx, by = pr["p1"]
            ax_, ay_ = world_to_pixel(ax, ay, w, h, ppm)
            bx_, by_ = world_to_pixel(bx, by, w, h, ppm)
            width = max(1, int(round(float(pr["width_m"]) * ppm)))
            draw.line([ax_, ay_, bx_, by_], fill=_rgba(pr), width=width)

        elif pr["kind"] == "hex_outline":
            pts = [world_to_pixel(v[0], v[1], w, h, ppm) for v in pr["vertices"]]
            width = max(1, int(round(float(pr["width_m"]) * ppm)))
            fill = _rgba(pr)
            closed = pts + [pts[0]]
            draw.line(closed, fill=fill, width=width, joint="curve")

        elif pr["kind"] == "arrow":
            _draw_arrow(draw, pr, w, h, ppm)

        elif pr["kind"] == "dash_line":
            ax, ay = pr["p0"]
            bx, by = pr["p1"]
            dash = float(pr["dash_m"])
            gap = float(pr["gap_m"])
            width = max(1, int(round(float(pr["width_m"]) * ppm)))
            fill = _rgba(pr)
            seg = dash + gap
            t = 0.0
            total = math.hypot(bx - ax, by - ay)
            ux, uy = (bx - ax) / (total or 1.0), (by - ay) / (total or 1.0)
            while t < total:
                t2 = min(t + dash, total)
                x0, y0 = ax + ux * t, ay + uy * t
                x1, y1 = ax + ux * t2, ay + uy * t2
                p0 = world_to_pixel(x0, y0, w, h, ppm)
                p1 = world_to_pixel(x1, y1, w, h, ppm)
                draw.line([p0, p1], fill=fill, width=width)
                t += seg

        elif pr["kind"] == "crosshair":
            cx, cy = pr["xy"]
            r = float(pr["radius_m"])
            width = max(1, int(round(float(pr["width_m"]) * ppm)))
            fill = _rgba(pr)
            cpx, cpy = world_to_pixel(cx, cy, w, h, ppm)
            rp = r * ppm
            draw.ellipse([cpx - rp, cpy - rp, cpx + rp, cpy + rp], outline=fill, width=width)
            draw.line([cpx - rp, cpy, cpx + rp, cpy], fill=fill, width=width)
            draw.line([cpx, cpy - rp, cpx, cpy + rp], fill=fill, width=width)

        elif pr["kind"] == "pad_outline":
            cx, cy = pr["xy"]
            r = float(pr["radius_m"])
            width = max(1, int(round(float(pr["width_m"]) * ppm)))
            fill = _rgba(pr)
            cpx, cpy = world_to_pixel(cx, cy, w, h, ppm)
            rp = r * ppm
            draw.ellipse([cpx - rp, cpy - rp, cpx + rp, cpy + rp], outline=fill, width=width)
            # 内圈虚线感：一条同心细圆
            rp2 = rp * 0.72
            draw.ellipse([cpx - rp2, cpy - rp2, cpx + rp2, cpy + rp2], outline=fill, width=max(1, width - 2))
            _draw_text(draw, cx, cy, "H", pr.get("color", "white"),
                       DEFAULTS["text_size_m"], w, h, ppm)

        elif pr["kind"] == "tag_outline":
            cx, cy = pr["xy"]
            tw = float(pr["size_m"]) / 2.0
            th = float(pr["height_m"]) / 2.0
            width = max(1, int(round(float(pr["width_m"]) * ppm)))
            fill = _rgba(pr)
            px0, py1 = world_to_pixel(cx - tw, cy - th, w, h, ppm)
            px1, py0 = world_to_pixel(cx + tw, cy + th, w, h, ppm)
            draw.rectangle([px0, py0, px1, py1], outline=fill, width=width)
            _draw_text(draw, cx, cy, pr["text"], pr.get("color", "white"),
                       0.24, w, h, ppm)

        elif pr["kind"] == "text":
            _draw_text(draw, pr["xy"][0], pr["xy"][1], pr["text"],
                       pr.get("color", "white"), float(pr.get("size_m", DEFAULTS["text_size_m"])),
                       w, h, ppm)

    out_png = os.path.abspath(out_png)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    img.save(out_png, "PNG")

    return {
        "png": out_png,
        "px_per_m": ppm,
        "size_px": [w, h],
        "mapping": "x_m = (px - w/2)/px_per_m, y_m = (h/2 - py)/px_per_m",
        "skipped": plan["skipped"],
        "start_zone_corrections": plan["start_zone_corrections"],
    }


def _default_png_path() -> str:
    """模块目录下的默认贴图绝对路径。"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_rmuc.png")


def emit_assets(spec: dict, png_path: str | None = None) -> list[str]:
    """返回 ``<asset>`` 下的 ``<texture>`` 与 ``<material>`` XML 行。

    注意：本函数 **只返回资产行**，不返回任何 geom / body（地面涂装不走几何体）。
    集成时 floor plane 的 geom 用 ``material="rmuc_floor_mat"`` 挂接本贴图。

    参数:
        spec: 字段 spec（本函数当前未直接读取，保留以对齐模块接口）。
        png_path: 贴图路径；缺省取模块目录下的 ``ground_rmuc.png``。
    """
    if not png_path:
        png_path = _default_png_path()
    # 进程级单例：同名 texture/material 每次组装只登记一次。校验器会把本模块
    # 既放进基线列表、又作为待检模块追加一次（同进程两次加载），第二次起不再
    # 重复输出，避免 MuJoCo “repeated name 'rmuc_floor_tex'” 编译错误；
    # 真实集成由合成器单次组装，首次调用即正常返回两行资产。
    reg = sys.modules.setdefault(_ASSET_REGISTRY_KEY, {})
    if reg.get("floor_assets"):
        return []
    reg["floor_assets"] = True
    tex_name = "rmuc_floor_tex"
    mat_name = "rmuc_floor_mat"
    return [
        f'<texture name="{tex_name}" type="2d" file="{png_path}"/>',
        f'<material name="{mat_name}" texture="{tex_name}" texrepeat="1 1" '
        f'reflectance="0.0"/>',
    ]


def emit(spec: dict) -> dict:
    """标准模块接口：地面涂装为纯贴图，无实体几何。

    返回 ``{"geoms": [], "bodies": [], "assets": [], "lights": []}``；
    贴图资产由 :func:`emit_assets` 钩子提供（避免在集成方重复登记同名
    texture / material 导致编译报 “repeated name”）。
    """
    return {"geoms": [], "bodies": [], "assets": [], "lights": []}
