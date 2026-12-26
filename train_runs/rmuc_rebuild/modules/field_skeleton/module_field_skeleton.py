# -*- coding: utf-8 -*-
"""
module_field_skeleton.py
========================
战场骨架子模块（RMUC 官方战场重建）。

职责：
- 四面黑色钢制围挡（真实碰撞静态 geom，落地 z=0，高 2.4 m）；
- 围挡内侧上沿红/蓝灯带（真实碰撞几何，与围挡共面贴合，不侵入战场净空）；
- 战场氛围灯光（仅 MuJoCo ``<light>``，不参与碰撞，不用发光几何体冒充灯光）；
- 启动区（start_zone_red / start_zone_blue）为 ``paint_only``：本模块 **不 emit 任何
  几何体**，其地面框线由 ``ground_paint`` 模块的地面贴图实现。

硬约束（与 CONTRACT.md 第 3 节一致）：
- 所有实体 geom ``contype="1" conaffinity="1"``，可视 = 碰撞一致；
- 静态 geom 不加 joint，底部落地或与其它静态 geom 贴合，不悬空；
- 不打开 MuJoCo 可视窗口；本模块只产出 XML 行，编译/几何自检由 headless 脚本完成。

坐标约定（全体一致）：
- 原点 = 战场中心；+x = 蓝方，-x = 红方；+y = 宽边方向；z 向上，地面 z=0；
- 战场净空 x ∈ (-14.0, 14.0)，y ∈ (-7.5, 7.5)；围挡与灯条均位于净空边界外侧/边界面上。

接触参数：使用 ``tools/phys_params/contact_params.json`` 中 ``steel_fence``（钢板围挡）
推荐值：friction 0.5 0.005 0.0001、solref 0.008 1、solimp 0.95 0.99 0.001 0.5 2、
margin 0、condim 3。
"""

# ---------------------------------------------------------------------------
# 接触参数（来源：tools/phys_params/contact_params.json → surfaces.steel_fence）
# ---------------------------------------------------------------------------
_FENCE_FRICTION = "0.5 0.005 0.0001"
_FENCE_SOLREF = "0.008 1"
_FENCE_SOLIMP = "0.95 0.99 0.001 0.5 2"
_FENCE_MARGIN = "0"
_FENCE_CONDIM = "3"

# 数值容错（自检用，模块本体不做判断）
_EPS = 1e-6


def _field(spec: dict) -> dict:
    return spec.get("field", {}) or {}


def _light_strip(spec: dict) -> dict:
    return (_field(spec).get("light_strip") or {})


def _fence_rgba(spec: dict) -> str:
    rgba = _field(spec).get("fence_rgba", [0.10, 0.10, 0.11, 1.0])
    return " ".join(str(v) for v in rgba)


def _rgba_str(rgba) -> str:
    return " ".join(str(v) for v in rgba)


def _box_line(name: str, pos: tuple[float, float, float], size: tuple[float, float, float],
              rgba: str) -> str:
    """生成一条 worldbody 下的静态碰撞 box geom（4 空格缩进）。"""
    return (
        f'    <geom name="{name}" type="box" '
        f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
        f'contype="1" conaffinity="1" condim="{_FENCE_CONDIM}" '
        f'friction="{_FENCE_FRICTION}" solref="{_FENCE_SOLREF}" '
        f'solimp="{_FENCE_SOLIMP}" margin="{_FENCE_MARGIN}" rgba="{rgba}"/>'
    )


def emit(spec: dict) -> dict:
    """标准模块接口。

    返回::

        {"geoms": [...], "bodies": [], "assets": [], "lights": [...]}

    - ``geoms``：4 面围挡 + 6 段灯带（2 端墙整段 + 2 条长边各分红蓝两半）；
    - ``lights``：顶部主光 + 红/蓝两端补光，仅 ``<light>`` 行；
    - 启动区不产出任何 geom（paint_only，见报告与 PARAMS）。
    """
    field = _field(spec)
    lx = float(field.get("len_x", 28.0))
    ly = float(field.get("wid_y", 15.0))
    h = float(field.get("fence_h", 2.4))
    t = float(field.get("fence_t", 0.05))

    half_x = lx / 2.0          # 14.0
    half_y = ly / 2.0          # 7.5

    strip = _light_strip(spec)
    strip_h = float(strip.get("height", 0.06))
    strip_t = float(strip.get("thickness", 0.02))
    red_rgba = _rgba_str(strip.get("red_rgba", [0.95, 0.35, 0.10, 1.0]))
    blue_rgba = _rgba_str(strip.get("blue_rgba", [0.10, 0.75, 0.85, 1.0]))

    fence_rgba = _fence_rgba(spec)

    geoms: list[str] = []

    # ------------------------------------------------------------------
    # 1) 四面围挡（内表面精确位于 x=±14.0 / y=±7.5，底部 z=0，顶高 2.4 m）
    #    壁厚 t=0.05 向净空外侧延伸；端墙 y 向、长边墙 x 向各伸出 2t 以封死外角。
    # ------------------------------------------------------------------
    # 西墙（-x，红方端）：内表面 x = -14.0
    geoms.append(_box_line(
        "fence_west",
        pos=(-half_x - t / 2.0, 0.0, h / 2.0),
        size=(t / 2.0, (ly + 2.0 * t) / 2.0, h / 2.0),
        rgba=fence_rgba,
    ))
    # 东墙（+x，蓝方端）：内表面 x = +14.0
    geoms.append(_box_line(
        "fence_east",
        pos=(half_x + t / 2.0, 0.0, h / 2.0),
        size=(t / 2.0, (ly + 2.0 * t) / 2.0, h / 2.0),
        rgba=fence_rgba,
    ))
    # 南墙（-y 长边）：内表面 y = -7.5
    geoms.append(_box_line(
        "fence_south",
        pos=(0.0, -half_y - t / 2.0, h / 2.0),
        size=((lx + 2.0 * t) / 2.0, t / 2.0, h / 2.0),
        rgba=fence_rgba,
    ))
    # 北墙（+y 长边）：内表面 y = +7.5
    geoms.append(_box_line(
        "fence_north",
        pos=(0.0, half_y + t / 2.0, h / 2.0),
        size=((lx + 2.0 * t) / 2.0, t / 2.0, h / 2.0),
        rgba=fence_rgba,
    ))

    # ------------------------------------------------------------------
    # 2) 灯带（真实碰撞几何）
    #    径向厚度 0.02 完全落在围挡壁厚带内，内侧与围挡内表面共面（不凸入净空、
    #    不留缝）；竖向位于上沿 [h-strip_h, h]，与围挡 AABB 相交故不悬空。
    #    端墙：西红 / 东蓝；长边：各沿 x=0 分半，-x 半红、+x 半蓝。
    # ------------------------------------------------------------------
    strip_z = h - strip_h / 2.0
    long_half = lx / 2.0       # 长边半长 14.0
    end_y_len = ly + 2.0 * t

    # 西端墙整段（红）
    geoms.append(_box_line(
        "lightstrip_west_red",
        pos=(-half_x - strip_t / 2.0, 0.0, strip_z),
        size=(strip_t / 2.0, end_y_len / 2.0, strip_h / 2.0),
        rgba=red_rgba,
    ))
    # 东端墙整段（蓝）
    geoms.append(_box_line(
        "lightstrip_east_blue",
        pos=(half_x + strip_t / 2.0, 0.0, strip_z),
        size=(strip_t / 2.0, end_y_len / 2.0, strip_h / 2.0),
        rgba=blue_rgba,
    ))
    # 北长边：红半（-x）/ 蓝半（+x）
    geoms.append(_box_line(
        "lightstrip_north_red",
        pos=(-long_half / 2.0, half_y + strip_t / 2.0, strip_z),
        size=(long_half / 2.0, strip_t / 2.0, strip_h / 2.0),
        rgba=red_rgba,
    ))
    geoms.append(_box_line(
        "lightstrip_north_blue",
        pos=(long_half / 2.0, half_y + strip_t / 2.0, strip_z),
        size=(long_half / 2.0, strip_t / 2.0, strip_h / 2.0),
        rgba=blue_rgba,
    ))
    # 南长边：红半（-x）/ 蓝半（+x）
    geoms.append(_box_line(
        "lightstrip_south_red",
        pos=(-long_half / 2.0, -half_y - strip_t / 2.0, strip_z),
        size=(long_half / 2.0, strip_t / 2.0, strip_h / 2.0),
        rgba=red_rgba,
    ))
    geoms.append(_box_line(
        "lightstrip_south_blue",
        pos=(long_half / 2.0, -half_y - strip_t / 2.0, strip_z),
        size=(long_half / 2.0, strip_t / 2.0, strip_h / 2.0),
        rgba=blue_rgba,
    ))

    # ------------------------------------------------------------------
    # 3) 战场氛围灯光：仅 MuJoCo <light>，不参与碰撞。
    #    顶部中性主光 + 红端 / 蓝端低色温补光。
    # ------------------------------------------------------------------
    lights = [
        '    <light name="skeleton_light_main" pos="0 0 12" dir="0 0 -1" '
        'diffuse="0.85 0.85 0.85" specular="0.1 0.1 0.1"/>',
        '    <light name="skeleton_light_red" pos="-12 0 5" dir="1 0 -0.4" '
        'diffuse="0.55 0.18 0.12" specular="0.1 0.1 0.1"/>',
        '    <light name="skeleton_light_blue" pos="12 0 5" dir="-1 0 -0.4" '
        'diffuse="0.12 0.45 0.55" specular="0.1 0.1 0.1"/>',
    ]

    # 启动区（start_zone_red / start_zone_blue）paint_only=True：
    # 不 emit 任何 geom / body；地面框线由 ground_paint 模块贴图提供。
    return {"geoms": geoms, "bodies": [], "assets": [], "lights": lights}
