# -*- coding: utf-8 -*-
"""
module_trap_road.py
====================
RMUC 2025 战场重建 · 梯形高地 / 公路区(起伏路段) / 飞坡 子模块。

模块键名（取自 spec["modules"]）：
  - ``trap_high_red``  / ``trap_high_blue``  两侧梯形高地（真闭合梯形台体 mesh）
  - ``road_zone``                            公路区平台 + 6 处凸起(起伏路段)
  - ``fly_ramp``                             飞坡（闭合五棱柱 mesh）

硬约束（CONTRACT.md 第 3 节 / 本任务验收标准）：
  - 全部为真实碰撞实体：``contype="1" conaffinity="1"``，可视几何 == 碰撞几何；
  - 接触参数取自 ``tools/phys_params/contact_params.json`` 推荐表面，``margin="0"``；
  - 静态 geom 全部落地（最低点 z ≤ 0），不悬空；落在战场范围内，不与中央高地重叠；
  - 梯形/斜坡优先用闭合 mesh（顶点/面写入 ``<asset><mesh/>``），网格闭合、无自交；
  - 不打开 MuJoCo 可视窗口；仅 headless 编译与数值自检。

坐标约定：原点 = 战场中心；+x = 蓝方，-x = 红方；+y = 宽边；z 向上，地面 z=0；单位米。
"""

import math

# ---------------------------------------------------------------------------
# 接触参数（取自 tools/phys_params/contact_params.json 推荐策略 P_static_C6）
# ---------------------------------------------------------------------------
# high_ground   : 高地表面（0.4 m 级不可越障实体顶面/侧面）
# field_floor   : 公路行驶面（PVC 地胶）
# ramp_surface  : 坡道面（防滑涂层）
_CONTACT = {
    "high_ground": {
        "friction": "0.7 0.005 0.0001",
        "solref": "0.008 1",
        "solimp": "0.95 0.99 0.001 0.5 2",
    },
    "field_floor": {
        "friction": "0.85 0.005 0.0001",
        "solref": "0.008 1",
        "solimp": "0.95 0.99 0.001 0.5 2",
    },
    "ramp_surface": {
        "friction": "0.8 0.005 0.0001",
        "solref": "0.008 1",
        "solimp": "0.95 0.99 0.001 0.5 2",
    },
}

# 颜色（assumption，手册未给 RGB）
_RGBA = {
    "trap_red":   [0.72, 0.20, 0.16, 1.0],
    "trap_blue":  [0.16, 0.34, 0.72, 1.0],
    "road_deck":  [0.55, 0.57, 0.60, 1.0],
    "road_bump":  [0.30, 0.31, 0.33, 1.0],
    "fly_ramp":   [0.85, 0.55, 0.18, 1.0],
}

# 战场 / 中央高地边界（用于自检与几何放置校验，见 CONTRACT §2）
FIELD_X = (-14.0, 14.0)
FIELD_Y = (-7.5, 7.5)
CENTRAL_HIGH = {"x": (-4.465, 4.465), "y": (-3.87, 3.87)}


# ---------------------------------------------------------------------------
# mesh 格式化 helpers
# ---------------------------------------------------------------------------
def _fmt_vert(verts):
    return "  ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts)


def _fmt_face(faces):
    return "  ".join(" ".join(str(k) for k in f) for f in faces)


def _contact_attrs(surface: str) -> str:
    c = _CONTACT[surface]
    return (f'condim="3" friction="{c["friction"]}" solref="{c["solref"]}" '
            f'solimp="{c["solimp"]}" margin="0"')


# ---------------------------------------------------------------------------
# 几何构造：返回 (verts, faces, local_aabb)
# local_aabb = ((xmin, ymin, zmin), (xmax, ymax, zmax))，相对 geom 放置点
# ---------------------------------------------------------------------------
def trap_frustum(L: float, W: float, h: float,
                 ang_back_deg: float, ang_front_deg: float,
                 ang_flank_deg: float):
    """梯形台体（闭合 mesh）。

    剖面(x-z)：-x 后侧为陡墙 ``ang_back_deg``，+x 前侧为缓坡 ``ang_front_deg``；
    两侧 flank(±y) 坡角 ``ang_flank_deg``。顶面平整 z=h。

    水平退距 = h / tan(angle)；退距超过半宽时按 0.02 m 余量截断（实现坡角见 PARAMS）。
    """
    def run(deg, half):
        r = h / math.tan(math.radians(deg))
        return min(r, half - 0.02)

    rb = run(ang_back_deg, L / 2.0)
    rf = run(ang_front_deg, L / 2.0)
    rs = run(ang_flank_deg, W / 2.0)

    x_back = -L / 2.0 + rb
    x_front = L / 2.0 - rf
    y_top = W / 2.0 - rs

    b0 = (-L / 2.0, -W / 2.0, 0.0)
    b1 = ( L / 2.0, -W / 2.0, 0.0)
    b2 = ( L / 2.0,  W / 2.0, 0.0)
    b3 = (-L / 2.0,  W / 2.0, 0.0)
    t0 = (x_back,  -y_top, h)
    t1 = (x_front, -y_top, h)
    t2 = (x_front,  y_top, h)
    t3 = (x_back,  y_top, h)

    verts = [b0, b1, b2, b3, t0, t1, t2, t3]
    faces = [
        (0, 3, 2), (0, 2, 1),          # 底面 -z
        (4, 5, 6), (4, 6, 7),          # 顶面 +z
        (1, 2, 6), (1, 6, 5),          # 前侧 +x
        (3, 0, 4), (3, 4, 7),          # 后侧 -x
        (0, 1, 5), (0, 5, 4),          # 左侧 -y
        (2, 3, 7), (2, 7, 6),          # 右侧 +y
    ]
    aabb = ((-L / 2.0, -W / 2.0, 0.0), (L / 2.0, W / 2.0, h))
    return verts, faces, aabb


def road_bump(bx: float, y_half: float, bh: float):
    """公路凸起（三角 hump 棱柱，闭合 mesh）。本地原点在凸起底面中心、deck 顶面。"""
    b0 = (-bx / 2.0, -y_half, 0.0)
    b1 = ( bx / 2.0, -y_half, 0.0)
    b2 = (0.0,       -y_half, bh)
    b3 = (-bx / 2.0,  y_half, 0.0)
    b4 = ( bx / 2.0,  y_half, 0.0)
    b5 = (0.0,        y_half, bh)
    verts = [b0, b1, b2, b3, b4, b5]
    faces = [
        (0, 2, 1),          # 前侧 -y
        (3, 4, 5),          # 后侧 +y
        (0, 1, 4), (0, 4, 3),   # 底面
        (0, 2, 5), (0, 5, 3),   # 左坡面
        (1, 4, 5), (1, 5, 2),   # 右坡面
    ]
    aabb = ((-bx / 2.0, -y_half, 0.0), (bx / 2.0, y_half, bh))
    return verts, faces, aabb


def fly_ramp_prism(Lx: float, Ly: float, low_h: float, top_h: float,
                   ramp_len: float, ramp_deg: float):
    """飞坡闭合五棱柱（沿 y  extrusion）。

    剖面(x-z)：前侧低平台 z=low_h；17° 斜坡(长 ramp_len)升到 lip；
    后侧竖墙到 top_h。斜坡水平投影 = ramp_len·cos(deg)，升高 = ramp_len·sin(deg)。
    """
    run = ramp_len * math.cos(math.radians(ramp_deg))
    rise = ramp_len * math.sin(math.radians(ramp_deg))

    # 低平台起点 x=-Lx/2；斜坡从 x0 起，水平投影 run 到 lip
    x0 = -Lx / 2.0 + 0.12                      # 低平台条带
    lip_x = x0 + run
    lip_z = low_h + rise
    # 后侧竖墙到 top_h
    rear_x = Lx / 2.0

    y0, y1 = -Ly / 2.0, Ly / 2.0
    # 剖面多边形 (x, z)：A 前地 / B 后地 / C 后顶 / D lip / E 坡脚 / F 低平台前顶
    prof = [
        (-Lx / 2.0, 0.0),    # A
        ( rear_x,    0.0),    # B
        ( rear_x,    top_h),  # C
        ( lip_x,     lip_z),  # D
        ( x0,        low_h),  # E
        (-Lx / 2.0,  low_h),  # F
    ]
    n = len(prof)
    verts = [(x, y0, z) for x, z in prof] + [(x, y1, z) for x, z in prof]
    faces = []
    # 前侧 y0 盖面（扇形三角化）
    for i in range(1, n - 1):
        faces.append((0, i, i + 1))
    # 后侧 y1 盖面（反向扇形）
    for i in range(1, n - 1):
        faces.append((n, n + i + 1, n + i))
    # 侧面四边形 → 两个三角形
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
    # 统一外法线朝向（保证有符号体积为正）
    faces = [tuple(reversed(f)) for f in faces]
    aabb = ((-Lx / 2.0, -Ly / 2.0, 0.0), (Lx / 2.0, Ly / 2.0, top_h))
    return verts, faces, aabb, {"lip_x": lip_x, "lip_z": lip_z, "run": run, "rise": rise}


# ---------------------------------------------------------------------------
# spec 读取
# ---------------------------------------------------------------------------
def _mod(spec: dict, key: dict) -> dict:
    return (spec.get("modules", {}) or {}).get(key, {}) or {}


def emit(spec: dict) -> dict:
    """标准模块接口：返回 {"geoms","bodies","assets","lights"}。"""
    geoms, bodies, assets, lights = [], [], [], []

    # ---- 1. 两侧梯形高地 -----------------------------------------------------
    trap_specs = [
        ("trap_high_red",  "trap_red",  _RGBA["trap_red"],  (-1,  1)),
        ("trap_high_blue", "trap_blue", _RGBA["trap_blue"], ( 1, -1)),
    ]
    for key, prefix, rgba, _mir in trap_specs:
        m = _mod(spec, key)
        if not m:
            continue
        cx, cy = m["center"]
        L, W = m["size_xy"]
        h = float(m["height"])
        ang = m.get("slope_deg", [43.0, 10.0, 20.0])
        verts, faces, aabb = trap_frustum(
            L, W, h, ang[0], ang[1], ang[2])
        mesh_name = f"{prefix}_mesh"
        assets.append(
            f'<mesh name="{mesh_name}" vertex="{_fmt_vert(verts)}" '
            f'face="{_fmt_face(faces)}"/>')
        geoms.append(
            f'    <geom name="{prefix}_frustum" type="mesh" mesh="{mesh_name}" '
            f'pos="{cx:.5f} {cy:.5f} 0" contype="1" conaffinity="1" '
            f'rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}" '
            f'{_contact_attrs("high_ground")}/>')

    # ---- 2. 公路区（地面层 + 6 处凸起） --------------------------------------
    # 2026-12-22 纠正：公路区**不是** 0.40 m 抬升平台。此前 deck 高 0.40 m 是
    # assumption（手册未给公路平台标高），且与参考图不符——参考图里起伏路段是
    # 地面层的条纹/波纹。因此 height=0 时不再生成 deck box，路面由地面贴图标识，
    # 6 处凸起直接落在地面 z=0 上（凸起高度按 2025 断面 11±2 mm）。
    road = _mod(spec, "road_zone")
    if road:
        cx, cy = road["center"]
        L, W = road["size_xy"]
        deck_h = float(road.get("height", 0.0))
        bumps = road.get("bumps", {}) or {}
        n_b = int(bumps.get("count", 6))
        spacing = float(bumps.get("spacing", 0.240))
        bh = float(bumps.get("height", 0.011))
        bx = float(bumps.get("base_width", spacing))

        if deck_h > 1e-6:
            geoms.append(
                f'    <geom name="road_deck" type="box" '
                f'pos="{cx:.5f} {cy:.5f} {deck_h / 2.0:.5f}" '
                f'size="{L / 2.0:.5f} {W / 2.0:.5f} {deck_h / 2.0:.5f}" '
                f'contype="1" conaffinity="1" '
                f'rgba="{_RGBA["road_deck"][0]:.3f} {_RGBA["road_deck"][1]:.3f} '
                f'{_RGBA["road_deck"][2]:.3f} {_RGBA["road_deck"][3]:.3f}" '
                f'{_contact_attrs("field_floor")}/>')

        # 凸起（同一 mesh 复用，6 个 geom 平移放置）
        y_half = W / 2.0 - 0.15            # 两侧留 0.15 m 边距
        bverts, bfaces, _ = road_bump(bx, y_half, bh)
        assets.append(
            f'<mesh name="road_bump_mesh" vertex="{_fmt_vert(bverts)}" '
            f'face="{_fmt_face(bfaces)}"/>')
        for i in range(n_b):
            xi = cx + (i - (n_b - 1) / 2.0) * spacing
            geoms.append(
                f'    <geom name="road_bump_{i:02d}" type="mesh" mesh="road_bump_mesh" '
                f'pos="{xi:.5f} {cy:.5f} {deck_h:.5f}" contype="1" conaffinity="1" '
                f'rgba="{_RGBA["road_bump"][0]:.3f} {_RGBA["road_bump"][1]:.3f} '
                f'{_RGBA["road_bump"][2]:.3f} {_RGBA["road_bump"][3]:.3f}" '
                f'{_contact_attrs("high_ground")}/>')

    # ---- 3. 飞坡 -------------------------------------------------------------
    fly = _mod(spec, "fly_ramp")
    if fly:
        cx, cy = fly["center"]
        Lx, Ly = fly["size_xy"]
        low_h = float(fly.get("platform_h", 0.200))
        top_h = float(fly.get("height", 0.553))
        ramp_len = float(fly.get("slope_len", 0.650))
        ramp_deg = float(fly.get("slope_deg", 17.0))
        verts, faces, aabb, meta = fly_ramp_prism(
            Lx, Ly, low_h, top_h, ramp_len, ramp_deg)
        assets.append(
            f'<mesh name="flyramp_mesh" vertex="{_fmt_vert(verts)}" '
            f'face="{_fmt_face(faces)}"/>')
        geoms.append(
            f'    <geom name="flyramp_body" type="mesh" mesh="flyramp_mesh" '
            f'pos="{cx:.5f} {cy:.5f} 0" contype="1" conaffinity="1" '
            f'rgba="{_RGBA["fly_ramp"][0]:.3f} {_RGBA["fly_ramp"][1]:.3f} '
            f'{_RGBA["fly_ramp"][2]:.3f} {_RGBA["fly_ramp"][3]:.3f}" '
            f'{_contact_attrs("ramp_surface")}/>')

    return {"geoms": geoms, "bodies": bodies, "assets": assets, "lights": lights}
