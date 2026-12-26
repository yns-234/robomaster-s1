# -*- coding: utf-8 -*-
"""
module_d_light.py
=================
Wave-3 子任务 A5 · 灯光与自发光增量细化（RMUC 2025 战场重建）。

职责（增量，不重建既有模块）：
- 新增 ≤ 4 盏 MuJoCo ``<light>`` 高位补光（不参与碰撞，不用发光几何体冒充灯光）；
- 新增自发光条带 / 发光目标 geom：全部为**真实碰撞几何**
  （``contype="1" conaffinity="1" condim="3" margin="0"``），贴装在既有围挡/建筑
  表面上，径向凸出 ≤ 2 mm，与既有几何重叠 ≤ 1 mm；条带最低点 z ≥ 1.00 m，
  高于机器人包络高约 0.30 m，机器人够不到；
- 自发光条带挂接本模块自己的材质资产（``dlight_mat_red/blue/green``），
  不改名、不新增既有 floor 材质，也不引入第二张地面贴图。

硬约束（与 WAVE3_CONTRACT.md 第 1 节一致）：
- 可视 = 碰撞；静态 geom 不加 joint，贴装或落地，不悬空；
- 不进入 keep-clear 走廊 Z1 / Z2；不造 < 0.30 m 窄缝；不越界
  （|x|≤14.17、|y|≤7.67、z∈[0,4.0]）；
- 不打开 MuJoCo 桌面窗口，不做 GPU / 离屏渲染；本模块只产出 XML 行，
  几何自检由 headless ``tools/detail_check/detail_check.py`` 完成。

坐标约定（全体一致）：原点 = 战场中心；+x = 蓝方，-x = 红方；+y = 宽边；
z 向上，地面 z=0；单位米。
"""

import json
import os

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_CONTACT_PARAMS = os.path.join(_REPO_ROOT, "tools", "phys_params", "contact_params.json")
_PARAMS_JSON = os.path.join(_HERE, "PARAMS_d_light.json")

# 接触标定默认值（building_shell，contact_params.json；失败回退安全默认）
_DEFAULT_SURF = {
    "friction": "0.5 0.005 0.0001",
    "solref": "0.008 1",
    "solimp": "0.95 0.99 0.001 0.5 2",
    "margin": "0",
    "condim": "3",
}


def _load_surface() -> dict:
    """从 contact_params.json 读取 building_shell 标定接触属性；失败回退默认。"""
    try:
        with open(_CONTACT_PARAMS, encoding="utf-8") as f:
            cp = json.load(f)
        s = (cp.get("surfaces", {}) or {}).get("building_shell", {})
        fr = " ".join(str(v) for v in s.get("friction", {}).get("value", [])) or _DEFAULT_SURF["friction"]
        sr = " ".join(str(v) for v in s.get("solref", {}).get("value", [])) or _DEFAULT_SURF["solref"]
        si = " ".join(str(v) for v in s.get("solimp", {}).get("value", [])) or _DEFAULT_SURF["solimp"]
        return {"friction": fr, "solref": sr, "solimp": si,
                "margin": str(s.get("margin", {}).get("value", 0)),
                "condim": str(s.get("condim", {}).get("value", 3))}
    except Exception:
        return dict(_DEFAULT_SURF)


_SURF = _load_surface()


def _load_params() -> dict:
    """读取本模块 PARAMS json（只读备查）；缺失/损坏时回退空 dict，不抛异常。"""
    try:
        with open(_PARAMS_JSON, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _attrs() -> str:
    return (f'contype="1" conaffinity="1" condim="{_SURF["condim"]}" '
            f'friction="{_SURF["friction"]}" solref="{_SURF["solref"]}" '
            f'solimp="{_SURF["solimp"]}" margin="{_SURF["margin"]}"')


def _box(name: str, pos, size, material: str) -> str:
    """worldbody 下静态碰撞 box geom（4 空格缩进；可视=碰撞同一体）。"""
    return (
        f'    <geom name="{name}" type="box" '
        f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
        f'{_attrs()} material="{material}"/>'
    )


def _materials() -> list[str]:
    """本模块自有的自发光材质资产（不触碰既有 rmuc_floor_mat / 地面贴图）。"""
    return [
        '<material name="dlight_mat_red" rgba="0.95 0.35 0.10 1" '
        'metallic="0.0" roughness="0.35" emission="0.55"/>',
        '<material name="dlight_mat_blue" rgba="0.10 0.75 0.85 1" '
        'metallic="0.0" roughness="0.35" emission="0.55"/>',
        '<material name="dlight_mat_green" rgba="0.10 0.85 0.35 1" '
        'metallic="0.0" roughness="0.30" emission="0.60"/>',
    ]


def emit(spec: dict) -> dict:
    """标准模块接口。

    返回::

        {"geoms": [...], "bodies": [], "assets": [...], "lights": [...]}

    - ``assets``：红 / 蓝 / 绿三枚自发光材质；
    - ``geoms``：贴装在围挡内侧高位的红/蓝自发光条带（第二排装饰灯带），
      以及飞镖站顶面的绿色发光目标；
    - ``lights``：3 盏高位柔和补光（不参与碰撞）。
    """
    params = _load_params()
    geo = params.get("geometry", {}) or {}

    # 条带截面（assumption，理由见 PARAMS 与报告）：
    # 径向凸出 2 mm；竖向高 0.06 m；低位中心 z 取 1.08 m（带底 1.05 m ≥ 1.00 m）。
    strip_t = float(geo.get("strip_thickness", 0.002))
    strip_h = float(geo.get("strip_height", 0.06))
    strip_z = float(geo.get("strip_z_center", 1.08))

    geoms: list[str] = []

    # --- 长边条带：沿 x=0 分半，-x 半红、+x 半蓝（与既有上沿灯带同色序） ----------
    # 条带沿北/南长边墙内表面布置；x 跨度 [-14.0,14.0]，与端墙内表面在 x=±14.0
    # 共面贴合（不伸入端墙壁厚带，避免四角重叠）。端墙方向不另设整段条带，以避开
    # 红/蓝基地装甲与端墙之间的窄缝（C6）。
    half_x = 14.0
    # 北墙（+y）：内表面 y=+7.50，向净空内 (-y) 凸出 2 mm。
    geoms.append(_box(
        "dlight_north_red",
        pos=(-half_x / 2.0, 7.5 - strip_t / 2.0, strip_z),
        size=(half_x / 2.0, strip_t / 2.0, strip_h / 2.0),
        material="dlight_mat_red",
    ))
    geoms.append(_box(
        "dlight_north_blue",
        pos=(half_x / 2.0, 7.5 - strip_t / 2.0, strip_z),
        size=(half_x / 2.0, strip_t / 2.0, strip_h / 2.0),
        material="dlight_mat_blue",
    ))
    # 南墙（-y）：内表面 y=-7.50，向净空内 (+y) 凸出 2 mm。
    geoms.append(_box(
        "dlight_south_red",
        pos=(-half_x / 2.0, -7.5 + strip_t / 2.0, strip_z),
        size=(half_x / 2.0, strip_t / 2.0, strip_h / 2.0),
        material="dlight_mat_red",
    ))
    geoms.append(_box(
        "dlight_south_blue",
        pos=(half_x / 2.0, -7.5 + strip_t / 2.0, strip_z),
        size=(half_x / 2.0, strip_t / 2.0, strip_h / 2.0),
        material="dlight_mat_blue",
    ))

    # --- 飞镖站绿色发光目标（520 nm 绿；官方直径 55 mm，贴装在飞镖平台顶面） ---
    # 平台顶面 z=1.00（既有 dart_red/blue_platform），目标块厚 0.04 m，底 z=1.00。
    lamp_r = float(geo.get("dart_lamp_radius", 0.0275))
    lamp_h = float(geo.get("dart_lamp_height", 0.04))
    lamp_z = 1.00 + lamp_h / 2.0
    geoms.append(_box(
        "dlight_dart_red_lamp",
        pos=(-13.4, -6.5, lamp_z),
        size=(lamp_r, lamp_r, lamp_h / 2.0),
        material="dlight_mat_green",
    ))
    geoms.append(_box(
        "dlight_dart_blue_lamp",
        pos=(13.4, 6.5, lamp_z),
        size=(lamp_r, lamp_r, lamp_h / 2.0),
        material="dlight_mat_green",
    ))

    # --- 高位柔和补光（仅 <light>，不参与碰撞；强度适中，避免过曝） ----------
    lights = [
        '    <light name="dlight_light_north" pos="0 6.8 3.2" dir="0 -1 -0.6" '
        'diffuse="0.30 0.30 0.32" specular="0.1 0.1 0.1"/>',
        '    <light name="dlight_light_south" pos="0 -6.8 3.2" dir="0 1 -0.6" '
        'diffuse="0.30 0.30 0.32" specular="0.1 0.1 0.1"/>',
        '    <light name="dlight_light_center" pos="0 0 4.0" dir="0 0 -1" '
        'diffuse="0.25 0.25 0.25" specular="0.1 0.1 0.1"/>',
    ]

    return {"geoms": geoms, "bodies": [], "assets": _materials(), "lights": lights}
