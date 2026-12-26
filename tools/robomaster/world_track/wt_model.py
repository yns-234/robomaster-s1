"""Build one MuJoCo world XML with 20 independent lanes: 20 S1 robots (v4 text-derived copies),
20 terrain instances (kinematic carrier), 20 targets + distractors (mocap bodies), 20 onboard cameras.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from wt_common import (CAM_FOVY_DEG, CAM_POS, CAM_QUAT_STR, MESH_DEFS_XML, MESH_DIR, REPO_ROOT,
                       S1_XML, ObjSpec, object_assets_xml, object_geoms_xml)
from wt_terrain import LaneTerrain

GRID_COLS = 4
GRID_ROWS = 5
N_ENVS = 20


def _load_s1_parts():
    txt = S1_XML.read_text(encoding="utf-8")
    a0 = txt.index("<asset>") + len("<asset>")
    a1 = txt.index("</asset>")
    w0 = txt.index("<worldbody>") + len("<worldbody>")
    w1 = txt.index("</worldbody>")
    c0 = txt.index("<actuator>") + len("<actuator>")
    c1 = txt.index("</actuator>")
    return txt[a0:a1], txt[w0:w1], txt[c0:c1]


_S1_ASSET, _S1_WB, _S1_ACT = _load_s1_parts()


def prefix_for(i: int) -> str:
    return f"r{i:02d}_"


def robot_worldbody_xml(i: int, slot: tuple[float, float]) -> str:
    p = prefix_for(i)
    wb = _S1_WB
    old = '<body name="base_link" pos="0 0 0.073610">'
    assert old in wb
    wb = wb.replace(old, f'<body name="base_link" pos="{slot[0]:.5f} {slot[1]:.5f} 0.073610">', 1)
    mark = '<joint name="base_y" type="slide" axis="0 1 0" limited="false" damping="2.0"/>'
    assert mark in wb
    extra = (
        '\n      <joint name="base_z" type="slide" axis="0 0 1" limited="false" damping="8.0"/>'
        '\n      <joint name="base_pitch" type="hinge" axis="0 1 0" limited="false" damping="2.0"/>'
        '\n      <joint name="base_roll" type="hinge" axis="1 0 0" limited="false" damping="2.0"/>'
    )
    wb = wb.replace(mark, mark + extra, 1)
    m = re.search(r'<joint name="gimbal_pitch"[^>]*/>', wb)
    assert m is not None
    cam = (f'\n          <camera name="front_camera" pos="{CAM_POS[0]:.3f} {CAM_POS[1]:.3f} {CAM_POS[2]:.3f}" '
           f'quat="{CAM_QUAT_STR}" fovy="{CAM_FOVY_DEG:.5f}"/>')
    wb = wb[: m.end()] + cam + wb[m.end():]
    # prefix only element *names* (body / joint / geom / camera); mesh=, material= stay shared
    wb = re.sub(r'\bname="([^"]+)"', lambda mm: f'name="{p}{mm.group(1)}"', wb)
    return wb


def actuator_xml(i: int) -> str:
    p = prefix_for(i)
    a = re.sub(r'\bname="([^"]+)"', lambda mm: f'name="{p}{mm.group(1)}"', _S1_ACT)
    a = re.sub(r'\bjoint="([^"]+)"', lambda mm: f'joint="{p}{mm.group(1)}"', a)
    return a


def grid_slots(foot_w: float, foot_d: float, gap: float = 0.7, cols: int = GRID_COLS, rows: int = GRID_ROWS):
    sx = foot_w + gap
    sy = foot_d + gap
    slots = []
    for r in range(rows):
        for c in range(cols):
            slots.append(((c - (cols - 1) / 2.0) * sx, (r - (rows - 1) / 2.0) * sy))
    return slots, sx, sy


@dataclass
class LaneSpec:
    idx: int
    slot: tuple[float, float]
    target: ObjSpec
    distractors: list[ObjSpec] = field(default_factory=list)


STATIC_ASSET_XML = """
    <texture name="wt_floor_tex" type="2d" builtin="checker" rgb1="0.085 0.10 0.13" rgb2="0.13 0.155 0.19" width="64" height="64"/>
    <material name="wt_floor" texture="wt_floor_tex" texrepeat="60 60" texuniform="true" reflectance="0.05"/>
    <material name="wt_ramp" rgba="0.50 0.47 0.42 1" roughness="0.7"/>
    <material name="wt_step" rgba="0.66 0.66 0.62 1" roughness="0.7"/>
    <material name="wt_plat" rgba="0.50 0.54 0.50 1" roughness="0.7"/>
    <material name="wt_rough" rgba="0.37 0.35 0.31 1" roughness="0.9"/>
    <material name="wt_bump" rgba="0.47 0.45 0.40 1" roughness="0.9"/>
    <material name="wt_ice" rgba="0.60 0.86 0.98 0.82" roughness="0.05" reflectance="0.4"/>
    <material name="wt_wall" rgba="0.96 0.78 0.10 1" roughness="0.5"/>
    <material name="wt_pillar" rgba="0.82 0.16 0.12 1" roughness="0.5"/>
    <material name="wt_marker" rgba="0.90 0.90 0.94 1" roughness="0.8"/>
"""

LIGHTS_XML = """
    <light name="wt_key" directional="true" pos="1.5 1.0 3.0" dir="-0.35 -0.3 -1.0" diffuse="0.85 0.88 0.92" specular="0.35 0.35 0.35" ambient="0.30 0.32 0.36"/>
    <light name="wt_fill" directional="true" pos="-1.0 1.5 2.0" dir="0.4 0.5 -0.8" diffuse="0.32 0.35 0.40" ambient="0.08 0.09 0.10"/>
"""


def build_world_xml(terrain: LaneTerrain, lanes: list[LaneSpec]) -> str:
    assets = [_S1_ASSET, "\n", MESH_DEFS_XML, STATIC_ASSET_XML]
    bodies = [LIGHTS_XML,
              '    <geom name="ground" type="plane" pos="0 0 0" size="90 90 0.05" material="wt_floor"/>\n']
    robots = []
    acts = []
    for ln in lanes:
        i = ln.idx
        tag = f"t{i:02d}"
        assets.append(object_assets_xml(tag, ln.target))
        for k, ds in enumerate(ln.distractors):
            assets.append(object_assets_xml(f"d{i:02d}_{k}", ds))
        # terrain group
        bodies.append(f'    <body name="lane{i:02d}">\n        {terrain.geoms_xml(f"lane{i:02d}", ln.slot, {})}\n    </body>\n')
        # robot
        robots.append(f'    <body name="robot{i:02d}">\n{robot_worldbody_xml(i, ln.slot)}\n    </body>\n')
        acts.append(actuator_xml(i))
        # target (mocap)
        tx, ty = ln.slot
        bodies.append(
            f'    <body name="t{i:02d}" mocap="true" pos="{tx:.4f} {ty:.4f} 0.45">\n        '
            f'{object_geoms_xml(tag, ln.target)}\n    </body>\n'
        )
        for k, ds in enumerate(ln.distractors):
            bodies.append(
                f'    <body name="d{i:02d}_{k}" mocap="true" pos="{tx:.4f} {ty:.4f} 0.4">\n        '
                f'{object_geoms_xml(f"d{i:02d}_{k}", ds)}\n    </body>\n'
            )
    xml = (
        '<mujoco model="rm_world_track">\n'
        f'  <compiler angle="radian" autolimits="true" meshdir="{MESH_DIR.as_posix()}"/>\n'
        '  <option timestep="0.005"/>\n'
        '  <visual>\n    <global offwidth="1280" offheight="720"/>\n    <quality shadowsize="1024"/>\n  </visual>\n'
        '  <default>\n    <geom contype="0" conaffinity="0" condim="1"/>\n    <joint damping="1.0" armature="0.01"/>\n  </default>\n'
        '  <asset>\n' + "".join(assets) + '  </asset>\n'
        '  <worldbody>\n' + "".join(bodies) + "".join(robots) + '  </worldbody>\n'
        '  <actuator>\n' + "".join(acts) + '  </actuator>\n'
        '</mujoco>\n'
    )
    return xml