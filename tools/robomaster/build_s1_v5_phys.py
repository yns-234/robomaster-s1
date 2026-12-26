"""Build RoboMaster S1 v5 real-physics MJCF from unmodified v4 CAD assets.

What this script changes relative to `robomaster_s1_v4_cad.xml` (which stays
untouched):
  1. Replaces world-frame slide joints (base_x / base_y / base_yaw) with a real
     6-DoF `<freejoint name="root"/>` so gravity, inertia, tipping, bouncing,
     slopes, bumps, wall collisions and pushing boxes are all solved by MuJoCo.
  2. Splits `wheels_rubber.stl` and `wheels_metal.stl` into 4 individual wheel
     visual meshes under `assets/robomaster/meshes_v5/`, centered at each wheel
     hub, so all four wheels rotate physically on hinge joints.
  3. Adds lightweight primitive collision geoms (group=3) separated from the
     v4 CAD visual meshes (group=1, contype=0).
  4. Adds four independent wheel velocity actuators (`act_wheel_fl/fr/rl/rr`),
     keeps the exact v4 gimbal joints/actuators/armor rings/centered yaw pivot,
     and adds onboard IMU sensors (`gyro`, `accelerometer`, `framequat`) plus
     the `onboard` camera aligned with v4's `CAMERA_POS_IN_HEAD`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_RM = REPO_ROOT / "assets" / "robomaster"
MESH_V4 = ASSETS_RM / "meshes_v4"
MESH_V5 = ASSETS_RM / "meshes_v5"
OUT_XML = ASSETS_RM / "robomaster_s1_v5_phys.xml"
OUT_META = MESH_V5 / "wheel_geometry.json"

WHEEL_SPECS = (
    ("fl", 1, 1),
    ("fr", 1, -1),
    ("rl", -1, 1),
    ("rr", -1, -1),
)


def _split_wheel_mesh(src_path: Path, prefix: str, centers: dict[str, np.ndarray] | None = None):
    """Split a combined 4-wheel STL into four per-wheel meshes centered at hub."""
    mesh = trimesh.load(src_path, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    tri_centroids = verts[faces].mean(axis=1)

    computed_centers: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}
    for name, sx, sy in WHEEL_SPECS:
        mask = (tri_centroids[:, 0] * sx > 0.0) & (tri_centroids[:, 1] * sy > 0.0)
        sub_faces = faces[mask]
        if len(sub_faces) == 0:
            raise RuntimeError(f"Empty wheel quadrant {name} in {src_path}")
        uniq, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
        sub_verts = verts[uniq]
        new_faces = inv.reshape(-1, 3)

        if centers is None:
            mn, mx = sub_verts.min(axis=0), sub_verts.max(axis=0)
            center = 0.5 * (mn + mx)
        else:
            center = centers[name]
        computed_centers[name] = center

        local_verts = sub_verts - center[None, :]
        out_mesh = trimesh.Trimesh(vertices=local_verts, faces=new_faces, process=False)
        out_path = MESH_V5 / f"wheel_{name}_{prefix}.stl"
        out_mesh.export(out_path)

        sz = sub_verts.max(axis=0) - sub_verts.min(axis=0)
        stats[name] = {
            "tris": int(len(new_faces)),
            "center_m": [round(float(x), 6) for x in center],
            "size_m": [round(float(x), 6) for x in sz],
            "z_min_m": round(float(sub_verts[:, 2].min()), 6),
        }
    return computed_centers, stats


def build() -> None:
    MESH_V5.mkdir(parents=True, exist_ok=True)
    rubber_centers, rubber_stats = _split_wheel_mesh(MESH_V4 / "wheels_rubber.stl", "rubber")
    _, metal_stats = _split_wheel_mesh(
        MESH_V4 / "wheels_metal.stl", "metal", centers=rubber_centers
    )

    # Derive collision radius and nominal standing height from rubber tire bounds.
    radii = [
        0.5 * min(rubber_stats[n]["size_m"][0], rubber_stats[n]["size_m"][2])
        for n, _, _ in WHEEL_SPECS
    ]
    wheel_radius = float(np.mean(radii))
    wheel_half_width = float(
        0.5 * np.mean([rubber_stats[n]["size_m"][1] for n, _, _ in WHEEL_SPECS])
    )
    # Metal hubs sit ~1 mm proud in CAD; use rubber tire radius as primary rolling radius.
    lowest_z_in_base = min(rubber_stats[n]["z_min_m"] for n, _, _ in WHEEL_SPECS)
    stand_z = -lowest_z_in_base + 0.0005  # 0.5 mm clearance for clean initial settling

    # Wheel hub mean half-wheelbase and half-track (symmetric nominal geometry).
    half_wheelbase = float(np.mean([abs(rubber_centers[n][0]) for n, _, _ in WHEEL_SPECS]))
    half_track = float(np.mean([abs(rubber_centers[n][1]) for n, _, _ in WHEEL_SPECS]))
    hub_z = float(np.mean([rubber_centers[n][2] for n, _, _ in WHEEL_SPECS]))

    # Chassis collision box spans the main armor body between left/right wheels
    # while leaving ~3.3 cm ground clearance under the base trim.
    wheel_xml_blocks = []
    wheel_act_blocks = []
    for name, sx, sy in WHEEL_SPECS:
        c = rubber_centers[name]
        wheel_xml_blocks.append(
            f"""      <body name="wheel_{name}" pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}">
        <joint name="wheel_{name}_joint" type="hinge" axis="0 1 0" damping="0.04" armature="0.002"/>
        <inertial pos="0 0 0" mass="0.14" diaginertia="0.00018 0.00028 0.00018"/>
        <geom name="wheel_{name}_rubber_vis" class="s1_visual" type="mesh" mesh="wheel_{name}_rubber" material="s1_wheel_rubber"/>
        <geom name="wheel_{name}_metal_vis" class="s1_visual" type="mesh" mesh="wheel_{name}_metal" material="s1_wheel_metal"/>
        <geom name="wheel_{name}_col" class="s1_collision" type="cylinder"
              size="{wheel_radius:.6f} {wheel_half_width:.6f}" euler="{math.pi / 2:.7f} 0 0"
              priority="2" friction="0.01 0.0005 0.0001" solref="0.015 1.0" solimp="0.95 0.99 0.001"/>
      </body>"""
        )
        wheel_act_blocks.append(
            f'    <velocity name="act_wheel_{name}" joint="wheel_{name}_joint" '
            f'kv="1.5" ctrlrange="-18 18" forcerange="-2.2 2.2"/>'
        )

    wheel_meshes_xml = "\n".join(
        f'    <mesh name="wheel_{name}_{kind}" file="../meshes_v5/wheel_{name}_{kind}.stl"/>'
        for name, _, _ in WHEEL_SPECS
        for kind in ("rubber", "metal")
    )

    xml = f"""<mujoco model="robomaster_s1_v5_phys">
  <!--
    RoboMaster S1 v5 — Real-physics 6-DoF chassis reusing unmodified v4 CAD visuals.
    Generated by tools/robomaster/build_s1_v5_phys.py.

    Key differences vs v4 (v4 stays untouched for rollback):
      - `<freejoint name="root"/>` replaces world-frame slides base_x/base_y/base_yaw.
      - Visual CAD meshes live in group 1 with contype=0 conaffinity=0.
      - Simplified primitive collision geoms live in group 3 with contype=1 conaffinity=1.
      - Four independent rolling wheel bodies with hinge joints (`wheel_*_joint`)
        and velocity actuators (`act_wheel_*`).
      - Built-in IMU sensors (`imu_gyro`, `imu_acc`, `imu_quat`) and `onboard` camera.
      - Total mass preserved at 3.30 kg (base 2.16 + 4*0.14 wheels + 0.33 yaw + 0.25 pitch).
      - Camera pitch = -10 deg down, aligned with v4 CAMERA_POS_IN_HEAD = (0.068, 0.0, 0.050).
  -->
  <compiler angle="radian" autolimits="true" meshdir="meshes_v4"/>

  <default>
    <default class="s1_visual">
      <geom contype="0" conaffinity="0" group="1" mass="0"/>
    </default>
    <default class="s1_collision">
      <geom contype="1" conaffinity="1" group="3" condim="3" rgba="0.15 0.85 0.25 0.25" mass="0"/>
    </default>
    <joint damping="0.4" armature="0.005"/>
  </default>

  <asset>
    <material name="s1_body_dark" rgba="0.045 0.050 0.060 1" metallic="0.35" roughness="0.52"/>
    <material name="s1_body_gray" rgba="0.115 0.125 0.145 1" metallic="0.30" roughness="0.50"/>
    <material name="s1_wheel_rubber" rgba="0.060 0.062 0.068 1" metallic="0.0" roughness="0.88"/>
    <material name="s1_wheel_metal" rgba="0.205 0.215 0.235 1" metallic="0.55" roughness="0.48"/>
    <material name="s1_gimbal_gray" rgba="0.300 0.315 0.340 1" metallic="0.35" roughness="0.44"/>
    <material name="s1_gimbal_dark" rgba="0.085 0.092 0.108 1" metallic="0.40" roughness="0.48"/>
    <material name="s1_barrel" rgba="0.075 0.082 0.095 1" metallic="0.55" roughness="0.40"/>
    <material name="s1_camera_bezel" rgba="0.165 0.175 0.190 1" metallic="0.40" roughness="0.40"/>
    <material name="s1_lens" rgba="0.008 0.012 0.020 1" metallic="0.10" roughness="0.06"/>
    <material name="s1_muzzle" rgba="0.980 0.400 0.035 1" metallic="0.10" roughness="0.38" emission="0.45"/>
    <material name="s1_antenna" rgba="0.060 0.065 0.075 1" metallic="0.15" roughness="0.62"/>
    <material name="s1_cyan" rgba="0.030 0.780 1.000 1" metallic="0.0" roughness="0.25" emission="0.95"/>
    <material name="s1_armor_glass" rgba="0.030 0.085 0.125 1" metallic="0.25" roughness="0.22"/>
    <mesh name="base_shell" file="base_shell.stl"/>
    <mesh name="base_trim" file="base_trim.stl"/>
    <mesh name="uarm" file="uarm.stl"/>
    <mesh name="turret_shell" file="turret_shell.stl"/>
    <mesh name="turret_barrel" file="turret_barrel.stl"/>
    <mesh name="turret_dark" file="turret_dark.stl"/>
    <mesh name="camera_bezel" file="camera_bezel.stl"/>
    <mesh name="camera_lens" file="camera_lens.stl"/>
    <mesh name="muzzle" file="muzzle.stl"/>
    <mesh name="antenna" file="antenna.stl"/>
    <mesh name="armor_ring" file="armor_ring.obj"/>
    <mesh name="armor_plate" file="armor_plate.obj"/>
    <mesh name="gimbal_ring" file="turret_ring.obj"/>
{wheel_meshes_xml}
  </asset>

  <worldbody>
    <body name="base_link" pos="0 0 {stand_z:.6f}">
      <freejoint name="root"/>
      <inertial pos="0.000 0.000 -0.005" mass="2.16" diaginertia="0.0110 0.0220 0.0285" quat="1 0 0 0"/>

      <site name="imu_site" pos="0 0 0" size="0.005" rgba="1 0 0 0"/>

      <!-- Unmodified v4 CAD chassis visuals (armor rings centered as on real S1) -->
      <geom name="base_shell_vis" class="s1_visual" type="mesh" mesh="base_shell" material="s1_body_dark"/>
      <geom name="base_trim_vis" class="s1_visual" type="mesh" mesh="base_trim" material="s1_body_gray"/>
      <geom name="base_armor_front_glass" class="s1_visual" type="mesh" mesh="armor_plate" material="s1_armor_glass" pos="0.16007 0.00000 -0.00200" quat="0.500000 0.500000 0.500000 0.500000"/>
      <geom name="base_armor_front_led" class="s1_visual" type="mesh" mesh="armor_ring" material="s1_cyan" pos="0.16117 0.00000 -0.00200" quat="0.500000 0.500000 0.500000 0.500000"/>
      <geom name="base_armor_rear_glass" class="s1_visual" type="mesh" mesh="armor_plate" material="s1_armor_glass" pos="-0.16423 0.00000 -0.00200" quat="-0.500000 -0.500000 0.500000 0.500000"/>
      <geom name="base_armor_rear_led" class="s1_visual" type="mesh" mesh="armor_ring" material="s1_cyan" pos="-0.16533 0.00000 -0.00200" quat="-0.500000 -0.500000 0.500000 0.500000"/>
      <geom name="base_armor_side_l_glass" class="s1_visual" type="mesh" mesh="armor_plate" material="s1_armor_glass" pos="0.00000 0.08060 -0.00200" quat="0.000000 0.000000 0.707107 0.707107"/>
      <geom name="base_armor_side_l_led" class="s1_visual" type="mesh" mesh="armor_ring" material="s1_cyan" pos="0.00000 0.08170 -0.00200" quat="0.000000 0.000000 0.707107 0.707107"/>
      <geom name="base_armor_side_r_glass" class="s1_visual" type="mesh" mesh="armor_plate" material="s1_armor_glass" pos="0.00000 -0.08060 -0.00200" quat="0.707107 0.707107 0.000000 0.000000"/>
      <geom name="base_armor_side_r_led" class="s1_visual" type="mesh" mesh="armor_ring" material="s1_cyan" pos="0.00000 -0.08170 -0.00200" quat="0.707107 0.707107 0.000000 0.000000"/>

      <!-- Simplified chassis collision envelope (~3.3 cm clearance above wheel bottoms) -->
      <geom name="base_col" class="s1_collision" type="box" pos="-0.002 0.0 0.002" size="0.162 0.072 0.042" friction="0.4 0.005 0.0001"/>
      <geom name="bumper_front_col" class="s1_collision" type="box" pos="0.160 0.0 0.002" size="0.008 0.095 0.032" friction="0.4 0.005 0.0001"/>
      <geom name="bumper_rear_col" class="s1_collision" type="box" pos="-0.164 0.0 0.002" size="0.008 0.095 0.032" friction="0.4 0.005 0.0001"/>

      <!-- Four independent physically driven wheels -->
{chr(10).join(wheel_xml_blocks)}

      <!-- Centered yaw pivot matching fixed v4 CAD -->
      <body name="gimbal_yaw_link" pos="0.000000000 0 0.035000000">
        <joint name="gimbal_yaw" type="hinge" axis="0 0 1" limited="true"
               range="-4.712389 4.712389" damping="0.5"/>
        <inertial pos="-0.026303848 0.000 0.060" mass="0.33" diaginertia="0.0010 0.0012 0.0005" quat="1 0 0 0"/>
        <geom name="uarm_vis" class="s1_visual" type="mesh" mesh="uarm" material="s1_gimbal_gray" pos="-0.027303848 0 0"/>
        <geom name="uarm_ring_l" class="s1_visual" type="mesh" mesh="gimbal_ring" material="s1_cyan" pos="-0.022303848 0.08920 0.09500" quat="0.000000 0.000000 0.707107 0.707107"/>
        <geom name="uarm_ring_r" class="s1_visual" type="mesh" mesh="gimbal_ring" material="s1_cyan" pos="-0.022303848 -0.08920 0.09500" quat="0.707107 0.707107 0.000000 0.000000"/>

        <body name="gimbal_pitch_link" pos="-0.028101734 0 0.084258286">
          <joint name="gimbal_pitch" type="hinge" axis="0 1 0" limited="true"
                 range="-0.418879 0.715585" damping="0.4"/>
          <inertial pos="0.015 0.000 0.012" mass="0.25" diaginertia="0.0007 0.0016 0.0012" quat="1 0 0 0"/>
          <geom name="turret_shell_vis" class="s1_visual" type="mesh" mesh="turret_shell" material="s1_gimbal_gray"/>
          <geom name="turret_barrel_vis" class="s1_visual" type="mesh" mesh="turret_barrel" material="s1_barrel"/>
          <geom name="turret_dark_vis" class="s1_visual" type="mesh" mesh="turret_dark" material="s1_gimbal_dark"/>
          <geom name="camera_bezel_vis" class="s1_visual" type="mesh" mesh="camera_bezel" material="s1_camera_bezel"/>
          <geom name="camera_lens_vis" class="s1_visual" type="mesh" mesh="camera_lens" material="s1_lens"/>
          <geom name="muzzle_vis" class="s1_visual" type="mesh" mesh="muzzle" material="s1_muzzle"/>
          <geom name="antenna_vis" class="s1_visual" type="mesh" mesh="antenna" material="s1_antenna"/>
          <geom name="turret_col" class="s1_collision" type="box" pos="0.005 0.0 0.010" size="0.068 0.040 0.050"/>
          <camera name="onboard" pos="0.068 0.0 0.050" xyaxes="0 -1 0 0.173648 0 0.984808" fovy="60"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
{chr(10).join(wheel_act_blocks)}
    <position name="act_gyaw" joint="gimbal_yaw" kp="8.0" ctrlrange="-4.363323 4.363323" forcerange="-5 5"/>
    <position name="act_gpitch" joint="gimbal_pitch" kp="8.0" ctrlrange="-0.349066 0.610865" forcerange="-5 5"/>
  </actuator>

  <sensor>
    <gyro name="imu_gyro" site="imu_site"/>
    <accelerometer name="imu_acc" site="imu_site"/>
    <framequat name="imu_quat" objtype="site" objname="imu_site"/>
    <framelinvel name="gt_lin_vel" objtype="body" objname="base_link"/>
  </sensor>
</mujoco>
"""
    OUT_XML.write_text(xml, encoding="utf-8")

    meta = {
        "wheel_radius_m": round(wheel_radius, 6),
        "wheel_half_width_m": round(wheel_half_width, 6),
        "half_wheelbase_m": round(half_wheelbase, 6),
        "half_track_m": round(half_track, 6),
        "hub_z_in_base_m": round(hub_z, 6),
        "stand_z_m": round(stand_z, 6),
        "rubber": rubber_stats,
        "metal": metal_stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_s1_v5_phys] wrote {OUT_XML}")
    print(f"[build_s1_v5_phys] wheel_r={wheel_radius:.5f} m, half_w={wheel_half_width:.5f} m, "
          f"L/2={half_wheelbase:.5f} m, W/2={half_track:.5f} m, stand_z={stand_z:.5f} m")
    print(f"[build_s1_v5_phys] meta -> {OUT_META}")


if __name__ == "__main__":
    build()
