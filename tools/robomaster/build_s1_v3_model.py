"""Build the refined RoboMaster S1 v3 visual model (MJCF).

Reference: public preview images and parts list of the Yushuang CATIA model
(https://ysh3d.com/project/542976): dark chassis with cyan armor rings,
mecanum wheels with rubber rollers and orange accents, gray U-shaped gimbal
arm, angular turret with camera/barrel and orange muzzle, twin antennas.
No CATIA geometry was imported; all geometry here is rebuilt from primitives.

Kinematic / actuator interface is kept identical to robomaster_s1_v2.xml:
  base_x, base_y, base_yaw, gimbal_yaw, gimbal_pitch and the five actuators.
Total inertial mass = 2.72 + 0.33 + 0.25 = 3.30 kg (official ~3.3 kg).
"""
from __future__ import annotations

import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v3.xml"

MATERIALS = {
    "s1_chassis": "0.10 0.11 0.13 1",
    "s1_chassis_mid": "0.16 0.17 0.20 1",
    "s1_chassis_light": "0.24 0.25 0.28 1",
    "s1_trim_cyan": "0.00 0.72 0.92 1",
    "s1_wheel_hub": "0.58 0.60 0.63 1",
    "s1_wheel_rim": "0.30 0.32 0.35 1",
    "s1_roller": "0.065 0.068 0.075 1",
    "s1_roller_orange": "0.95 0.45 0.06 1",
    "s1_arm": "0.46 0.48 0.52 1",
    "s1_turret": "0.63 0.65 0.68 1",
    "s1_turret_dark": "0.20 0.21 0.24 1",
    "s1_barrel": "0.14 0.15 0.17 1",
    "s1_barrel_tip": "1.00 0.56 0.04 1",
    "s1_lens": "0.02 0.05 0.12 1",
    "s1_copper": "0.78 0.43 0.12 1",
    "s1_black": "0.025 0.025 0.03 1",
}

lines: list[str] = []


def add(s: str = "") -> None:
    lines.append(s)


def geom_box(name: str, pos: tuple[float, float, float], size: tuple[float, float, float],
             mat: str, euler: tuple[float, float, float] | None = None) -> None:
    e = f' euler="{euler[0]:.4f} {euler[1]:.4f} {euler[2]:.4f}"' if euler else ""
    add(f'        <geom name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}"{e} material="{mat}"/>')


def geom_cyl(name: str, p1: tuple[float, float, float], p2: tuple[float, float, float],
             radius: float, mat: str) -> None:
    add(f'        <geom name="{name}" type="cylinder" fromto="{p1[0]:.4f} {p1[1]:.4f} {p1[2]:.4f} '
        f'{p2[0]:.4f} {p2[1]:.4f} {p2[2]:.4f}" size="{radius:.4f}" material="{mat}"/>')


def geom_capsule(name: str, p1: tuple[float, float, float], p2: tuple[float, float, float],
                 radius: float, mat: str) -> None:
    add(f'        <geom name="{name}" type="capsule" fromto="{p1[0]:.4f} {p1[1]:.4f} {p1[2]:.4f} '
        f'{p2[0]:.4f} {p2[1]:.4f} {p2[2]:.4f}" size="{radius:.4f}" material="{mat}"/>')


def build() -> str:
    add('<mujoco model="robomaster_s1_v3">')
    add('  <!--')
    add('    RoboMaster S1 v3: refined visual model rebuilt from scratch using primitives,')
    add('    referencing the public preview images / parts list of the CATIA model at')
    add('    https://ysh3d.com/project/542976 (no CATIA mesh imported).')
    add('    Interface (base_x/base_y/base_yaw/gimbal_yaw/gimbal_pitch + actuators) is')
    add('    identical to robomaster_s1_v2.xml.  Visual geoms only (contype=0).')
    add('  -->')
    add('  <compiler angle="radian" autolimits="true"/>')
    add('')
    add('  <default>')
    add('    <geom contype="0" conaffinity="0" condim="1"/>')
    add('    <joint damping="1.0" armature="0.01"/>')
    add('  </default>')
    add('')
    add('  <asset>')
    for name, rgba in MATERIALS.items():
        spec = ' specular="0.25" shininess="0.35"'
        if name in ("s1_trim_cyan", "s1_roller_orange", "s1_barrel_tip", "s1_copper"):
            spec = ' specular="0.55" shininess="0.7"'
        if name in ("s1_lens", "s1_black", "s1_roller"):
            spec = ' specular="0.1" shininess="0.15"'
        add(f'    <material name="{name}" rgba="{rgba}"{spec}/>')
    add('  </asset>')
    add('')
    add('  <worldbody>')
    add('    <body name="base_link" pos="0 0 0.09">')
    add('      <joint name="base_x" type="slide" axis="1 0 0" limited="false" damping="2.0"/>')
    add('      <joint name="base_y" type="slide" axis="1 0 0" limited="false" damping="2.0"/>')
    # correction below: base_y must be axis 0 1 0
    lines[-1] = '      <joint name="base_y" type="slide" axis="0 1 0" limited="false" damping="2.0"/>'
    add('      <joint name="base_yaw" type="hinge" axis="0 0 1" limited="false" damping="0.8"/>')
    add('')
    add('      <!-- ==== chassis: layered beveled hull ==== -->')
    # main lower tub and mid belt
    geom_box("chassis_lower", (-0.005, 0.0, -0.025), (0.148, 0.108, 0.030), "s1_chassis")
    geom_box("chassis_mid", (0.0, 0.0, 0.008), (0.152, 0.112, 0.024), "s1_chassis_mid")
    geom_box("chassis_top_deck", (-0.018, 0.0, 0.040), (0.122, 0.092, 0.014), "s1_chassis_light")
    # angled front / rear nose wedges
    geom_box("chassis_front_slope", (0.128, 0.0, 0.020), (0.034, 0.104, 0.012),
             "s1_chassis_mid", (0.0, 0.38, 0.0))
    geom_box("chassis_front_bumper", (0.151, 0.0, -0.020), (0.010, 0.094, 0.015), "s1_chassis")
    geom_box("chassis_rear_slope", (-0.137, 0.0, 0.022), (0.024, 0.100, 0.014),
             "s1_chassis_mid", (0.0, -0.32, 0.0))
    geom_box("chassis_rear_bumper", (-0.154, 0.0, -0.014), (0.009, 0.090, 0.016), "s1_chassis")
    # side skirts & fender lips
    for side, sy in (("l", 1.0), ("r", -1.0)):
        geom_box(f"chassis_side_skirt_{side}", (-0.002, sy * 0.118, -0.012),
                 (0.130, 0.007, 0.027), "s1_chassis_mid")
        geom_box(f"chassis_fender_front_{side}", (0.100, sy * 0.112, 0.024),
                 (0.028, 0.022, 0.009), "s1_chassis")
        geom_box(f"chassis_fender_rear_{side}", (-0.105, sy * 0.112, 0.024),
                 (0.030, 0.022, 0.009), "s1_chassis")
        # cyan pill outline on each side armor (CATIA-style rounded rectangle)
        geom_box(f"armor_side_top_{side}", (-0.010, sy * 0.1265, 0.016),
                 (0.035, 0.0020, 0.0028), "s1_trim_cyan")
        geom_box(f"armor_side_bot_{side}", (-0.010, sy * 0.1265, -0.012),
                 (0.035, 0.0020, 0.0028), "s1_trim_cyan")
        geom_box(f"armor_side_front_{side}", (0.025, sy * 0.1265, 0.002),
                 (0.0028, 0.0020, 0.014), "s1_trim_cyan")
        geom_box(f"armor_side_rear_{side}", (-0.045, sy * 0.1265, 0.002),
                 (0.0028, 0.0020, 0.014), "s1_trim_cyan")
    # front armor cyan pill outline on +X face
    geom_box("armor_front_top", (0.1605, 0.0, 0.014), (0.0020, 0.030, 0.0026), "s1_trim_cyan")
    geom_box("armor_front_bot", (0.1605, 0.0, -0.014), (0.0020, 0.030, 0.0026), "s1_trim_cyan")
    geom_box("armor_front_l", (0.1605, 0.030, 0.0), (0.0020, 0.0026, 0.014), "s1_trim_cyan")
    geom_box("armor_front_r", (0.1605, -0.030, 0.0), (0.0020, 0.0026, 0.014), "s1_trim_cyan")
    # rear top copper battery bay / heat sink bars
    geom_box("rear_copper_bay", (-0.092, 0.0, 0.0545), (0.042, 0.038, 0.004), "s1_copper")
    for i, y in enumerate((-0.024, -0.008, 0.008, 0.024)):
        geom_box(f"rear_copper_bar_{i}", (-0.098, y, 0.0595), (0.030, 0.0045, 0.0035), "s1_copper")
    geom_box("deck_panel", (-0.010, 0.0, 0.0555), (0.035, 0.050, 0.0025), "s1_chassis_mid")
    # collar under gimbal yaw
    geom_cyl("gimbal_collar_base", (0.020, 0.0, 0.054), (0.020, 0.0, 0.070), 0.052, "s1_chassis_mid")
    geom_cyl("gimbal_collar_ring", (0.020, 0.0, 0.064), (0.020, 0.0, 0.073), 0.058, "s1_turret_dark")
    add('')
    add('      <!-- ==== four mecanum wheels: hub + 12 diagonal rollers each ==== -->')
    wheel_xs = {"f": 0.112, "r": -0.112}
    for wx_name, wx in wheel_xs.items():
        for wy_name, wy in (("l", 0.128), ("r", -0.128)):
            w = f"{wx_name}{wy_name}"
            wz = -0.044
            # hub stack (axis along Y via fromto)
            geom_cyl(f"wheel_{w}_rim", (wx, wy - 0.018, wz), (wx, wy + 0.018, wz), 0.050, "s1_wheel_hub")
            geom_cyl(f"wheel_{w}_accent", (wx, wy - 0.022, wz), (wx, wy + 0.022, wz), 0.041, "s1_roller_orange")
            geom_cyl(f"wheel_{w}_inner", (wx, wy - 0.026, wz), (wx, wy + 0.026, wz), 0.029, "s1_wheel_rim")
            geom_cyl(f"wheel_{w}_cap", (wx, wy - 0.030, wz), (wx, wy + 0.030, wz), 0.019, "s1_wheel_hub")
            geom_cyl(f"wheel_{w}_axle", (wx, wy - 0.034, wz), (wx, wy + 0.034, wz), 0.010, "s1_black")
            # 12 rollers, diagonal to wheel plane like a mecanum wheel
            n = 12
            for j in range(n):
                th = 2.0 * math.pi * j / n
                radial = (math.cos(th), 0.0, math.sin(th))
                tangent = (-math.sin(th), 0.0, math.cos(th))
                cc = (wx + 0.0465 * radial[0], wy, wz + 0.0465 * radial[2])
                # diagonal axis: tangent + lateral Y, sign mirrored across sides
                sgn = 1.0 if wy > 0 else -1.0
                ax = (0.7071 * tangent[0], 0.7071 * sgn, 0.7071 * tangent[2])
                hl = 0.028
                p1 = (cc[0] - ax[0] * hl, cc[1] - ax[1] * hl, cc[2] - ax[2] * hl)
                p2 = (cc[0] + ax[0] * hl, cc[1] + ax[1] * hl, cc[2] + ax[2] * hl)
                mat = "s1_roller"
                geom_capsule(f"roller_{w}_{j:02d}", p1, p2, 0.0105, mat)
    add('')
    add('      <!-- explicit inertial: keep v2 interface, mass adjusted to 3.30 kg total -->')
    add('      <inertial pos="0.000 0.000 0.025" mass="2.72" diaginertia="0.0145 0.0245 0.0355" quat="1 0 0 0"/>')
    add('')
    add('      <!-- ==== two-axis gimbal: U arm + turret ==== -->')
    add('      <body name="gimbal_yaw_link" pos="0.020 0 0.075">')
    add('        <joint name="gimbal_yaw" type="hinge" axis="0 0 1" limited="true"')
    add('               range="-4.712389 4.712389" damping="0.5"/>')
    geom_cyl("yaw_base_lower", (0, 0, 0.000), (0, 0, 0.016), 0.050, "s1_turret_dark")
    geom_cyl("yaw_base_upper", (0, 0, 0.014), (0, 0, 0.028), 0.043, "s1_turret")
    geom_cyl("yaw_base_ridge", (0, 0, 0.024), (0, 0, 0.031), 0.047, "s1_turret")
    # U-shaped support arm rising to the pitch pivots
    geom_box("u_arm_bottom", (-0.004, 0.0, 0.026), (0.044, 0.056, 0.011), "s1_arm")
    for side, sy in (("l", 1.0), ("r", -1.0)):
        geom_box(f"u_arm_vertical_{side}", (-0.004, sy * 0.054, 0.036),
                 (0.018, 0.0085, 0.028), "s1_arm")
        geom_box(f"u_arm_shoulder_{side}", (-0.004, sy * 0.054, 0.020),
                 (0.030, 0.010, 0.014), "s1_arm")
        # pivot stack on both sides (CATIA grey hub with cyan outer ring)
        geom_cyl(f"pivot_base_{side}", (-0.004, sy * 0.060, 0.050),
                 (-0.004, sy * 0.075, 0.050), 0.026, "s1_turret")
        geom_cyl(f"pivot_cyan_{side}", (-0.004, sy * 0.074, 0.050),
                 (-0.004, sy * 0.078, 0.050), 0.0245, "s1_trim_cyan")
        geom_cyl(f"pivot_cap_{side}", (-0.004, sy * 0.077, 0.050),
                 (-0.004, sy * 0.086, 0.050), 0.019, "s1_turret_dark")
        geom_cyl(f"pivot_pin_{side}", (-0.004, sy * 0.084, 0.050),
                 (-0.004, sy * 0.088, 0.050), 0.008, "s1_black")
    add('        <inertial pos="0.000 0.000 0.015" mass="0.33" diaginertia="0.00034 0.00034 0.00034" quat="1 0 0 0"/>')
    add('')
    add('        <body name="gimbal_pitch_link" pos="0 0 0.050">')
    add('          <joint name="gimbal_pitch" type="hinge" axis="0 1 0" limited="true"')
    add('                 range="-0.418879 0.715585" damping="0.4"/>')
    # main turret armor block
    geom_box("turret_core", (0.000, 0.0, 0.006), (0.054, 0.036, 0.028), "s1_turret")
    geom_box("turret_lower_chin", (0.018, 0.0, -0.024), (0.040, 0.029, 0.010), "s1_turret_dark")
    geom_box("turret_rear_block", (-0.044, 0.0, 0.012), (0.016, 0.032, 0.024), "s1_turret")
    geom_box("turret_rear_vent", (-0.061, 0.0, 0.012), (0.004, 0.024, 0.018), "s1_turret_dark")
    # side cheeks & faceted plates
    for side, sy in (("l", 1.0), ("r", -1.0)):
        geom_box(f"turret_cheek_{side}", (0.004, sy * 0.039, 0.012),
                 (0.046, 0.007, 0.024), "s1_turret")
        geom_box(f"turret_cheek_top_{side}", (-0.006, sy * 0.031, 0.038),
                 (0.038, 0.012, 0.007), "s1_turret")
        geom_box(f"turret_cheek_trim_{side}", (0.018, sy * 0.0465, 0.012),
                 (0.024, 0.003, 0.009), "s1_turret_dark")
    # top canopy & radiator/fan cover
    geom_box("turret_canopy", (-0.010, 0.0, 0.038), (0.045, 0.031, 0.008), "s1_turret")
    geom_box("turret_top_cover", (-0.018, 0.0, 0.048), (0.036, 0.026, 0.006), "s1_turret_dark")
    geom_box("turret_top_cover_light", (-0.018, 0.0, 0.054), (0.028, 0.020, 0.002), "s1_turret_dark")
    for i, xx in enumerate((-0.048, -0.041, -0.034, -0.027, -0.020, -0.013, -0.006, 0.001)):
        geom_box(f"turret_canopy_slat_{i}", (xx, 0.0, 0.043), (0.0020, 0.024, 0.006), "s1_black")
    # front camera housing on left-front (matches preview's visible lens box)
    geom_box("camera_housing", (0.050, 0.020, 0.026), (0.012, 0.016, 0.014), "s1_turret")
    geom_box("camera_housing_lens_frame", (0.062, 0.020, 0.026), (0.0025, 0.012, 0.010), "s1_turret_dark")
    geom_cyl("camera_lens", (0.062, 0.020, 0.026), (0.069, 0.020, 0.026), 0.0072, "s1_lens")
    geom_cyl("camera_lens_glint", (0.069, 0.020, 0.026), (0.070, 0.020, 0.026), 0.0045, "s1_trim_cyan")
    # small right-front sensor / armor button
    geom_box("sensor_box", (0.050, -0.019, 0.026), (0.010, 0.013, 0.011), "s1_turret_dark")
    geom_box("sensor_eye", (0.061, -0.019, 0.026), (0.002, 0.005, 0.004), "s1_lens")
    # barrel assembly: shroud + dark tube + orange muzzle with two bores
    geom_box("barrel_shroud", (0.052, 0.0, -0.001), (0.022, 0.023, 0.021), "s1_turret")
    geom_box("barrel_shroud_top", (0.052, 0.0, 0.022), (0.016, 0.016, 0.004), "s1_turret_dark")
    geom_cyl("barrel_tube", (0.060, 0.0, 0.000), (0.158, 0.0, 0.000), 0.0135, "s1_barrel")
    geom_cyl("barrel_shroud_collar", (0.060, 0.0, 0.000), (0.066, 0.0, 0.000), 0.022, "s1_turret_dark")
    geom_cyl("muzzle_orange", (0.156, 0.0, 0.000), (0.180, 0.0, 0.000), 0.0175, "s1_barrel_tip")
    geom_cyl("muzzle_face", (0.180, 0.0, 0.000), (0.184, 0.0, 0.000), 0.0150, "s1_chassis_mid")
    geom_cyl("muzzle_bore_top", (0.184, 0.0, 0.0065), (0.186, 0.0, 0.0065), 0.0040, "s1_black")
    geom_cyl("muzzle_bore_bottom", (0.184, 0.0, -0.0065), (0.186, 0.0, -0.0065), 0.0040, "s1_black")
    # twin antennas with spring bases at turret rear top
    for side, sy in (("l", 1.0), ("r", -1.0)):
        ax, ay = -0.040, sy * 0.030
        # spring base stack
        geom_cyl(f"antenna_base_{side}", (ax, ay, 0.050), (ax, ay, 0.066), 0.0072, "s1_turret_dark")
        for k in range(4):
            z0 = 0.066 + 0.006 * k
            geom_cyl(f"antenna_spring_{side}_{k}", (ax, ay, z0), (ax, ay, z0 + 0.0036), 0.0085, "s1_black")
        geom_capsule(f"antenna_rod_{side}", (ax, ay, 0.090), (ax - 0.014, sy * 0.045, 0.188),
                     0.0034, "s1_black")
        geom_capsule(f"antenna_tip_{side}", (ax - 0.014, sy * 0.045, 0.188),
                     (ax - 0.016, sy * 0.046, 0.196), 0.0038, "s1_turret")
    add('          <inertial pos="0.010 0.000 0.000" mass="0.25" diaginertia="0.00006 0.00009 0.00009" quat="1 0 0 0"/>')
    add('        </body>')
    add('      </body>')
    add('    </body>')
    add('  </worldbody>')
    add('')
    add('  <actuator>')
    add('    <velocity name="act_bx" joint="base_x" kv="40.0" ctrlrange="-0.36 0.5" forcerange="-30 30"/>')
    add('    <velocity name="act_by" joint="base_y" kv="40.0" ctrlrange="-0.40 0.40" forcerange="-30 30"/>')
    add('    <velocity name="act_byaw" joint="base_yaw" kv="15.0" ctrlrange="-1.5 1.5" forcerange="-10 10"/>')
    add('    <position name="act_gyaw" joint="gimbal_yaw" kp="8.0" ctrlrange="-4.363323 4.363323" forcerange="-5 5"/>')
    add('    <position name="act_gpitch" joint="gimbal_pitch" kp="8.0" ctrlrange="-0.349066 0.610865" forcerange="-5 5"/>')
    add('  </actuator>')
    add('</mujoco>')
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    xml = build()
    OUT_XML.write_text(xml, encoding="utf-8")
    print(f"wrote {OUT_XML} ({len(xml)} bytes)")


if __name__ == "__main__":
    main()