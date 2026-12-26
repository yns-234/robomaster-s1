"""Five real-physics validation tests for RoboMaster S1 v5 (`robomaster_s1_v5_phys.xml`).

Checks:
  1. Gravity drop & settling (no penetration, no explosion, upright pose).
  2. Body-frame turn 90 deg -> forward drive + lateral mecanum strafe.
  3. Real inclined ramp climb (pitch response matches slope angle, gravity acts).
  4. Low-friction ice patch (`priority=1, friction=0.10`) causes real sliding.
  5. Solid wall stop/bounce and pushing a freejoint dynamic crate.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tasks.robomaster.common.mecanum_physics import (  # noqa: E402
    MecanumMuJoCoDriver,
    MecanumParams,
)

S1_V5_XML = REPO_ROOT / "assets" / "robomaster" / "robomaster_s1_v5_phys.xml"
OUT_JSON = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_model_v5', 'phys_verify_report.json'))


def _make_world(extra_worldbody: str = "", floor_friction: str = "1.0 0.005 0.0001"):
    base_xml = f"""
<mujoco model="s1_v5_test_world">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="20 20 0.1" contype="1" conaffinity="1"
          friction="{floor_friction}" rgba="0.3 0.35 0.4 1"/>
    {extra_worldbody}
  </worldbody>
</mujoco>
"""
    world = mujoco.MjSpec.from_string(base_xml)
    robot = mujoco.MjSpec.from_file(str(S1_V5_XML))
    frame = world.worldbody.add_frame()
    world.attach(robot, prefix="", frame=frame)
    model = world.compile()
    data = mujoco.MjData(model)
    return model, data


def _step_drive(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    driver: MecanumMuJoCoDriver,
    duration_s: float,
    vx: float = 0.0,
    vy: float = 0.0,
    wz: float = 0.0,
):
    steps = int(round(duration_s / model.opt.timestep))
    last = None
    for _ in range(steps):
        driver.apply(data, vx, vy, wz)
        mujoco.mj_step(model, data)
        last = driver.body_state(data)
    return last


def test_drop_and_settle() -> dict:
    model, data = _make_world()
    # Start 15 cm above the floor to prove true gravity drop & wheel contact.
    data.qpos[2] = 0.22
    mujoco.mj_forward(model, data)
    driver = MecanumMuJoCoDriver(model)
    st = _step_drive(model, data, driver, 1.5)
    assert 0.065 <= st["z"] <= 0.080, f"Unexpected settled z={st['z']:.4f}"
    assert abs(st["roll"]) < 0.03 and abs(st["pitch"]) < 0.03, f"Tilted: {st}"
    return {"pass": True, "settled_z": round(st["z"], 5), "roll": round(st["roll"], 5), "pitch": round(st["pitch"], 5)}


def test_body_frame_and_strafe() -> dict:
    model, data = _make_world()
    driver = MecanumMuJoCoDriver(model, params=MecanumParams(max_vx_mps=0.6, max_vy_mps=0.5))
    _step_drive(model, data, driver, 0.5)

    # Rotate ~90 deg CCW via real differential wheel torque.
    p0 = driver.body_state(data)
    st_turn = _step_drive(model, data, driver, 1.8, wz=0.9)
    dyaw_deg = math.degrees(st_turn["yaw"] - p0["yaw"])
    assert 50.0 <= dyaw_deg <= 130.0, f"Turn failed: dyaw={dyaw_deg:.1f} deg"

    # Now drive forward in body frame; displacement should follow heading (+Y dominant).
    p1 = driver.body_state(data)
    st_fwd = _step_drive(model, data, driver, 1.5, vx=0.45)
    dx_w, dy_w = st_fwd["x"] - p1["x"], st_fwd["y"] - p1["y"]
    fwd_proj = dx_w * math.cos(p1["yaw"]) + dy_w * math.sin(p1["yaw"])
    lat_proj = -dx_w * math.sin(p1["yaw"]) + dy_w * math.cos(p1["yaw"])
    assert fwd_proj > 0.35 and abs(lat_proj) < 0.15, f"Heading mismatch: fwd={fwd_proj:.3f}, lat={lat_proj:.3f}"

    # Pure lateral strafe (+Y in body frame).
    p2 = driver.body_state(data)
    st_str = _step_drive(model, data, driver, 1.5, vy=0.35)
    dx2, dy2 = st_str["x"] - p2["x"], st_str["y"] - p2["y"]
    str_lat = -dx2 * math.sin(p2["yaw"]) + dy2 * math.cos(p2["yaw"])
    assert str_lat > 0.25, f"Strafe failed: lat={str_lat:.3f}"

    return {
        "pass": True,
        "dyaw_deg": round(dyaw_deg, 2),
        "fwd_proj_m": round(fwd_proj, 4),
        "fwd_lat_drift_m": round(lat_proj, 4),
        "strafe_lat_m": round(str_lat, 4),
    }


def test_ramp_climb() -> dict:
    # Real 8-degree ramp starting at x=0.5 m, length 1.6 m (height ~0.22 m).
    angle_deg = 8.0
    ang = math.radians(angle_deg)
    half_len = 0.80
    cx = 0.50 + half_len * math.cos(ang)
    cz = half_len * math.sin(ang) - 0.02 * math.cos(ang)
    ramp_xml = f"""
    <geom name="ramp" type="box" pos="{cx:.4f} 0 {cz:.4f}" size="{half_len:.4f} 0.45 0.02"
          euler="0 {-ang:.6f} 0" contype="1" conaffinity="1" friction="1.1 0.005 0.0001"/>
    """
    model, data = _make_world(ramp_xml)
    driver = MecanumMuJoCoDriver(model)
    _step_drive(model, data, driver, 0.4)

    max_z = 0.0
    min_pitch_deg = 0.0  # negative pitch = nose up in right-handed +Y pitch
    for _ in range(int(round(3.5 / model.opt.timestep))):
        driver.apply(data, vx_cmd=0.45, vy_cmd=0.0, wz_cmd=0.0)
        mujoco.mj_step(model, data)
        st = driver.body_state(data)
        max_z = max(max_z, st["z"])
        min_pitch_deg = min(min_pitch_deg, math.degrees(st["pitch"]))

    assert max_z > 0.16, f"Failed to climb ramp: max_z={max_z:.4f}"
    assert min_pitch_deg < -4.0, f"No real nose-up pitch on ramp: min_pitch={min_pitch_deg:.2f} deg"
    return {
        "pass": True,
        "ramp_angle_deg": angle_deg,
        "max_z_m": round(max_z, 4),
        "nose_up_pitch_deg": round(-min_pitch_deg, 2),
    }


def test_ice_low_friction() -> dict:
    # Stop distance on rubber (mu=1.0) vs ice patch (priority=1, mu=0.08).
    def coast_distance(floor_mu: str) -> float:
        extra = ""
        if floor_mu == "ice":
            extra = (
                '<geom name="ice_slab" type="box" pos="1.5 0 -0.009" size="3.0 1.5 0.01" '
                'contype="1" conaffinity="1" priority="1" friction="0.08 0.001 0.0001"/>'
            )
        model, data = _make_world(extra)
        driver = MecanumMuJoCoDriver(model)
        _step_drive(model, data, driver, 0.4)
        # Spin up to speed first via a short initial kick on body velocity so both start equally.
        data.qvel[0] = 0.60
        mujoco.mj_forward(model, data)
        x0 = driver.body_state(data)["x"]
        # Command zero wheel velocity and measure real stopping slide.
        st = _step_drive(model, data, driver, 1.5, vx=0.0, vy=0.0, wz=0.0)
        return st["x"] - x0

    d_rubber = coast_distance("rubber")
    d_ice = coast_distance("ice")
    assert d_ice > d_rubber * 2.0, f"Ice did not slide more: rubber={d_rubber:.4f}, ice={d_ice:.4f}"
    return {
        "pass": True,
        "stop_dist_rubber_m": round(d_rubber, 4),
        "stop_dist_ice_m": round(d_ice, 4),
        "ratio": round(d_ice / max(d_rubber, 1e-6), 2),
    }


def test_wall_collision_and_push_box() -> dict:
    # Wall at x=0.90 blocks robot; light box at x=0.45 gets pushed forward cleanly.
    extra = """
    <geom name="wall" type="box" pos="0.90 0 0.15" size="0.03 0.60 0.15" contype="1" conaffinity="1"/>
    <body name="crate" pos="0.45 0 0.06">
      <freejoint name="crate_j"/>
      <geom name="crate_g" type="box" size="0.06 0.06 0.06" mass="0.35"
            contype="1" conaffinity="1" friction="0.35 0.005 0.0001"/>
    </body>
    """
    model, data = _make_world(extra)
    driver = MecanumMuJoCoDriver(model)
    _step_drive(model, data, driver, 0.3)
    crate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "crate")
    cx0 = float(data.xpos[crate_id, 0])
    st = _step_drive(model, data, driver, 2.5, vx=0.45)
    cx1 = float(data.xpos[crate_id, 0])
    pushed = cx1 - cx0
    assert pushed > 0.12, f"Crate was not pushed: delta={pushed:.4f}"
    assert st["x"] < 0.72, f"Robot penetrated wall: x={st['x']:.4f}"
    return {
        "pass": True,
        "crate_pushed_m": round(pushed, 4),
        "robot_final_x_m": round(st["x"], 4),
    }


def main() -> None:
    report = {
        "xml": str(S1_V5_XML),
        "tests": {
            "drop_and_settle": test_drop_and_settle(),
            "body_frame_and_strafe": test_body_frame_and_strafe(),
            "ramp_climb": test_ramp_climb(),
            "ice_low_friction": test_ice_low_friction(),
            "wall_collision_and_push_box": test_wall_collision_and_push_box(),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"ALL 5 REAL-PHYSICS TESTS PASSED -> {OUT_JSON}")


if __name__ == "__main__":
    main()
