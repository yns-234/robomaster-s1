"""Real-robot parameter table for the RoboMaster S1, with sources and provenance.

HONESTY RULE (core user requirement): the S1 has NO officially opened external SDK.
DJI's official Python SDK and plaintext SDK are documented for the RoboMaster EP / EP Core
(and Tello Edu), NOT the S1. The S1 and EP share the same base chassis / gimbal / camera /
battery platform, so EP official specs are used here as the best available source for the
S1 base platform, and every S1-specific difference is flagged `estimated`.

Provenance tags:
  official   - a number read from a DJI official page / official SDK doc (URL given).
  cad_sim    - a number derived from this repo's CAD meshes / sim model (not DJI official).
  estimated  - an engineering estimate or an S1-specific value not confirmed by DJI; MUST
               be bench-verified before trusting it on hardware.

Nothing here authorizes a real connection. RealHAL stays gated and unimplemented at the
transport boundary until the user completes the bench calibration in CALIBRATION.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import (
    CameraSpec,
    ChassisLimits,
    GimbalLimits,
    IMUSpec,
    MotorLimits,
)

# ── Source URLs (official unless noted) ────────────────────────────────────────────────
EP_SPEC_URL = "https://www.dji.com/cn/robomaster-ep/specs"
SDK_INTRO_URL = "https://robomaster-dev.readthedocs.io/zh-cn/latest/introduction.html"
SDK_TEXT_INTRO_URL = "https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/intro.html"
SDK_PROTOCOL_URL = "https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/protocol_api.html"
SDK_CONNECTION_URL = "https://robomaster-dev.readthedocs.io/zh-cn/latest/text_sdk/connection.html"
SDK_GIMBAL_URL = "https://raw.githubusercontent.com/dji-sdk/RoboMaster-SDK/master/src/robomaster/gimbal.py"
SDK_REPO_URL = "https://github.com/dji-sdk/RoboMaster-SDK"
EP_PROGRAM_MANUAL_URL = "https://dl.djicdn.com/downloads/ROBOMASTER_EP/RoboMaster_EP_Programming_Manual_CHS.pdf"
# Community / reverse-engineering routes (unofficial, cited as routes only):
CAN_ROUTE_URL = "https://github.com/proroklab/robomaster_sdk_can"
ROS_ROUTE_URL = "https://github.com/jukindle/robomaster_ros"
S1_WIFI_ROUTE_URL = "https://github.com/tatsuyai713/RoboMaster-S1-WiFi-SDK"
S1_PY_ROUTE_URL = "https://github.com/0x4nur4g/robomaster-s1"
# WS6 verification addendum: the DJI official S1 spec page (the S1 has its own spec
# page, so the numbers are no longer extrapolated from the EP platform alone)
S1_SPEC_URL = "https://www.dji.com/mobile/robomaster-s1/specs"
# WS6 verification addendum: the DJI official store S1 mecanum wheel specs
# (diameter / roller count / single-wheel weight)
S1_WHEEL_URL = "https://store.dji.com/cn/product/robomaster-s1-mecanum-wheel?vid=81261"
# WS6 verification addendum: the official community SBus interface tutorial and channel
# definitions (a fixed ch1-ch7 mapping)
SBUS_TUTORIAL_URL = "https://bbs.dji.com/pro/detail?tid=233744"
SBUS_CHANNEL_URL = "https://bbs.dji.com/pro/detail?tid=233471"
# WS6 verification addendum: the community root_me / adb / upload.sh cracking route
# (unofficial, firmware-sensitive)
CSG_ROUTE_URL = "https://opencsg.com/codes/OpenCSG/csg-robomaster"
ROOTME_FORUM_URL = "https://forum.dji.com/forum.php?mod=viewthread&tid=236905"
EET_SBUS_URL = "https://www.eet-china.com/mp/a73596.html"
# M3508 P19 geared motor datasheet (it pairs with the C620 ESC; it is not the same ESC
# or gearbox as the S1's custom M3508I)
M3508_P19_DATASHEET_URL = ("https://www.mouser.com/datasheet/2/744/"
                           "RoboMaster_M3508_P19_Brushless_DC_Gear_Motor_V1.0-1551061.pdf")


@dataclass(frozen=True)
class ParamRow:
    name: str
    value: str
    unit: str
    provenance: str  # official | cad_sim | estimated
    source_url: str
    note: str = ""


# The full real-robot parameter table. Rendered into docs/04 by selftest/doc tooling.
REAL_PARAM_ROWS: tuple[ParamRow, ...] = (
    ParamRow("Total weight (EP infantry)", "3.4", "kg", "official", EP_SPEC_URL,
             "EP infantry official; platform reference only"),
    # WS6 verification: the S1 official spec page states "weight approx. 3.3 kg", so
    # the value was upgraded from estimated (~3.3) to official (3.3)
    ParamRow("Total weight (S1)", "3.3", "kg", "official", S1_SPEC_URL,
             "S1 official spec page: weight approx. 3.3 kg; not extrapolated from EP"),
    ParamRow("Dimensions (EP infantry)", "320x240x270", "mm", "official", EP_SPEC_URL,
             "length x width x height"),
    # WS6 verification: the S1 official spec page gives the same 320×240×270 mm size
    ParamRow("Dimensions (S1)", "320x240x270", "mm", "official", S1_SPEC_URL,
             "length x width x height; S1 official spec page"),
    # WS6 verification: the official store gives a 100 mm mecanum wheel diameter
    # (radius 0.050 m); the repo CAD had 0.05754 (115 mm) -- the geometry difference
    # awaits a measured check
    ParamRow("Wheel radius", "0.050", "m", "official", S1_WHEEL_URL,
             "official mecanum wheel diameter 100 mm; CAD meshes_v5 had 0.05754 (115 mm), "
             "pending a measured check"),
    ParamRow("Wheelbase", "0.220", "m", "cad_sim", "",
             "2*HALF_WHEELBASE_M=0.220 (mecanum_physics.py); not published officially, "
             "pending a measurement"),
    ParamRow("Track", "0.18784", "m", "cad_sim", "",
             "2*HALF_TRACK_M=0.18784 (mecanum_physics.py); not published officially, "
             "pending a measurement"),
    ParamRow("Mecanum roller count", "12", "per wheel", "official", S1_WHEEL_URL,
             "official store: 12 rollers per mecanum wheel"),
    ParamRow("Mecanum single-wheel weight", "157", "g", "official", S1_WHEEL_URL,
             "official store: 157 g per mecanum wheel"),
    ParamRow("Mecanum roller angle", "45", "deg", "cad_sim", "",
             "standard mecanum 45°; the S1 store page states no angle, "
             "pending a measured check"),
    ParamRow("Motor model", "M3508I", "-", "official", S1_SPEC_URL,
             "S1 custom brushless motor, FOC drive, speed loop; a different gearbox and "
             "different parameters from the M3508 P19 (C620 ESC)"),
    ParamRow("Motor max speed", "1000", "rpm", "official", S1_SPEC_URL,
             "S1 official spec page: max speed 1000 rpm (motor side, not wheel side)"),
    ParamRow("Motor max torque", "0.25", "N·m", "official", S1_SPEC_URL,
             "S1 official spec page: max output torque 0.25 N·m"),
    ParamRow("Motor max power", "19", "W", "official", S1_SPEC_URL,
             "S1 official spec page: max output power 19 W"),
    # WS6 verification: the S1 official pages publish only the "maximum" values, no
    # rated (continuous) torque / speed; the M3508 P19 / C620 figures come from a
    # different ESC and are reference only, never to be applied directly to the S1
    ParamRow("Motor rated (continuous) torque/speed", "not published", "-", "estimated",
             M3508_P19_DATASHEET_URL,
             "the S1 does not publish rated values; reference M3508 P19 + C620: "
             "3 N·m @ 469 rpm / stall 4.5 N·m, a different ESC, never apply directly"),
    ParamRow("Wheel-side speed ceiling (sim)", "18", "rad/s", "cad_sim", "",
             "about 172 rpm at the wheel; a different reference point from the motor's "
             "1000 rpm, the mapping awaits a measurement"),
    ParamRow("Chassis max acceleration", "not published", "m/s²", "estimated", "",
             "the DJI official spec pages publish no acceleration; never invent a "
             "value, the first upload always uses the conservative limit tier"),
    ParamRow("Chassis forward speed", "0-3.5", "m/s", "official", S1_SPEC_URL,
             "S1 official spec page; the sim / conservative envelope is far below this"),
    ParamRow("Chassis backward speed", "0-2.5", "m/s", "official", S1_SPEC_URL,
             "S1 official spec page"),
    ParamRow("Chassis strafe speed", "0-2.8", "m/s", "official", S1_SPEC_URL,
             "S1 official spec page"),
    ParamRow("Chassis max rotation", "600", "deg/s", "official", S1_SPEC_URL,
             "about 10.47 rad/s; S1 official spec page"),
    ParamRow("Gimbal yaw controllable range", "±250", "deg", "official", S1_SPEC_URL,
             "mechanical limit ±270 deg; S1 official spec page"),
    ParamRow("Gimbal pitch controllable range (DJI up+)", "-20~+35", "deg", "official",
             S1_SPEC_URL,
             "DJI convention: pitch positive = up; mechanical limit -24~+41 deg; "
             "S1 official spec page"),
    ParamRow("Gimbal max rotation speed", "540", "deg/s", "official", S1_SPEC_URL,
             "about 9.42 rad/s; S1 official spec page"),
    ParamRow("Gimbal jitter control precision", "±0.02", "deg", "official", S1_SPEC_URL,
             "on level ground and without firing; S1 official spec page"),
    ParamRow("SDK moveto pitch software limit", "-25~+30", "deg", "official",
             SDK_GIMBAL_URL,
             "the gimbal.moveto software limit, more conservative than the mechanically "
             "controllable range"),
    ParamRow("Camera FOV", "120", "deg", "official", S1_SPEC_URL,
             "the sim renders fovy=60 deg (narrower than the real camera), to be aligned; "
             "S1 official spec page"),
    ParamRow("Camera max photo resolution", "2560x1440", "px", "official", S1_SPEC_URL,
             "1/4 inch CMOS, 5 effective megapixels; S1 official spec page"),
    ParamRow("Camera video resolution", "1920x1080@30 / 1280x720@30", "px@fps", "official",
             S1_SPEC_URL,
             "FHD/HD, max video bitrate 16 Mbps; S1 official spec page"),
    ParamRow("Video-link live resolution", "1280x720@30", "px@fps", "official",
             S1_SPEC_URL,
             "max bitrate 6 Mbps; S1 official spec page"),
    ParamRow("Video-link latency (direct)", "80-100", "ms", "official", S1_SPEC_URL,
             "router mode 100-120 ms; the vision policy latency budget; "
             "S1 official spec page"),
    ParamRow("Battery capacity", "2400", "mAh", "official", S1_SPEC_URL,
             "nominal 10.8 V, charge limit 12.6 V, LiPo 3S; S1 official spec page"),
    ParamRow("Battery energy", "25.92", "Wh", "official", S1_SPEC_URL,
             "the battery weighs 169 g; S1 official spec page"),
    ParamRow("Battery life", "35", "min", "official", S1_SPEC_URL,
             "level ground at a constant 2.0 m/s; about 100 min of idle standby; "
             "S1 official spec page"),
    ParamRow("Control/push frequency", "{1,5,10,20,30,50}", "Hz", "official",
             SDK_PROTOCOL_URL,
             "the EP SDK push frequency tiers; the S1 Lab internal loop rate is not "
             "published officially, this project runs its control loop at 20 Hz"),
    ParamRow("Control port (plaintext SDK)", "40923", "TCP", "official", SDK_CONNECTION_URL,
             "direct IP 192.168.2.1"),
    ParamRow("Video port", "40921", "TCP", "official", SDK_CONNECTION_URL, "H.264"),
    ParamRow("Audio port", "40922", "TCP", "official", SDK_CONNECTION_URL, "Opus"),
    ParamRow("Push port", "40924", "UDP", "official", SDK_CONNECTION_URL, "state push"),
    ParamRow("Event port", "40925", "TCP", "official", SDK_CONNECTION_URL, ""),
    ParamRow("USB RNDIS IP", "192.168.42.2", "-", "official", SDK_CONNECTION_URL,
             "USB connection"),
    ParamRow("UART baud rate", "115200 8N1", "-", "official", SDK_CONNECTION_URL,
             "motion controller UART; control / push / event only, no video"),
    ParamRow("S1 external SDK availability", "not opened", "-", "official", SDK_INTRO_URL,
             "the official Python / plaintext SDK docs target EP / Tello Edu and exclude "
             "the S1; the S1 offers only in-app Python / Lab programming"),
)


def real_param_table() -> list[dict[str, str]]:
    """Return the parameter table as plain dicts (for JSON / doc rendering)."""
    return [
        {
            "name": r.name, "value": r.value, "unit": r.unit,
            "provenance": r.provenance, "source_url": r.source_url, "note": r.note,
        }
        for r in REAL_PARAM_ROWS
    ]


# ── Conservative HAL defaults derived from the table + existing bridge config ──────────
# These align with deploy/robomaster/bridge/config_v2.json (limits_first / limits_conservative)
# and runtime/safety.py. They are SAFE envelopes, not the hardware maximums above.

def default_chassis_limits(stage: str = "conservative") -> ChassisLimits:
    """stage='first' -> bench/low-speed envelope; 'conservative' -> sim2real envelope."""
    if stage == "first":
        return ChassisLimits(vx_min=-0.20, vx_max=0.20, vy_limit=0.15, wz_limit=0.60)
    return ChassisLimits(vx_min=-0.36, vx_max=0.50, vy_limit=0.40, wz_limit=1.50)


def default_gimbal_limits(backend: str = "sim") -> GimbalLimits:
    """Canonical frame (pitch DOWN positive).

    sim   : the sim lane's reachable range [-20deg, +35deg] (up 20 / down 35).
    real  : a CONSERVATIVE safe intersection [-20deg, +20deg] (up 20 / down 20). The real
            DJI controllable range is -20~+35deg UP-positive == [-35deg, +20deg] in this
            DOWN-positive frame, and the SDK moveto software limit is [-25,+30] UP-positive
            == [-30,+25] here. The sim can tilt DOWN 35deg but real hardware can only DOWN
            ~20-25deg: this is a genuine sim2real gap. Default real limits stay conservative
            until bench calibration widens them. See README / docs/04.
    """
    if backend == "real":
        return GimbalLimits(
            yaw_limit_rad=math.radians(250.0),
            pitch_min_rad=math.radians(-20.0),
            pitch_max_rad=math.radians(20.0),
            max_rate_rad_s=math.radians(180.0),  # conservative rate (runtime max_rate_dps)
            max_step_rad=math.radians(180.0) * 0.05,
        )
    return GimbalLimits()


# Wheel radius, and the one number a backend has to choose for itself.
#
# The shipped S1 mecanum wheel is 100 mm in diameter (official store page, see the
# "Wheel radius" row of REAL_PARAM_ROWS), so its radius is 0.050 m. The repository CAD
# (meshes_v5) and the MuJoCo collision cylinder are 0.05754 m (115 mm). A chassis twist
# is turned into wheel speeds with this radius (mock_real_hal._wheel_targets), so the
# difference is a straight speed factor on every commanded twist: with the CAD radius on
# the real robot it travels 0.050 / 0.05754 = 0.869x of the commanded speed, and the yaw
# rate scales the same way. The simulator cannot show this, because the MuJoCo roller
# traction is built from the same radius the driver believes (mecanum_physics.py), so a
# mismatch cancels itself there -- the defect is only ever visible on the robot.
REAL_WHEEL_RADIUS_M = 0.050
SIM_WHEEL_RADIUS_M = 0.05754

# Wheel-speed ceiling. 18 rad/s is a SIM-ONLY placeholder: it is the cap the MuJoCo wheel
# actuator uses, and on the official 0.050 m wheel it corresponds to 0.90 m/s, roughly a
# quarter of the published 3.5 m/s. Using it as the real car's ceiling silently clips
# almost every command (measured on the round-11 replay: 95.3% of steps saturate and the
# achieved/commanded twist ratio is 0.853).
# The real value below is derived from the official top speed, NOT measured on this car,
# so it is reported with ceiling_confirmed=False until a bench measurement replaces it.
SIM_WHEEL_SPEED_CEILING_RAD_S = 18.0
REAL_WHEEL_SPEED_CEILING_RAD_S = 3.5 / REAL_WHEEL_RADIUS_M  # 70 rad/s, spec-derived


def default_motor_limits(backend: str, ceiling_rad_s: float | None = None,
                         ceiling_confirmed: bool | None = None) -> MotorLimits:
    """Motor envelope for a backend.

    "real" is the shipped robot (official 100 mm wheel); "sim" is the repository CAD
    wheel the MuJoCo model is built from. The backend is required rather than defaulted
    because the two differ by 15% and picking the wrong one is a silent speed error.

    ceiling_rad_s overrides the wheel-speed ceiling (pass 18.0 to reproduce the pre-fix
    real-backend behaviour); ceiling_confirmed marks whether the ceiling was measured.
    """
    if backend == "real":
        ceil = REAL_WHEEL_SPEED_CEILING_RAD_S if ceiling_rad_s is None else float(ceiling_rad_s)
        conf = False if ceiling_confirmed is None else bool(ceiling_confirmed)
        return MotorLimits(wheel_radius_m=REAL_WHEEL_RADIUS_M, max_wheel_rad_s=ceil,
                           ceiling_confirmed=conf)
    if backend == "sim":
        ceil = SIM_WHEEL_SPEED_CEILING_RAD_S if ceiling_rad_s is None else float(ceiling_rad_s)
        conf = True if ceiling_confirmed is None else bool(ceiling_confirmed)
        return MotorLimits(wheel_radius_m=SIM_WHEEL_RADIUS_M, max_wheel_rad_s=ceil,
                           ceiling_confirmed=conf)
    raise ValueError(f"unknown backend {backend!r}")


def default_camera_spec(backend: str = "sim") -> CameraSpec:
    if backend == "real":
        # Real link is 720p30 with 80-120 ms latency; policy input is downscaled to 128x72.
        return CameraSpec(width=128, height=72, fov_deg=120.0, fps=30.0,
                          latency_s=0.10, color_order="rgb")
    return CameraSpec(width=128, height=72, fov_deg=60.0, fps=30.0,
                      latency_s=0.0, color_order="rgb")


def default_imu_spec() -> IMUSpec:
    return IMUSpec()


__all__ = [
    "ParamRow", "REAL_PARAM_ROWS", "real_param_table",
    "default_chassis_limits", "default_gimbal_limits", "default_motor_limits",
    "default_camera_spec", "default_imu_spec",
    "REAL_WHEEL_RADIUS_M", "SIM_WHEEL_RADIUS_M",
    "EP_SPEC_URL", "SDK_INTRO_URL", "SDK_TEXT_INTRO_URL", "SDK_PROTOCOL_URL",
    "SDK_CONNECTION_URL", "SDK_GIMBAL_URL", "SDK_REPO_URL", "EP_PROGRAM_MANUAL_URL",
    "CAN_ROUTE_URL", "ROS_ROUTE_URL", "S1_WIFI_ROUTE_URL", "S1_PY_ROUTE_URL",
    "S1_SPEC_URL", "S1_WHEEL_URL", "SBUS_TUTORIAL_URL", "SBUS_CHANNEL_URL",
    "CSG_ROUTE_URL", "ROOTME_FORUM_URL", "EET_SBUS_URL", "M3508_P19_DATASHEET_URL",
]
