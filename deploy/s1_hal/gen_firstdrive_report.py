"""Generate train_runs/ws6_firstdrive_report.json with measured envelope numbers.

Pure CPU, no MuJoCo/GPU. Re-runs the MockRealHAL loopback scenarios and records
the achieved (clamped) values, the first-drive envelope, and the FOV gap plan.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
_DEPLOY = _HERE.parent.parent
_REPO = _DEPLOY.parent
for p in (str(_DEPLOY), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from s1_hal import (  # noqa: E402
    ChassisCommand, GimbalCommand, HALCommand, MockRealHAL,
    RealFirstDriveProfile,
)

DEG = math.pi / 180.0


def _make_hal(profile: RealFirstDriveProfile) -> MockRealHAL:
    return MockRealHAL(
        mode="loopback",
        chassis_limits=profile.chassis,
        gimbal_limits=profile.gimbal,
        telemetry_latency_s=0.0,
    )


def run_scenarios(profile: RealFirstDriveProfile) -> list[dict]:
    results: list[dict] = []

    # 1. Chassis clamp.
    hal = _make_hal(profile)
    hal.connect()
    hal.arm()
    cmd = HALCommand(chassis=ChassisCommand(vx=3.0, vy=2.0, wz=3.0))
    st = None
    for _ in range(15):
        st = hal.step(cmd)
    results.append({
        "name": "chassis_command_clamped",
        "passed": abs(st.vbx_m_s) <= 1.0 + 1e-3 and abs(st.vby_m_s) <= 1.0 + 1e-3
        and abs(st.wbz_rad_s) <= 120.0 * DEG + 1e-3,
        "measured": {
            "vbx_m_s": round(st.vbx_m_s, 4), "vby_m_s": round(st.vby_m_s, 4),
            "wbz_rad_s": round(st.wbz_rad_s, 4),
            "wbz_deg_s": round(st.wbz_rad_s / DEG, 2),
        },
    })
    hal.disconnect()

    # 2. Gimbal rate clamp.
    hal = _make_hal(profile)
    hal.connect()
    hal.arm()
    cmd = HALCommand(gimbal=GimbalCommand(
        use_rate=True, yaw_rate_rad_s=300.0 * DEG, pitch_rate_rad_s=-300.0 * DEG))
    for _ in range(15):
        st = hal.step(cmd)
    results.append({
        "name": "gimbal_rate_clamped",
        "passed": abs(st.gimbal_yaw_rate_rad_s) <= 120.0 * DEG + 1e-3
        and abs(st.gimbal_pitch_rate_rad_s) <= 120.0 * DEG + 1e-3,
        "measured": {
            "yaw_rate_deg_s": round(st.gimbal_yaw_rate_rad_s / DEG, 2),
            "pitch_rate_deg_s": round(st.gimbal_pitch_rate_rad_s / DEG, 2),
        },
    })
    hal.disconnect()

    # 3. Gimbal position clamp.
    hal = _make_hal(profile)
    hal.connect()
    hal.arm()
    cmd = HALCommand(gimbal=GimbalCommand(yaw_rad=300.0 * DEG, pitch_rad=40.0 * DEG))
    for _ in range(25):
        st = hal.step(cmd)
    results.append({
        "name": "gimbal_position_clamped",
        "passed": abs(st.gimbal_yaw_rad) <= 250.0 * DEG + 1e-3
        and -35.0 * DEG - 1e-3 <= st.gimbal_pitch_rad <= 20.0 * DEG + 1e-3,
        "measured": {
            "yaw_deg": round(st.gimbal_yaw_rad / DEG, 2),
            "pitch_deg": round(st.gimbal_pitch_rad / DEG, 2),
        },
    })
    hal.disconnect()

    # 4. Estop latch + re-arm.
    hal = _make_hal(profile)
    hal.connect()
    hal.arm()
    hal.step(HALCommand(chassis=ChassisCommand(vx=0.3)))
    hal.estop("report_estop")
    for _ in range(12):
        st = hal.step(HALCommand(chassis=ChassisCommand(vx=0.5)))
    latched = hal.safety_status().estop_latched
    arm_refused = not hal.arm()[0]
    hal.clear_estop()
    rearmed = hal.arm()[0]
    results.append({
        "name": "estop_latches_and_rearm_required",
        "passed": latched and arm_refused and rearmed and abs(st.vbx_m_s) <= 0.01,
        "measured": {
            "estop_latched": latched, "arm_refused_while_latched": arm_refused,
            "rearm_ok_after_clear": rearmed,
            "vbx_m_s_after_stop": round(st.vbx_m_s, 4),
        },
    })
    hal.disconnect()

    # 5. Disarmed zeroes.
    hal = _make_hal(profile)
    hal.connect()
    st = hal.step(HALCommand(
        chassis=ChassisCommand(vx=0.5, vy=0.4, wz=0.5),
        gimbal=GimbalCommand(use_rate=True, yaw_rate_rad_s=1.0, pitch_rate_rad_s=-1.0)))
    results.append({
        "name": "disarmed_zeroes_command",
        "passed": st.vbx_m_s == 0.0 and st.vby_m_s == 0.0 and st.wbz_rad_s == 0.0
        and st.gimbal_yaw_rate_rad_s == 0.0 and st.gimbal_pitch_rate_rad_s == 0.0,
        "measured": {
            "vbx_m_s": st.vbx_m_s, "vby_m_s": st.vby_m_s, "wbz_rad_s": st.wbz_rad_s,
            "gimbal_yaw_rate_rad_s": st.gimbal_yaw_rate_rad_s,
            "gimbal_pitch_rate_rad_s": st.gimbal_pitch_rate_rad_s,
        },
    })
    hal.disconnect()

    return results


def main() -> int:
    t0 = time.time()
    profile = RealFirstDriveProfile.official_first_drive()
    results = run_scenarios(profile)
    elapsed = time.time() - t0
    passed = sum(1 for r in results if r["passed"])
    failed = sum(1 for r in results if not r["passed"])

    report = {
        "meta": {
            "task": "WS6 real-robot first-drive safety envelope RealFirstDriveProfile + "
                    "MockRealHAL loopback unit test",
            "generated_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime": "pure CPU; CUDA_VISIBLE_DEVICES empty; no training / GPU / MuJoCo stepping / render",
            "backend": "MockRealHAL loopback (hardware-free); real hardware NOT exercised",
        },
        "first_drive_envelope": profile.describe(),
        "tests": {
            "total": len(results), "passed": passed, "failed": failed,
            "all_passed": failed == 0, "elapsed_s": round(elapsed, 3),
            "results": results,
        },
        "fov_gap_plan": {
            "gap": "the sim camera renders fovy≈60° (gimbal_model 58°), the real robot "
                   "FOV=120°; this round changes no camera geometry and does not retrain.",
            "first_pass_image_alignment": [
                "Align the first drive with a digital zoom / centre crop: after taking the "
                "stream from the real robot, crop and scale the 120° frame to the equivalent "
                "field of view of the policy input, so that the target's angular scale in "
                "the image matches the 60° field of view of the sim; the barrel-distorted "
                "wide-angle edges are cropped away.",
                "Keep the policy input side at 128×72 (or the existing resolution); the "
                "crop / scale is real-robot stream preprocessing and does not change the "
                "SimHAL / MuJoCo geometry.",
                "For the first drive, validate the tracking under the narrow equivalent "
                "field of view first, and only widen the crop towards a wider field of view "
                "once the tracking is confirmed stable.",
            ],
            "domain_randomization_recommendations": [
                "During training / evaluation, randomize the camera FOV, the radial "
                "(barrel) distortion, the edge vignetting, the resolution and the motion "
                "blur, so that wide-angle samples are covered.",
                "Add target appearance / scale samples under different field-of-view "
                "scales, to improve the tracking robustness across fields of view.",
                "If the vision policy relies on an FOV assumption, it has to be "
                "re-calibrated after the real-robot alignment; do not silently change "
                "the sim fovy (that would change the whole vision pipeline).",
            ],
            "explicitly_not_done": [
                "The geometry parameters of motor_model.py / camera_model.py / "
                "gimbal_model.py were not modified.",
                "The policy was not retrained; no MuJoCo simulation stepping or rendering "
                "was run.",
            ],
        },
        "unverified_or_pending": [
            "The joystick / gimbal six-axis signs and the ch5/ch6/ch7 thresholds are "
            "placeholder defaults and must be calibrated on a suspended bench before the "
            "robot carries any load.",
            "The difference between the official 100 mm mecanum wheel diameter and the "
            "115 mm CAD value of the repo is pending a measured ruling (see docs/07).",
            "The official values for the motor's tau / max_accel / deadzone and for the "
            "chassis max acceleration are not published; they await a bench step-response "
            "measurement to be fixed.",
            "The video-link latency and the frame rate of the real robot must be measured "
            "on the robot; the latency range in this report comes from the official spec "
            "page.",
        ],
    }

    out = _REPO.parent.parent / "train_runs" / "ws6_firstdrive_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"passed={passed} failed={failed} elapsed={elapsed:.3f}s -> {out}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
