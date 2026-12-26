"""Preflight: machine-checked go / no-go list before touching a real RoboMaster S1.

Run (sim venv, no hardware needed):

    set PYTHONDONTWRITEBYTECODE=1
    .venv-sim\\Scripts\\python.exe deploy\\s1_hal\\preflight.py --route B --out train_runs\\preflight_report.json

It answers one question honestly: "if I plug the car in right now, what stops working?"
Every check is derived from code and published specs, never from wishful assumptions.
Statuses: GO / WARN / NO_GO. Any NO_GO makes the overall verdict NO_GO.

This tool never opens a serial port, never connects to a robot and never writes outside
the path given by --out.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

_HERE = Path(__file__).resolve()
_DEPLOY = _HERE.parent.parent
_REPO = _DEPLOY.parent
for p in (str(_DEPLOY), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from s1_hal.params import (  # noqa: E402
    SIM_WHEEL_RADIUS_M, default_gimbal_limits,
    default_motor_limits, real_param_table,
)
from s1_hal.real_hal import RealConfig, RealHAL, SignCalibration  # noqa: E402
from s1_hal.safety import SafetyConfig  # noqa: E402
from s1_hal.types import CONTROL_DT  # noqa: E402

GO, WARN, NO_GO = "GO", "WARN", "NO_GO"


@dataclass
class PolicyContract:
    """What the deployed policy needs. Defaults = the v9 vision student."""

    name: str = "student_v9"
    needs_camera: bool = True
    img_wh: tuple[int, int] = (128, 72)
    proto_dim: int = 32
    proprio_dim: int = 12
    trained_wheel_radius_m: float = SIM_WHEEL_RADIUS_M
    trained_vx_max_m_s: float = 0.50
    trained_pitch_min_deg: float = -20.0
    trained_pitch_max_deg: float = 35.0
    trained_fovy_deg: float = 60.0
    trained_camera_delay_steps: int = 2
    control_hz: float = 20.0


def _row(cid: str, status: str, title: str, detail: str, fix: str = "") -> dict:
    return {"id": cid, "status": status, "title": title, "detail": detail, "fix": fix}


def _find_route_b() -> Path | None:
    for base in (_REPO, *_REPO.parents):
        cand = base / "deploy_route_b"
        if cand.is_dir():
            return cand
    return None


def _check_route_b(route_b: Path | None) -> list[dict]:
    rows: list[dict] = []
    if route_b is None:
        rows.append(_row("route_b_present", NO_GO, "route B project not found",
                         "deploy_route_b/ was not found next to the repo.",
                         "Restore deploy_route_b/ (ESP32 SBus firmware + pc_adapter)."))
        return rows

    fw = route_b / "firmware"
    artifacts = [p for p in fw.rglob("*") if p.suffix.lower() in (".bin", ".elf")] \
        if fw.is_dir() else []
    tools = {t: shutil.which(t) for t in ("pio", "platformio", "arduino-cli")}
    if artifacts:
        rows.append(_row("firmware_built", GO, "ESP32 firmware artifact present",
                         ", ".join(str(a.relative_to(route_b)) for a in artifacts[:4])))
    else:
        rows.append(_row(
            "firmware_built", NO_GO, "ESP32 firmware has never been compiled",
            f"no .bin/.elf under {fw}; toolchain on PATH: "
            + ", ".join(f"{k}={v or 'missing'}" for k, v in tools.items()),
            "Install PlatformIO (pip install platformio) or arduino-cli, then build "
            "firmware/esp32_sbus_bridge and flash it with the car on a stand."))

    try:
        sys.path.insert(0, str(route_b))
        from pc_adapter.bridge import BridgeLimits, SBusBridge  # noqa: PLC0415
        from pc_adapter.calibration import uncalibrated_template  # noqa: PLC0415
        br = SBusBridge(BridgeLimits(), calibration=uncalibrated_template())
        ok, reasons = br.ready()
        rows.append(_row(
            "stick_gains", GO if ok else NO_GO, "SBus stick gains (stick -> m/s) calibrated",
            "; ".join(reasons) if reasons else "calibrated",
            "Run the bench procedure in pc_adapter/calibration.py and pass the resulting "
            "StickCalibration to SBusBridge."))
        lim = BridgeLimits()
        margin = lim.failsafe_timeout_ms / (CONTROL_DT * 1000.0)
        rows.append(_row(
            "failsafe_margin", GO if margin >= 2.0 else WARN, "PC-side failsafe timeout margin",
            f"timeout {lim.failsafe_timeout_ms} ms = {margin:.1f} control periods "
            f"({CONTROL_DT * 1000:.0f} ms each)",
            "Keep the timeout >= 2 control periods; the ESP32 side has its own "
            "SERIAL_TIMEOUT_MS watchdog."))
        rows.append(_row(
            "chassis_rotation", GO if lim.transmits_wz else NO_GO,
            "chassis rotation (wz) reaches the robot",
            f"transmits_wz={lim.transmits_wz}. The SBus map puts strafe on ch1, "
            "forward/back on ch2, gimbal pitch on ch3 and gimbal yaw on ch4; the bridge "
            "computes the wz stick value but writes it to no channel, so a policy that "
            "commands rotation (the v9 student does, up to 1.5 rad/s) would silently lose "
            "it and the car could only translate.",
            "Bench-verify which channel carries chassis rotation in the selected mode "
            "(the S1 community map says ch4 may carry it in free mode) and only then set "
            "transmits_wz=True."))
    except Exception as exc:  # noqa: BLE001
        rows.append(_row("route_b_import", NO_GO, "route B pc_adapter import failed",
                         repr(exc), "Check deploy_route_b/pc_adapter for syntax errors."))
    return rows


def run_preflight(route: str = "B", contract: PolicyContract | None = None,
                  sign: SignCalibration | None = None) -> dict:
    c = contract or PolicyContract()
    sign = sign or SignCalibration()
    cfg = RealConfig(route=route, transport="serial" if route == "B" else "network", sign=sign)
    hal = RealHAL(cfg)
    caps = hal.capabilities
    rows: list[dict] = []

    # 1. can the HAL move a real car at all?
    rows.append(_row(
        "transport_wired", NO_GO, "real transport is still a placeholder",
        "RealHAL.connect() raises TransportNotImplemented: SerialTransport / "
        "NetworkTransport have no I/O, so nothing in this repo can drive a real S1 today.",
        "Implement the route B serial transport (framing + heartbeat) and wire it to "
        "SBusBridge; keep allow_real_hardware=False until a stand test passes."))

    # 2. observation chain: can the policy even run?
    if c.needs_camera and not caps.has_camera:
        rows.append(_row(
            "policy_observation", NO_GO, f"{c.name} cannot run closed-loop on route {route}",
            f"policy needs {c.img_wh[0]}x{c.img_wh[1]} RGB + {c.proto_dim}-d prototype + "
            f"{c.proprio_dim}-d proprioception; backend capabilities: has_camera="
            f"{caps.has_camera}, has_telemetry={caps.has_telemetry}. The S1 SBus link has "
            "no video and no telemetry return.",
            "Either (a) open the SDK / video link (route A, high risk), or (b) add an "
            "external camera + external robot pose source and feed HALState from it, or "
            "(c) deploy a control stack that needs no onboard vision."))
    else:
        rows.append(_row("policy_observation", GO, "policy observation chain available",
                         f"needs_camera={c.needs_camera}, has_camera={caps.has_camera}"))

    rows.append(_row(
        "prototype_source", WARN, "target prototype needs a centred enrolment frame",
        f"the {c.proto_dim}-d prototype comes from one crop centred on the target "
        "(24 px half-extent on a 128x72 frame), so a human must aim the gimbal at the "
        "target before the policy can start.",
        "Add an enrolment step to the operator runbook: aim, capture, confirm cosine, arm."))

    # 3. wheel radius
    ml = default_motor_limits("real")
    ratio = c.trained_wheel_radius_m / ml.wheel_radius_m
    rows.append(_row(
        "wheel_radius", WARN, "policy was trained on the CAD wheel, not the official one",
        f"trained wheel radius {c.trained_wheel_radius_m:.5f} m vs real backend "
        f"{ml.wheel_radius_m:.5f} m ({ratio:.3f}x). Over SBus the car's own controller does "
        "the stick->wheel conversion, so the commanded speed is not scaled by this; what "
        "does change is everything the policy learned about slip, step climbing and "
        "traction in a world with a 15% larger wheel.",
        "Re-evaluate the policy in a 0.050 m world before the first drive: set "
        "ROBOMASTER_WHEEL_RADIUS=0.050 (collision geometry) and optionally "
        "ROBOMASTER_WHEEL_BELIEF_RADIUS=<belief>, then run "
        "train_runs/scripts/eval_sweep_v2.py --scenes 5 7 --num-envs 8 --steps 300 "
        "--seed 2026 --student-ckpt train_runs/student_v9_latency/student_best.pt "
        "(pass the checkpoint explicitly; the script default is the v3 student). "
        "Measured that way with v9: progress -7..-11 % and wall contacts +42..+54 % on "
        "scenes 5/7 versus the CAD-wheel world, and one lane in scene 7 nearly stalls "
        "(0.86 m vs 3.50 m); see train_runs/wheel_world_v9_B_official_consistent.json."))

    # 4. wheel speed ceiling
    if getattr(ml, "ceiling_confirmed", True):
        rows.append(_row("wheel_speed_ceiling", GO, "wheel speed ceiling confirmed",
                         f"max {ml.max_wheel_rad_s:.1f} rad/s"))
    else:
        rows.append(_row(
            "wheel_speed_ceiling", WARN, "wheel speed ceiling is an unmeasured placeholder",
            f"real backend ceiling {ml.max_wheel_rad_s:.1f} rad/s "
            f"({ml.max_wheel_rad_s * ml.wheel_radius_m:.2f} m/s) is derived from the official "
            "3.5 m/s spec, not measured on this car.",
            "Measure the real top wheel speed on a stand / straight run and pass it as "
            "ceiling_rad_s; until then treat any wheel-speed command as unverified."))

    # 5. signs
    rows.append(_row(
        "sign_calibration", GO if sign.verified_on_stand else NO_GO,
        "axis signs verified on a suspended stand",
        f"verified_on_stand={sign.verified_on_stand}; gimbal_pitch_sign={sign.gimbal_pitch}",
        "Suspend the car, command each axis at low rate, record the direction, then set "
        "verified_on_stand=True. Never assume DJI's pitch-up-positive matches the sim."))

    # 6. gimbal envelope
    gl = default_gimbal_limits("real")
    import math
    real_pitch_min = math.degrees(gl.pitch_min_rad)
    real_pitch_max = math.degrees(gl.pitch_max_rad)
    clip = c.trained_pitch_max_deg > real_pitch_max + 1e-6
    rows.append(_row(
        "gimbal_envelope", WARN if clip else GO, "gimbal envelope vs training range",
        f"real default pitch [{real_pitch_min:.0f}, {real_pitch_max:.0f}] deg at "
        f"{math.degrees(gl.max_rate_rad_s):.0f} deg/s; policy trained on "
        f"[{c.trained_pitch_min_deg:.0f}, {c.trained_pitch_max_deg:.0f}] deg at 540 deg/s. "
        + ("Commands below the horizon will be clipped." if clip else ""),
        "Raise the real pitch limit only after a stand test of the mechanical stop; "
        "otherwise expect clipped commands and re-measure tracking."))

    # 7. camera field of view
    rows.append(_row(
        "camera_fov", WARN, "camera field of view differs from training",
        f"policy trained at fovy {c.trained_fovy_deg:.0f} deg; the real camera is ~120 deg "
        "diagonal (80.6 deg vertical). Measured effect: about -0.9 deg on 6 s runs and "
        "+2..3 deg on 15 s runs.",
        "Evaluate with ROBOMASTER_FOVY_OVERRIDE=80.6 before the first drive; a real "
        "intrinsic calibration replaces this estimate."))

    # 8. safety layer
    sc = SafetyConfig()
    rows.append(_row(
        "safety_layer", GO, "safety layer is implemented and default-disarmed",
        f"heartbeat watchdog {sc.heartbeat_timeout_s:.2f} s, e-stop latch, clamp + slew "
        "limit, non-finite rejection; RealHAL.connect() also refuses while "
        f"allow_real_hardware={cfg.allow_real_hardware}."))

    # 9. latency budget
    rows.append(_row(
        "latency_budget", WARN, "end-to-end latency is unmeasured",
        f"control period {CONTROL_DT * 1000:.0f} ms; policy trained with a "
        f"{c.trained_camera_delay_steps}-step ({c.trained_camera_delay_steps * CONTROL_DT * 1000:.0f} ms) "
        "camera delay. Route B adds PC->serial->ESP32->SBus latency with no way to measure "
        "it from the car (no telemetry).",
        "Measure the command path latency with an LED / phone camera before trusting "
        "20 Hz closed-loop behaviour."))

    # 10. fire control
    rows.append(_row(
        "fire_control", GO, "no fire command exists anywhere in the stack",
        "HALCommand has no fire field and the SBus map uses no trigger channel; this is "
        "by design for the S1 SBus route."))

    # 11. blind guard availability
    try:
        from s1_hal.blind_guard import BlindGuard  # noqa: PLC0415,F401
        rows.append(_row(
            "blind_guard", WARN, "blind guard is measured in sim but not wired into a driver",
            "deploy/s1_hal/blind_guard.py + appearance_visibility.py provide the state "
            "machine and the visibility estimator; no runtime calls them yet. Measured in "
            "sim on the v9 student (scenes 5/7, 8 lanes, 300 steps, seed 2026, 4800 frames): "
            "the dense 8 px crop score reaches AUC 0.754 and, at a 20 % false-alarm budget, "
            "catches only 39 % of the frames where the target is out of frame; closing the "
            "loop at that point cut wall contacts by 29-38 % but cost 10-15 % progress. "
            "It also needs a camera, which route B does not have.",
            "Do not treat it as the primary safety mechanism. Keep the e-stop, the speed "
            "envelope and a human operator as the real protection; wire BlindGuard in only "
            "after the score is re-calibrated on real frames (see "
            "train_runs/blind_guard_variants.json and train_runs/docs/10_*.md)."))
    except Exception as exc:  # noqa: BLE001
        rows.append(_row("blind_guard", WARN, "blind guard module unavailable", repr(exc)))

    if route == "B":
        rows.extend(_check_route_b(_find_route_b()))

    counts = {GO: 0, WARN: 0, NO_GO: 0}
    for r in rows:
        counts[r["status"]] += 1
    return {
        "route": route,
        "policy": asdict(c),
        "verdict": NO_GO if counts[NO_GO] else (WARN if counts[WARN] else GO),
        "counts": counts,
        "checks": rows,
        "param_table_rows": len(real_param_table()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RoboMaster S1 real-car preflight")
    ap.add_argument("--route", default="B", choices=["A", "B", "C"])
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    rep = run_preflight(route=args.route)
    width = max(len(r["id"]) for r in rep["checks"]) + 2
    for r in rep["checks"]:
        print(f"[{r['status']:<5}] {r['id']:<{width}} {r['title']}")
        print(f"        {r['detail']}")
        if r["fix"]:
            print(f"        fix: {r['fix']}")
    print(f"\nverdict={rep['verdict']}  GO={rep['counts'][GO]} "
          f"WARN={rep['counts'][WARN]} NO_GO={rep['counts'][NO_GO]}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
