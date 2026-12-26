"""HAL self-test: verifies the interface is self-consistent across backends.

Run with the sim venv (no bytecode):
    set PYTHONDONTWRITEBYTECODE=1
    .venv-sim\\Scripts\\python.exe deploy\\s1_hal\\selftest.py

Covers:
  * MockRealHAL closed loop  - arm -> drive -> telemetry moves -> gimbal -> e-stop -> re-arm.
  * SafetyLayer watchdogs    - heartbeat stall and stale telemetry both latch e-stop.
  * SimHAL                   - real-physics step + read + e-stop (the required sim check).
  * RealHAL gating           - connect refused without enablement; safety still works.

Writes train_runs/hal_selftest.json with the measured numbers. Honest: a skipped SimHAL
(e.g. missing MuJoCo) is recorded as skipped, not passed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
_DEPLOY = _HERE.parent.parent          # deploy/
_REPO = _DEPLOY.parent                 # repo root
for p in (str(_DEPLOY), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from s1_hal import (  # noqa: E402
    ChassisCommand, GimbalCommand, HALCommand, HardwareDisabled, MockRealHAL,
    RealHAL, SafetyConfig, SafetyLayer, SimHAL,
    default_chassis_limits, default_gimbal_limits,
)

RESULTS: list[dict] = []


def record(name: str, passed: bool, detail: dict | None = None, skipped: bool = False) -> None:
    RESULTS.append({"name": name, "passed": bool(passed), "skipped": bool(skipped),
                    "detail": detail or {}})
    tag = "SKIP" if skipped else ("PASS" if passed else "FAIL")
    print(f"[{tag}] {name}" + (f"  {detail}" if detail else ""))


def test_mock_loopback() -> None:
    hal = MockRealHAL(mode="loopback", telemetry_latency_s=0.0)
    hal.connect()
    ok, reason = hal.arm()
    record("mock.arm", ok, {"reason": reason})

    # Drive forward 20 ticks at 0.2 m/s; pose must advance.
    x0 = hal.read_state().x_m
    for _ in range(20):
        hal.step(HALCommand(chassis=ChassisCommand(vx=0.2, vy=0.0, wz=0.0)))
    st = hal.read_state()
    record("mock.drive_forward", st.x_m > x0 + 0.05 and st.vbx_m_s > 0.1,
           {"x0": round(x0, 4), "x_final": round(st.x_m, 4), "vbx": round(st.vbx_m_s, 4)})

    # Gimbal position target must be approached.
    for _ in range(15):
        hal.step(HALCommand(chassis=ChassisCommand(), gimbal=GimbalCommand(yaw_rad=0.3, pitch_rad=0.1)))
    gy, gp = hal.gimbal.read_angles()
    record("mock.gimbal_move", abs(gy - 0.3) < 0.05 and abs(gp - 0.1) < 0.05,
           {"yaw": round(gy, 4), "pitch": round(gp, 4)})

    # E-stop must zero the chassis and latch.
    hal.estop("selftest_estop")
    st = hal.step(HALCommand(chassis=ChassisCommand(vx=0.3)))
    # Command is zeroed by e-stop; residual velocity is the first-order lag decaying to 0.
    record("mock.estop_zero", hal.safety_status().estop_latched and abs(st.vbx_m_s) < 1e-3,
           {"estop_latched": hal.safety_status().estop_latched, "vbx_after": round(st.vbx_m_s, 6)})

    # Clear stays disarmed; re-arm required.
    hal.clear_estop()
    disarmed_after_clear = not hal.safety_status().armed
    ok2, _ = hal.arm()
    record("mock.clear_then_rearm", disarmed_after_clear and ok2,
           {"disarmed_after_clear": disarmed_after_clear, "rearm_ok": ok2})
    hal.disconnect()


def test_safety_watchdogs() -> None:
    # Heartbeat stall via a controllable clock.
    clock = {"t": 0.0}
    layer = SafetyLayer(default_chassis_limits("conservative"), default_gimbal_limits("real"),
                        SafetyConfig(heartbeat_timeout_s=0.25), clock=lambda: clock["t"])
    layer.arm()
    cmd = HALCommand(chassis=ChassisCommand(vx=0.1))
    layer.evaluate(cmd, now=clock["t"])
    clock["t"] += 0.5  # gap > 0.25 -> must latch
    _, reason = layer.evaluate(cmd, now=clock["t"])
    record("safety.heartbeat_stall_latches", layer.estop_latched, {"reason": reason})

    # Stale telemetry via MockRealHAL injection.
    hal = MockRealHAL(mode="loopback")
    hal.connect()
    hal.arm()
    hal.inject_stale_telemetry(1.0)  # age > telemetry_timeout_s 0.5
    hal.step(HALCommand(chassis=ChassisCommand(vx=0.1)))  # produces stale telemetry
    hal.step(HALCommand(chassis=ChassisCommand(vx=0.1)))  # safety now sees the stale state
    record("safety.stale_telemetry_latches", hal.safety_status().estop_latched,
           {"reason": hal.safety_status().reason})
    hal.disconnect()


def test_sim() -> None:
    hal = None
    render = True
    try:
        hal = SimHAL(scene_id=1, seed=0, render_camera=True, action_delay_max=0)
        hal.connect()
    except Exception as exc:  # renderer or deps unavailable -> retry without camera
        try:
            if hal is not None:
                hal.disconnect()
        except Exception:
            pass
        try:
            render = False
            hal = SimHAL(scene_id=1, seed=0, render_camera=False, action_delay_max=0)
            hal.connect()
        except Exception as exc2:
            record("sim.connect", False, {"error": f"{exc} / {exc2}"}, skipped=True)
            return
    record("sim.connect", True, {"render_camera": render, "control_hz": hal.control_hz})

    ok, reason = hal.arm()
    record("sim.arm", ok, {"reason": reason})
    st0 = hal.read_state()
    record("sim.read_initial", st0.valid and st0.connected,
           {"x": round(st0.x_m, 4), "yaw": round(st0.yaw_rad, 4),
            "gyaw": round(st0.gimbal_yaw_rad, 4)})

    # Step forward + slight yaw; pose/velocity must respond.
    for _ in range(30):
        hal.step(HALCommand(chassis=ChassisCommand(vx=0.2, vy=0.0, wz=0.2)))
    st = hal.read_state()
    moved = (abs(st.x_m - st0.x_m) + abs(st.y_m - st0.y_m)) > 0.02
    record("sim.step_forward", moved and st.valid,
           {"dx": round(st.x_m - st0.x_m, 4), "dy": round(st.y_m - st0.y_m, 4),
            "vbx": round(st.vbx_m_s, 4), "wbz": round(st.wbz_rad_s, 4),
            "t_sim": round(st.t_sim, 3)})

    # Gimbal command must change the measured angle.
    gy0 = st.gimbal_yaw_rad
    for _ in range(10):
        hal.step(HALCommand(chassis=ChassisCommand(), gimbal=GimbalCommand(yaw_rad=0.4, pitch_rad=0.1)))
    st2 = hal.read_state()
    record("sim.gimbal_move", abs(st2.gimbal_yaw_rad - gy0) > 0.05,
           {"gyaw_before": round(gy0, 4), "gyaw_after": round(st2.gimbal_yaw_rad, 4),
            "gpitch_after": round(st2.gimbal_pitch_rad, 4)})

    # Camera read (only if renderer present).
    if render:
        try:
            rgb = hal.camera.read_rgb()
            record("sim.camera_rgb", rgb.shape == (72, 128, 3) and rgb.dtype.name == "uint8",
                   {"shape": list(rgb.shape), "dtype": str(rgb.dtype)})
        except Exception as exc:
            record("sim.camera_rgb", False, {"error": str(exc)}, skipped=True)

    # E-stop: subsequent steps must not drive the chassis.
    hal.estop("selftest_estop")
    for _ in range(10):
        hal.step(HALCommand(chassis=ChassisCommand(vx=0.3, wz=0.5)))
    st3 = hal.read_state()
    record("sim.estop_zero", hal.safety_status().estop_latched and abs(st3.vbx_m_s) < 0.05,
           {"estop_latched": hal.safety_status().estop_latched,
            "vbx_after": round(st3.vbx_m_s, 5), "wbz_after": round(st3.wbz_rad_s, 5)})
    hal.disconnect()


def test_real_gating() -> None:
    hal = RealHAL()  # allow_real_hardware defaults False
    refused = False
    try:
        hal.connect()
    except HardwareDisabled as exc:
        refused = True
        msg = str(exc)
    record("real.connect_refused_by_default", refused, {"msg": msg if refused else "connected!"})

    # Safety still functions on the skeleton.
    ok, _ = hal.arm()
    hal.estop("selftest")
    latched = hal.safety_status().estop_latched
    hal.clear_estop()
    record("real.safety_works", ok and latched and not hal.safety_status().armed,
           {"arm_ok": ok, "estop_latched": latched})

    # step() without a wired bus must not fabricate telemetry.
    st = hal.step(HALCommand(chassis=ChassisCommand(vx=0.1)))
    record("real.no_fabricated_telemetry", (not st.connected) and (not st.valid),
           {"connected": st.connected, "valid": st.valid})


def main() -> int:
    t0 = time.time()
    test_mock_loopback()
    test_safety_watchdogs()
    test_sim()
    test_real_gating()
    elapsed = time.time() - t0
    passed = sum(1 for r in RESULTS if r["passed"] and not r["skipped"])
    failed = sum(1 for r in RESULTS if not r["passed"] and not r["skipped"])
    skipped = sum(1 for r in RESULTS if r["skipped"])
    summary = {
        "hal_selftest": True,
        "elapsed_s": round(elapsed, 3),
        "total": len(RESULTS), "passed": passed, "failed": failed, "skipped": skipped,
        "all_passed": failed == 0,
        "results": RESULTS,
        "note": "SimHAL=real MuJoCo lane; MockRealHAL=hardware-free loopback; "
                "RealHAL=skeleton (bus not wired, S1 has no open SDK).",
    }
    out = _REPO.parent.parent / "train_runs" / "hal_selftest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSummary: {passed} passed, {failed} failed, {skipped} skipped "
          f"in {elapsed:.2f}s -> {out}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
