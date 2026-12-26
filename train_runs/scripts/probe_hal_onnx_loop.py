"""Probe: v9 vision student (ONNX) driven through the HAL contract.

Chain under test
-----------------
    HALState.rgb + HALState IMU/gimbal
        -> student inputs (img 1x3x72x128, proto 1x32, proprio 1x12)
        -> ONNX action 1x5 (normalized, lane convention)
        -> HALCommand (physical units, canonical frame)
        -> SimHAL (real-physics MuJoCo lane) -> HALState

Then the recorded command stream is replayed through MockRealHAL, the
hardware-free bench stand-in, to check command tracking and the DJI
gimbal sign convention at the real-robot boundary.

What this pins down (a deployment path fails silently, so each check is loud):
  * ONNX vs torch action parity, measured inside the closed loop.
  * proprio assembled from HALState vs the lane's own proprio_obs().
  * HAL round trip: policy action -> physical command -> lane action.
  * closed-loop metrics comparable with the v9 baseline (progress, comp_err).
  * MockRealHAL tracking error and the DJI pitch sign round trip.

Usage:
  python probe_hal_onnx_loop.py --scenes 5 7 --steps 300 --seed 2026
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

try:
    from _paths import EXPORTS, REPO, TRAIN_RUNS
except ImportError:  # imported as a module from another script's sys.path entry
    from train_runs.scripts._paths import EXPORTS, REPO, TRAIN_RUNS
WT_PHYS = REPO / "tools" / "robomaster" / "world_track_phys"
WT_DIR = REPO / "tools" / "robomaster" / "world_track"
for _p in (str(WT_PHYS), str(REPO), str(WT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phys_rl_env as E  # noqa: E402
from camera_model import CameraConfig  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from phys_models import PhysVisionStudent  # noqa: E402
from wt_encoder import AppearanceEncoder, crop_resize  # noqa: E402

from deploy.s1_hal.mock_real_hal import MockRealHAL  # noqa: E402
from deploy.s1_hal.sim_hal import SimHAL  # noqa: E402
from deploy.s1_hal.types import (  # noqa: E402
    ChassisCommand,
    GimbalCommand,
    HALCommand,
    MotorLimits,
)

DEFAULT_ONNX = EXPORTS / "robomaster_world_track_phys" / "student_v9" / "actor.onnx"
DEFAULT_STUDENT = TRAIN_RUNS / "student_v9_latency" / "student_best.pt"
DEFAULT_ENCODER = EXPORTS / "robomaster_world_track" / "appearance_encoder" / "encoder.pt"
OUT_JSON = TRAIN_RUNS / "hal_onnx_loop_report.json"
OUT_PNG = TRAIN_RUNS / "preview" / "hal_onnx_loop.png"


# ── conversions between the lane convention and the HAL contract ──────────────────
def proprio_from_state(st, prev_act: np.ndarray) -> np.ndarray:
    """Assemble the student's 12-dim proprio from a HALState (no privileged access)."""
    half = max(0.5 * (E.GPITCH_MAX - E.GPITCH_MIN), 1e-3)
    return np.array(
        [
            st.gimbal_yaw_rad / E.GYAW_LIM,
            (st.gimbal_pitch_rad - 0.5 * (E.GPITCH_MIN + E.GPITCH_MAX)) / half,
            st.gimbal_yaw_rate_rad_s / 3.0,
            st.gimbal_pitch_rate_rad_s / 3.0,
            st.gyro_rad_s[0] / 2.0,
            st.gyro_rad_s[1] / 2.0,
            st.gyro_rad_s[2] / 2.0,
            st.roll_rad / 0.5,
            st.pitch_rad / 0.5,
            prev_act[0],
            prev_act[1],
            prev_act[2],
        ],
        dtype=np.float32,
    )


def action_to_command(a: np.ndarray) -> HALCommand:
    """Normalized lane action -> physical HAL command (canonical frame, pitch DOWN +)."""
    a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
    vx = a[0] * E.VX_MAX if a[0] >= 0.0 else a[0] * abs(E.VX_MIN)
    vy = a[1] * E.VY_LIM
    wz = a[2] * E.WZ_LIM
    gyaw = a[3] * E.GYAW_LIM
    gpitch = E.GPITCH_MIN + 0.5 * (a[4] + 1.0) * (E.GPITCH_MAX - E.GPITCH_MIN)
    return HALCommand(
        chassis=ChassisCommand(vx=float(vx), vy=float(vy), wz=float(wz)),
        gimbal=GimbalCommand(yaw_rad=float(gyaw), pitch_rad=float(gpitch)),
        source="policy",
    )


def enroll_proto(rgb: np.ndarray, encoder: AppearanceEncoder) -> np.ndarray:
    """Mirror train_phys_rl._enroll_proto: centred crop -> appearance embedding."""
    crop = crop_resize(rgb, E.CAM_W * 0.5, E.CAM_H * 0.5, 24.0)
    x = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0).to(dtype=torch.float32) / 255.0
    with torch.no_grad():
        emb = encoder(x)[0].numpy()
    return emb.astype(np.float32)


def _stats(arr: list[float]) -> dict:
    if not arr:
        return {}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(a.max()), 4),
    }


# ── part A: ONNX student in the SimHAL closed loop ─────────────────────────────────
def run_scene(
    scene_id: int,
    steps: int,
    seed: int,
    onnx_path: Path,
    student: PhysVisionStudent,
    encoder: AppearanceEncoder,
    sess: ort.InferenceSession,
    dr: bool,
    backend: str,
) -> dict:
    hal = SimHAL(
        scene_id=scene_id,
        seed=seed,
        render_camera=True,
        action_delay_max=0,
        motor=MotorConfig(enable=True) if dr else None,
        camera=CameraConfig(enable=True) if dr else None,
    )
    hal.connect()
    hal.arm()

    lane = hal._lane
    captured: dict = {}
    orig_step = lane.step

    def step_capture(action):
        out = orig_step(action)
        captured["info"] = out[3]
        captured["lane_action"] = np.asarray(action, dtype=np.float32).copy()
        return out

    lane.step = step_capture

    st0 = hal.read_state()
    proto = enroll_proto(st0.rgb, encoder)

    prev_act = np.zeros(3, dtype=np.float32)
    cmds: list[HALCommand] = []
    comp_errs: list[float] = []
    path_len = 0.0
    vel_err: list[float] = []
    wz_err: list[float] = []
    yaw_err: list[float] = []
    pitch_err: list[float] = []
    parity: list[float] = []
    roundtrip: list[float] = []
    roundtrip_comp = np.zeros(5, dtype=np.float64)
    gimbal_step_dev: list[float] = []
    prop_err = np.zeros(12, dtype=np.float64)
    last_xy = (st0.x_m, st0.y_m)
    wall_hits = 0
    tips = 0
    t0 = time.time()

    for _ in range(steps):
        st = hal.read_state()
        img = st.rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        proprio = proprio_from_state(st, prev_act)
        with torch.no_grad():
            a_torch = student(
                torch.from_numpy(img),
                torch.from_numpy(proto[None]),
                torch.from_numpy(proprio[None]),
            )[0].numpy()
        a_onnx = sess.run(
            ["action"],
            {
                "img": img,
                "proto": proto[None].astype(np.float32),
                "proprio": proprio[None].astype(np.float32),
            },
        )[0][0]
        parity.append(float(np.max(np.abs(a_onnx - a_torch))))
        a = a_onnx if backend == "onnx" else a_torch

        # Proprio fidelity is a pre-step comparison: the lane advances one control
        # tick inside hal.step(), so a post-step proprio_obs() differs by design.
        prop_err = np.maximum(prop_err, np.abs(lane.proprio_obs() - proprio))

        cmd = action_to_command(a)
        cmds.append(cmd)
        st2 = hal.step(cmd)
        prev_act = np.asarray(a[:3], dtype=np.float32).copy()

        info = captured.get("info", {})
        comp_errs.append(float(info.get("comp_err_deg", float("nan"))))
        wall_hits += int(bool(info.get("hit_wall", False)))
        tips += int(bool(info.get("tipped", False)))

        lane_act = captured.get("lane_action")
        if lane_act is not None:
            diff = np.abs(lane_act - np.asarray(a, dtype=np.float32))
            roundtrip.append(float(diff.max()))
            roundtrip_comp = np.maximum(roundtrip_comp, diff)
            gimbal_step_dev.append(
                float(
                    max(
                        math.degrees(abs(float(lane_act[3]) * E.GYAW_LIM - cmd.gimbal.yaw_rad)),
                        math.degrees(
                            abs(
                                E.GPITCH_MIN
                                + 0.5 * (float(lane_act[4]) + 1.0) * (E.GPITCH_MAX - E.GPITCH_MIN)
                                - cmd.gimbal.pitch_rad
                            )
                        ),
                    )
                )
            )

        vel_err.append(float(math.hypot(st2.vbx_m_s - cmd.chassis.vx, st2.vby_m_s - cmd.chassis.vy)))
        wz_err.append(abs(float(st2.wbz_rad_s) - cmd.chassis.wz))
        yaw_err.append(abs(float(st2.gimbal_yaw_rad) - cmd.gimbal.yaw_rad))
        pitch_err.append(abs(float(st2.gimbal_pitch_rad) - cmd.gimbal.pitch_rad))
        path_len += float(math.hypot(st2.x_m - last_xy[0], st2.y_m - last_xy[1]))
        last_xy = (st2.x_m, st2.y_m)

    info = captured.get("info", {})
    prog = float(info.get("progress_m", float("nan")))
    hal.disconnect()
    return {
        "scene_id": scene_id,
        "backend": backend,
        "dr": dr,
        "steps": steps,
        "seed": seed,
        "progress_m": round(prog, 3),
        "path_len_m": round(path_len, 3),
        "comp_err_deg": _stats(comp_errs),
        "vel_err_m_s": _stats(vel_err),
        "wz_err_rad_s": _stats(wz_err),
        "gimbal_yaw_err_deg": _stats([math.degrees(v) for v in yaw_err]),
        "gimbal_pitch_err_deg": _stats([math.degrees(v) for v in pitch_err]),
        "onnx_torch_parity_max": round(float(max(parity)), 8),
        "hal_roundtrip_max": round(float(max(roundtrip)), 6),
        "hal_roundtrip_per_component_max": [round(float(v), 6) for v in roundtrip_comp],
        "chassis_roundtrip_max": round(float(roundtrip_comp[:3].max()), 6),
        "gimbal_step_limit_dev_deg": _stats(gimbal_step_dev),
        "proprio_assembly_max_abs_diff": [round(float(v), 5) for v in prop_err],
        "wall_hits": wall_hits,
        "tips": tips,
        "seconds": round(time.time() - t0, 1),
        "_cmds": cmds,
    }


# ── part B: replay the same command stream through MockRealHAL ────────────────────
def mock_replay(cmds: list[HALCommand], dji_sign: bool, latency_s: float = 0.0) -> dict:
    mock = MockRealHAL(
        mode="loopback",
        dji_sign_convention=dji_sign,
        telemetry_latency_s=latency_s,
    )
    mock.connect()
    mock.arm()
    ml = mock.motor.limits
    r = ml.wheel_radius_m
    arm = ml.half_wheelbase_m + ml.half_track_m
    vel_err: list[float] = []
    yaw_err: list[float] = []
    pitch_err: list[float] = []
    wheel_recon: list[float] = []
    wheel_recon_vs_cmd: list[float] = []
    wheel_recon_unsat: list[float] = []
    sat_steps = 0
    for cmd in cmds:
        st = mock.step(cmd)
        vel_err.append(float(math.hypot(st.vbx_m_s - cmd.chassis.vx, st.vby_m_s - cmd.chassis.vy)))
        yaw_err.append(abs(float(st.gimbal_yaw_rad) - cmd.gimbal.yaw_rad))
        pitch_err.append(abs(float(st.gimbal_pitch_rad) - cmd.gimbal.pitch_rad))
        # What a consumer of wheel telemetry reconstructs from the reported wheel
        # speeds. This is where the wheel radius turns into a speed factor: the
        # reported speeds are the ones the controller asked for, so multiplying them
        # by the wrong radius reconstructs the wrong velocity.
        wf, wr, wf2, wr2 = st.wheel_rad_s
        vx = r * (wf + wr + wf2 + wr2) / 4.0
        vy = r * (-wf + wr + wf2 - wr2) / 4.0
        wz = r * (-wf + wr - wf2 + wr2) / (4.0 * arm)
        # Two comparisons, because they answer different questions. Against the
        # state's own reported twist the residual is the radius contract (the wheel
        # speeds and the velocity must agree on one radius). Against the raw
        # command it also carries the servo lag, so it is a tracking number, not a
        # radius number.
        resid = float(
            max(abs(vx - st.vbx_m_s), abs(vy - st.vby_m_s), abs(wz - st.wbz_rad_s))
        )
        wheel_recon.append(resid)
        saturated = max(abs(v) for v in st.wheel_rad_s) >= ml.max_wheel_rad_s - 1e-6
        if saturated:
            sat_steps += 1
        else:
            wheel_recon_unsat.append(resid)
        wheel_recon_vs_cmd.append(
            float(
                max(
                    abs(vx - cmd.chassis.vx),
                    abs(vy - cmd.chassis.vy),
                    abs(wz - cmd.chassis.wz),
                )
            )
        )
    last = mock.read_state()
    return {
        "dji_sign_convention": dji_sign,
        "telemetry_latency_s": latency_s,
        "n_cmds": len(cmds),
        "vel_err_m_s": _stats(vel_err),
        "gimbal_yaw_err_deg": _stats([math.degrees(v) for v in yaw_err]),
        "gimbal_pitch_err_deg": _stats([math.degrees(v) for v in pitch_err]),
        "wheel_radius_m": r,
        "wheel_speed_reconstruction_err": _stats(wheel_recon),
        "wheel_speed_reconstruction_vs_command_err": _stats(wheel_recon_vs_cmd),
        "wheel_saturated_steps": sat_steps,
        "wheel_reconstruction_err_unsaturated_only": _stats(wheel_recon_unsat),
        "final_state": {
            "x_m": round(last.x_m, 3),
            "y_m": round(last.y_m, 3),
            "vbx_m_s": round(last.vbx_m_s, 4),
            "gimbal_yaw_rad": round(last.gimbal_yaw_rad, 4),
            "gimbal_pitch_rad": round(last.gimbal_pitch_rad, 4),
            "age_s": round(last.age_s, 3),
            "valid": bool(last.valid),
        },
    }


def dji_sign_roundtrip(cmds: list[HALCommand]) -> dict:
    """canonical -> DJI (pitch UP +) -> canonical, using the HAL boundary helper."""
    try:
        from deploy.s1_hal.first_drive import dji_up_positive_to_canonical
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}
    worst = 0.0
    for cmd in cmds:
        canon = math.degrees(cmd.gimbal.pitch_rad)
        dji = -canon  # DJI reports pitch UP positive
        back = dji_up_positive_to_canonical(dji)
        worst = max(worst, abs(back - canon))
    return {"available": True, "max_roundtrip_error_deg": round(worst, 9)}


def wheel_saturation_study(cmds: list[HALCommand]) -> dict:
    """What the wheel-radius choice costs at the wheel-speed limit.

    The motor envelope is a limit on wheel SPEED, so a smaller wheel needs a higher
    speed for the same twist. The official 100 mm wheel is 15% smaller in radius than
    the CAD wheel the MuJoCo model is built from, so it needs 15% more wheel speed --
    and the limit is a hard one. This walks the recorded command stream through the
    inverse kinematics at both radii and reports how much of the commanded twist
    survives the speed limit.
    """
    from deploy.s1_hal.mock_real_hal import _wheel_targets
    from deploy.s1_hal.params import (
        REAL_WHEEL_RADIUS_M,
        SIM_WHEEL_RADIUS_M,
        default_chassis_limits,
    )

    ml = MotorLimits()
    arm = ml.half_wheelbase_m + ml.half_track_m
    cl = default_chassis_limits("conservative")
    out: dict[str, dict] = {}
    for name, r in (
        ("real_official_0.050", REAL_WHEEL_RADIUS_M),
        ("sim_cad_0.05754", SIM_WHEEL_RADIUS_M),
    ):
        sat = 0
        sat_clipped = 0
        realized: list[float] = []
        realized_clipped: list[float] = []
        for cmd in cmds:
            vx, vy, wz = cmd.chassis.vx, cmd.chassis.vy, cmd.chassis.wz
            # The HAL safety layer clips the chassis twist before the wheels ever see
            # it, so the robot is asked for less than the policy demands. Both are
            # reported: the demand is what the policy wants, the clipped one is what
            # the robot is actually asked to do.
            cvx = min(max(vx, cl.vx_min), cl.vx_max)
            cvy = min(max(vy, -cl.vy_limit), cl.vy_limit)
            cwz = min(max(wz, -cl.wz_limit), cl.wz_limit)
            for twist, sat_counter, ratio_list in (
                ((vx, vy, wz), "raw", realized),
                ((cvx, cvy, cwz), "clip", realized_clipped),
            ):
                tvx, tvy, twz = twist
                w = _wheel_targets(tvx, tvy, twz, r, arm, ml.max_wheel_rad_s)
                if max(abs(v) for v in w) >= ml.max_wheel_rad_s - 1e-6:
                    if sat_counter == "raw":
                        sat += 1
                    else:
                        sat_clipped += 1
                # What the robot would do with the (possibly clipped) wheel speeds.
                wf, wr, wf2, wr2 = w
                rvx = r * (wf + wr + wf2 + wr2) / 4.0
                rvy = r * (-wf + wr + wf2 - wr2) / 4.0
                rwz = r * (-wf + wr - wf2 + wr2) / (4.0 * arm)
                ratio_list.append(
                    float(
                        math.hypot(rvx, rvy, rwz * arm)
                        / max(math.hypot(tvx, tvy, twz * arm), 1e-6)
                    )
                )
        out[name] = {
            "wheel_radius_m": r,
            "raw_demand": {
                "saturated_steps": sat,
                "saturated_frac": round(sat / max(len(cmds), 1), 4),
                "twist_realized_over_commanded": _stats(realized),
            },
            "hal_clipped": {
                "saturated_steps": sat_clipped,
                "saturated_frac": round(sat_clipped / max(len(cmds), 1), 4),
                "twist_realized_over_commanded": _stats(realized_clipped),
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, nargs="+", default=[5, 7])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--student", type=Path, default=DEFAULT_STUDENT)
    ap.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    ap.add_argument("--dr", action="store_true", help="enable motor/camera domain randomisation")
    ap.add_argument(
        "--backend",
        choices=["onnx", "torch", "both"],
        default="onnx",
        help="which policy drives the loop (both = closed-loop parity against the torch student)",
    )
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    e_ckpt = torch.load(args.encoder, map_location="cpu", weights_only=False)
    encoder = AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).eval()
    encoder.load_state_dict(e_ckpt["state_dict"])

    s_ckpt = torch.load(args.student, map_location="cpu", weights_only=False)
    student = PhysVisionStudent(
        int(s_ckpt["proto_dim"]), int(s_ckpt["proprio_dim"]), int(s_ckpt["act_dim"])
    ).eval()
    student.load_state_dict(s_ckpt["state_dict"])
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

    report = {
        "generated_by": "probe_hal_onnx_loop.py",
        "onnx": str(args.onnx),
        "student_ckpt": str(args.student),
        "encoder_ckpt": str(args.encoder),
        "scenes": args.scenes,
        "steps": args.steps,
        "seed": args.seed,
        "dr": args.dr,
        "runs": [],
    }

    backends = ["onnx", "torch"] if args.backend == "both" else [args.backend]
    recorded_cmds: list[HALCommand] = []
    for backend in backends:
        for scene_id in args.scenes:
            run = run_scene(
                scene_id,
                args.steps,
                args.seed,
                args.onnx,
                student,
                encoder,
                sess,
                args.dr,
                backend,
            )
            cmds = run.pop("_cmds")
            if backend == "onnx" and scene_id == args.scenes[0]:
                recorded_cmds = cmds
            run["backend"] = backend
            report["runs"].append(run)
            print(
                f"[{backend} scene {scene_id}] progress={run['progress_m']} m  "
                f"path={run['path_len_m']} m  "
                f"comp_err_mean={run['comp_err_deg'].get('mean')} deg  "
                f"parity={run['onnx_torch_parity_max']}  "
                f"roundtrip={run['hal_roundtrip_max']}  "
                f"gimbal_dev_deg={run['gimbal_step_limit_dev_deg'].get('mean')}"
            )

    report["mock_replay_canonical"] = mock_replay(recorded_cmds, dji_sign=False)
    report["mock_replay_dji_sign"] = mock_replay(recorded_cmds, dji_sign=True)
    report["mock_replay_stale_telemetry"] = mock_replay(recorded_cmds, dji_sign=False, latency_s=0.75)
    report["dji_sign_roundtrip"] = dji_sign_roundtrip(recorded_cmds)
    report["wheel_saturation_study"] = wheel_saturation_study(recorded_cmds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[probe] wrote {args.out}")


if __name__ == "__main__":
    main()
