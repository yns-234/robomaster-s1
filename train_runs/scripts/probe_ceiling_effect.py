"""Measure what the real-backend wheel-speed ceiling fix actually changes.

Context (round 11): the real backend used an 18 rad/s wheel-speed ceiling that was copied
from the MuJoCo actuator, i.e. a SIM placeholder. On the official 0.050 m wheel that is
0.90 m/s, about a quarter of the published 3.5 m/s, and the round-11 replay showed 95.3%
of steps saturating with an achieved/commanded twist ratio of 0.853.

This script records the SAME command stream (ONNX student v9 in SimHAL, scene 5, seed
2026, no DR) and evaluates it against both ceilings and both wheel radii, so the effect of
the fix is measured, not assumed. It does not open a window and does not touch hardware.

    & .venv-sim/Scripts/python.exe train_runs/scripts/probe_ceiling_effect.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import probe_hal_onnx_loop as P  # noqa: E402  (sets up the repo import paths)

import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from deploy.s1_hal.mock_real_hal import _wheel_targets  # noqa: E402
from deploy.s1_hal.params import (  # noqa: E402
    REAL_WHEEL_RADIUS_M,
    REAL_WHEEL_SPEED_CEILING_RAD_S,
    SIM_WHEEL_RADIUS_M,
    SIM_WHEEL_SPEED_CEILING_RAD_S,
    default_chassis_limits,
)
from deploy.s1_hal.types import MotorLimits  # noqa: E402

OUT = Path(r"D:\robomaster project\train_runs\ceiling_fix_effect.json")


def study(cmds, radius: float, ceiling: float) -> dict:
    ml = MotorLimits(max_wheel_rad_s=ceiling, wheel_radius_m=radius)
    arm = ml.half_wheelbase_m + ml.half_track_m
    cl = default_chassis_limits("conservative")
    out: dict = {"wheel_radius_m": radius, "ceiling_rad_s": ceiling,
                 "ceiling_m_s": round(ceiling * radius, 3)}
    for key, clip in (("raw_demand", False), ("hal_clipped", True)):
        sat = 0
        ratios: list[float] = []
        for cmd in cmds:
            vx, vy, wz = cmd.chassis.vx, cmd.chassis.vy, cmd.chassis.wz
            if clip:
                vx = min(max(vx, cl.vx_min), cl.vx_max)
                vy = min(max(vy, -cl.vy_limit), cl.vy_limit)
                wz = min(max(wz, -cl.wz_limit), cl.wz_limit)
            w = _wheel_targets(vx, vy, wz, radius, arm, ceiling)
            if max(abs(v) for v in w) >= ceiling - 1e-6:
                sat += 1
            wf, wr, wf2, wr2 = w
            rvx = radius * (wf + wr + wf2 + wr2) / 4.0
            rvy = radius * (-wf + wr + wf2 - wr2) / 4.0
            rwz = radius * (-wf + wr - wf2 + wr2) / (4.0 * arm)
            ratios.append(float(math.hypot(rvx, rvy, rwz * arm)
                                / max(math.hypot(vx, vy, wz * arm), 1e-6)))
        out[key] = {
            "saturated_steps": sat,
            "saturated_frac": round(sat / max(len(cmds), 1), 4),
            "twist_realized_over_commanded": P._stats(ratios),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=5)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    e_ckpt = torch.load(P.DEFAULT_ENCODER, map_location="cpu", weights_only=False)
    encoder = P.AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).eval()
    encoder.load_state_dict(e_ckpt["state_dict"])
    s_ckpt = torch.load(P.DEFAULT_STUDENT, map_location="cpu", weights_only=False)
    student = P.PhysVisionStudent(
        int(s_ckpt["proto_dim"]), int(s_ckpt["proprio_dim"]), int(s_ckpt["act_dim"])
    ).eval()
    student.load_state_dict(s_ckpt["state_dict"])
    sess = ort.InferenceSession(str(P.DEFAULT_ONNX), providers=["CPUExecutionProvider"])

    run = P.run_scene(args.scene, args.steps, args.seed, P.DEFAULT_ONNX, student, encoder,
                      sess, False, "onnx")
    cmds = run.pop("_cmds")
    print(f"[ceiling] scene {args.scene}: {len(cmds)} commands recorded, "
          f"progress={run['progress_m']} m, comp_err_mean={run['comp_err_deg'].get('mean')} deg")

    results = {
        "real_official_radius__old_ceiling_18": study(cmds, REAL_WHEEL_RADIUS_M, 18.0),
        "real_official_radius__new_ceiling_spec": study(
            cmds, REAL_WHEEL_RADIUS_M, REAL_WHEEL_SPEED_CEILING_RAD_S),
        "sim_cad_radius__sim_ceiling_18": study(cmds, SIM_WHEEL_RADIUS_M, 18.0),
        "sim_cad_radius__new_ceiling_spec": study(
            cmds, SIM_WHEEL_RADIUS_M, REAL_WHEEL_SPEED_CEILING_RAD_S),
    }
    report = {
        "generated_by": "probe_ceiling_effect.py",
        "scene": args.scene,
        "steps": args.steps,
        "seed": args.seed,
        "sim_ceiling_rad_s": SIM_WHEEL_SPEED_CEILING_RAD_S,
        "real_ceiling_rad_s": REAL_WHEEL_SPEED_CEILING_RAD_S,
        "real_ceiling_confirmed_on_bench": False,
        "note": "the new real ceiling is derived from the official 3.5 m/s spec, not measured",
        "run": run,
        "studies": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, r in results.items():
        print(f"  {name}: r={r['wheel_radius_m']} ceil={r['ceiling_rad_s']} rad/s "
              f"({r['ceiling_m_s']} m/s) raw_sat={r['raw_demand']['saturated_frac']} "
              f"clip_sat={r['hal_clipped']['saturated_frac']} "
              f"ratio_raw={r['raw_demand']['twist_realized_over_commanded'].get('mean')}")
    print(f"[ceiling] wrote {args.out}")


if __name__ == "__main__":
    main()
