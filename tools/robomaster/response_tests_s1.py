"""Reproducible actuator / gimbal response tests for the S1 v2 model variant.

Runs natively with MuJoCo (no warp, no GPU) and saves step-response curves and
a metrics JSON under ``exports/robomaster_vision_4c_hard/response_tests/``.

Tests
-----
1. ``forward_step``   : chassis forward velocity command 0.50 m/s (world +X).
2. ``lateral_step``   : chassis lateral velocity command 0.40 m/s (world +Y).
3. ``yaw_step``       : chassis yaw velocity command 1.5 rad/s.
4. ``gimbal_yaw_step``: gimbal yaw position command +0.5 rad.
5. ``gimbal_pitch_step``: gimbal pitch position command +0.30 rad.

For each test we log the commanded signal and the measured joint velocity /
position over a fixed horizon, then report rise time, steady-state value,
overshoot and (for the gimbal) peak angular speed vs the official 540 deg/s
limit.  These are model-level placeholders pending on-ground system ID; see
``MODEL_FIDELITY.md``.

Usage:
    python tools/robomaster/response_tests_s1.py \
        --model assets/robomaster/robomaster_s1_v2.xml \
        --out "exports/robomaster_vision_4c_hard/response_tests"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

CONTROL_DT_S: float = 0.05
SIM_DT_S: float = 0.005
DECIMATION: int = 10
HORIZON_S: float = 3.0

GIMBAL_MAX_SPEED_RPS: float = math.radians(540.0)


def _joint_id(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise RuntimeError(f"joint {name!r} not found")
    return jid


def _act_id(model: mujoco.MjModel, name: str) -> int:
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid < 0:
        raise RuntimeError(f"actuator {name!r} not found")
    return aid


def _velocity_step(
    model: mujoco.MjModel,
    ctrl_act: str,
    dof_joint: str,
    command: float,
    horizon_s: float = HORIZON_S,
) -> dict:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    aid = _act_id(model, ctrl_act)
    jid = _joint_id(model, dof_joint)
    adr = model.jnt_dofadr[jid]

    steps = int(horizon_s / CONTROL_DT_S)
    t, v_ref, v_meas = [], [], []
    for step in range(steps):
        data.ctrl[aid] = command
        for _ in range(DECIMATION):
            mujoco.mj_step(model, data)
        t.append(step * CONTROL_DT_S)
        v_ref.append(command)
        v_meas.append(float(data.qvel[adr]))

    v_meas = np.array(v_meas)
    v_ref = np.array(v_ref)
    steady = float(np.median(v_meas[-20:]))
    overshoot = float((v_meas.max() - command) / abs(command)) if command != 0 else 0.0
    rise_idx = np.argmax(v_meas >= 0.9 * command) if command > 0 else None
    rise_time = float(t[rise_idx]) if rise_idx is not None else None
    return {
        "command": command,
        "steady_state": steady,
        "steady_ratio": steady / command if command != 0 else 0.0,
        "overshoot": overshoot,
        "rise_time_s": rise_time,
        "t": t,
        "v_ref": v_ref.tolist(),
        "v_meas": v_meas.tolist(),
    }


def _position_step(
    model: mujoco.MjModel,
    ctrl_act: str,
    dof_joint: str,
    command: float,
    horizon_s: float = HORIZON_S,
) -> dict:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    aid = _act_id(model, ctrl_act)
    jid = _joint_id(model, dof_joint)
    adr = model.jnt_qposadr[jid]

    steps = int(horizon_s / CONTROL_DT_S)
    t, p_ref, p_meas, w_meas = [], [], [], []
    for step in range(steps):
        data.ctrl[aid] = command
        for _ in range(DECIMATION):
            mujoco.mj_step(model, data)
        t.append(step * CONTROL_DT_S)
        p_ref.append(command)
        p_meas.append(float(data.qpos[adr]))
        w_meas.append(float(data.qvel[model.jnt_dofadr[jid]]))

    p_meas = np.array(p_meas)
    w_meas = np.array(w_meas)
    steady = float(np.median(p_meas[-20:]))
    overshoot = float((p_meas.max() - command) / abs(command)) if command != 0 else 0.0
    peak_speed = float(np.max(np.abs(w_meas)))
    return {
        "command": command,
        "steady_state": steady,
        "steady_error": steady - command,
        "overshoot": overshoot,
        "peak_speed_rps": peak_speed,
        "peak_speed_deg_s": math.degrees(peak_speed),
        "within_official_gimbal_limit": bool(peak_speed <= GIMBAL_MAX_SPEED_RPS),
        "t": t,
        "p_ref": p_ref,
        "p_meas": p_meas.tolist(),
        "w_meas": w_meas.tolist(),
    }


def run(model_path: Path, out_dir: Path) -> dict:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = SIM_DT_S
    mujoco.MjData(model)

    results: dict = {}
    results["forward_step"] = _velocity_step(model, "act_bx", "base_x", 0.50)
    results["lateral_step"] = _velocity_step(model, "act_by", "base_y", 0.40)
    results["yaw_step"] = _velocity_step(model, "act_byaw", "base_yaw", 1.5)
    results["gimbal_yaw_step"] = _position_step(model, "act_gyaw", "gimbal_yaw", 0.50)
    results["gimbal_pitch_step"] = _position_step(model, "act_gpitch", "gimbal_pitch", 0.30)

    # Model-level mass / geometry summary.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    summary = {
        "model_path": str(model_path),
        "total_mass_kg": float(model.body_subtreemass[base_id]),
        "nq": int(model.nq),
        "njnt": int(model.njnt),
        "joints": [model.joint(i).name for i in range(model.njnt)],
        "gimbal_official_max_speed_deg_s": 540.0,
    }
    results["summary"] = summary

    out_dir.mkdir(parents=True, exist_ok=True)

    # Metrics JSON (strip the long signal arrays for a compact summary).
    compact = {
        "summary": summary,
        "tests": {
            name: {
                k: v
                for k, v in res.items()
                if k not in {"t", "v_ref", "v_meas", "p_ref", "p_meas", "w_meas"}
            }
            for name, res in results.items()
            if name != "summary"
        },
    }
    (out_dir / "response_metrics.json").write_text(
        json.dumps(compact, indent=2), encoding="utf-8"
    )

    # Curves figure.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    vel_tests = ["forward_step", "lateral_step", "yaw_step"]
    for ax, name in zip(axes[0], vel_tests):
        r = results[name]
        ax.plot(r["t"], r["v_ref"], "k--", label="command")
        ax.plot(r["t"], r["v_meas"], "b-", label="measured")
        ax.set_title(name)
        ax.set_xlabel("t (s)")
        ax.legend(fontsize=7)
    pos_tests = ["gimbal_yaw_step", "gimbal_pitch_step"]
    for ax, name in zip(axes[1, :2], pos_tests):
        r = results[name]
        ax.plot(r["t"], r["p_ref"], "k--", label="command")
        ax.plot(r["t"], r["p_meas"], "r-", label="measured")
        ax.set_title(name)
        ax.set_xlabel("t (s)")
        ax.legend(fontsize=7)
    axes[1, 2].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "response_curves.png", dpi=130)
    plt.close(fig)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="S1 model actuator/gimbal response tests")
    parser.add_argument("--model", default="assets/robomaster/robomaster_s1_v2.xml")
    parser.add_argument("--out", default="exports/robomaster_vision_4c_hard/response_tests")
    args = parser.parse_args()

    results = run(Path(args.model), Path(args.out))
    print(json.dumps(results["summary"], indent=2))
    for name, res in results.items():
        if name == "summary":
            continue
        if "steady_state" in res:
            print(f"{name}: steady={res['steady_state']:.3f} overshoot={res['overshoot']:.3f}")
        if "peak_speed_rps" in res:
            print(f"{name}: peak_speed={math.degrees(res['peak_speed_rps']):.1f} deg/s")


if __name__ == "__main__":
    main()
