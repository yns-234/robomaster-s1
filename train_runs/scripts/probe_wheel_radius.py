#!/usr/bin/env python
"""Wheel-radius BELIEF sensitivity probe for the S1 closed-loop vision student.

The S1 controller derives wheel speeds from a body-velocity command with
    w = v_cmd / r_belief                (tasks/robomaster/common/mecanum_physics.py)
while the simulator's physical wheel is the MuJoCo collision cylinder
    <geom name="wheel_fl_col" type="cylinder" size="0.057543 0.019310" .../>
    (assets/robomaster/robomaster_s1_v5_phys.xml)
so the belief r_belief is a first-class control parameter.  The DJI official S1
mecanum wheel radius is 0.050 m (deploy/s1_hal/params.py, REAL_PARAM_ROWS row
"Wheel radius", provenance "official"), i.e. 13.1% smaller than the CAD value
0.05754 m the controller believes in.

Three blocks, all measurement only -- nothing inside the repository is touched:

  part1   Pure kinematics.  For each belief radius the wheel targets come from the
          repo's own `mecanum_wheel_targets`; the realized body velocity is the
          exact inverse of that map for a physical wheel of radius r_p, i.e.
              vx = r_p/4 * (w_fl + w_fr + w_rl + w_rr)
              vy = r_p/4 * (-w_fl + w_fr + w_rl - w_rr)
              wz = r_p/(4*arm) * (-w_fl + w_fr - w_rl + w_rr)
          The predicted realized/commanded ratio is r_p / r_belief on every axis.

  part1b  Authority check against the simulator.  `MecanumMuJoCoDriver.apply()`
          is the authority on how wheel targets become traction: it applies a
          per-wheel roller force whose target speed is
          `w_used * params.wheel_radius_m / sqrt(2)` (the BELIEF again) on top of
          the physical wheel-ground contact.  This block drives the real robot
          model (same XML, same driver) on a flat floor with constant commands
          and measures the steady-state realized body velocity, so the table says
          which of the two paths (roller force vs. physical rolling) dominates.

  part2   Closed loop.  The v9 student is evaluated exactly like
          `train_runs/scripts/eval_sweep_v2.py` (same scenes, envs, steps, seed,
          DR flags and metric set) while the driver's belief radius is mutated
          per lane.  The belief is changed ONLY by assigning
              lane.driver.params.wheel_radius_m = r_belief
          after the lane has been constructed; `MecanumMuJoCoDriver.__init__`
          stores its own `MecanumParams` instance in `self.params`, so the
          assignment touches nothing but the belief of that lane.

Usage:
    python probe_wheel_radius.py part1 --out <json>
    python probe_wheel_radius.py part2 --radii 0.050 --out <json>
    python probe_wheel_radius.py merge --out <json> --png <png>
"""
from __future__ import annotations

import argparse
import glob as _glob_mod
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

TRAIN_RUNS = Path(r"D:\robomaster project\train_runs")
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT_PHYS = REPO / "tools" / "robomaster" / "world_track_phys"
WT_DIR = REPO / "tools" / "robomaster" / "world_track"
SCRIPTS = TRAIN_RUNS / "scripts"
for _p in (str(WT_PHYS), str(REPO), str(WT_DIR), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# The v9 baseline (train_runs/fov_v9_real_long300_report.json) was produced with
# the real-camera field of view; mirror it so the numbers are comparable.
FOVY_OVERRIDE = os.environ.get("ROBOMASTER_FOVY_OVERRIDE", "80.6")
os.environ["ROBOMASTER_FOVY_OVERRIDE"] = FOVY_OVERRIDE

import mujoco  # noqa: E402

from tasks.robomaster.common.mecanum_physics import (  # noqa: E402
    MecanumMuJoCoDriver,
    MecanumParams,
    mecanum_wheel_targets,
)

# --------------------------------------------------------------------------- constants
R_PHYS = 0.057543          # simulator wheel collision cylinder radius (robomaster_s1_v5_phys.xml)
R_NOMINAL = 0.05754        # CAD-derived belief the controller ships with
R_OFFICIAL = 0.050         # DJI official S1 mecanum wheel radius (100 mm)
BELIEFS = (0.050, 0.05754, 0.065, 0.0435, 0.0715)
S1_V5_XML = REPO / "assets" / "robomaster" / "robomaster_s1_v5_phys.xml"

SIM_DT = 0.002
CONTROL_DT = 0.05
DECIMATION = 25

# (vx, vy, wz) command set: no wheel target exceeds the +/-18 rad/s limit even
# at the smallest belief radius, so the ideal-roller ratios are not distorted by
# the wheel-speed clip in `mecanum_wheel_targets`.
COMMANDS = (
    (0.40, 0.00, 0.00),
    (0.50, 0.00, 0.00),
    (0.00, 0.30, 0.00),
    (0.00, 0.00, 0.80),
    (0.35, 0.25, 0.40),
    (0.20, 0.20, 0.60),
)

METRIC_KEYS = (
    "progress_mean_m", "progress_min_m", "err_mean_deg", "err_median_deg",
    "err_p95_deg", "worst_env_err_deg", "wall_hit_steps", "tip_events",
)


# --------------------------------------------------------------------------- PART 1
def ideal_roller_forward(w, r_p: float, arm: float):
    """Forward kinematics of the repo's own inverse map for a physical wheel r_p.

    `mecanum_wheel_targets` is the exact inverse of this map (up to the
    +/-max_wheel_rad_s clip), so with r_p == r_belief the realized velocity
    equals the commanded one.
    """
    w_fl, w_fr, w_rl, w_rr = w
    vx = r_p * (w_fl + w_fr + w_rl + w_rr) / 4.0
    vy = r_p * (-w_fl + w_fr + w_rl - w_rr) / 4.0
    wz = r_p * (-w_fl + w_fr - w_rl + w_rr) / (4.0 * arm)
    return vx, vy, wz


def _ratio(real, cmd):
    if abs(cmd) < 1e-9:
        return None
    return real / cmd


def part1_kinematics() -> dict:
    """Ideal-roller ratio table (pure algebra, no simulator)."""
    rows = []
    for r_belief in BELIEFS:
        params = MecanumParams(wheel_radius_m=r_belief)
        arm = params.half_wheelbase_m + params.half_track_m
        for ci, (vx, vy, wz) in enumerate(COMMANDS):
            w = mecanum_wheel_targets(vx, vy, wz, params)
            # Unclipped targets, to flag where the +/-18 rad/s limit bites.
            w_raw = (
                (vx - vy - arm * wz) / r_belief,
                (vx + vy + arm * wz) / r_belief,
                (vx + vy - arm * wz) / r_belief,
                (vx - vy + arm * wz) / r_belief,
            )
            clipped = any(abs(a - b) > 1e-9 for a, b in zip(w_raw, w, strict=True))
            rvx, rvy, rwz = ideal_roller_forward(w, R_PHYS, arm)
            rows.append({
                "r_belief_m": r_belief,
                "cmd_id": ci,
                "cmd_vx": vx, "cmd_vy": vy, "cmd_wz": wz,
                "wheel_targets_rad_s": [round(x, 4) for x in w],
                "wheel_targets_clipped": bool(clipped),
                "realized_vx_mps": round(rvx, 6),
                "realized_vy_mps": round(rvy, 6),
                "realized_wz_rps": round(rwz, 6),
                "ratio_vx": round(rvx / vx, 6) if abs(vx) > 1e-9 else None,
                "ratio_vy": round(rvy / vy, 6) if abs(vy) > 1e-9 else None,
                "ratio_wz": round(rwz / wz, 6) if abs(wz) > 1e-9 else None,
            })
    # Self-consistency: at r_belief == r_phys the ideal map is the exact inverse.
    check_params = MecanumParams(wheel_radius_m=R_PHYS)
    arm = check_params.half_wheelbase_m + check_params.half_track_m
    inv_err = 0.0
    for (vx, vy, wz) in COMMANDS:
        w = mecanum_wheel_targets(vx, vy, wz, check_params)
        rvx, rvy, rwz = ideal_roller_forward(w, R_PHYS, arm)
        inv_err = max(inv_err, abs(rvx - vx), abs(rvy - vy), abs(rwz - wz))
    per_belief = {
        f"{r:.5f}": {
            "predicted_ratio_rp_over_rb": round(R_PHYS / r, 6),
            "pct_vs_official_0.050": round((r / R_OFFICIAL - 1.0) * 100.0, 2),
            "pct_vs_cad_nominal_0.05754": round((r / R_NOMINAL - 1.0) * 100.0, 2),
        }
        for r in BELIEFS
    }
    return {
        "physical_wheel_radius_m": R_PHYS,
        "cad_nominal_belief_m": R_NOMINAL,
        "official_belief_m": R_OFFICIAL,
        "commands": [{"cmd_id": i, "vx": c[0], "vy": c[1], "wz": c[2]}
                     for i, c in enumerate(COMMANDS)],
        "ideal_roller_rows": rows,
        "per_belief_prediction": per_belief,
        "inverse_map_selfcheck_max_err": float(inv_err),
        "inverse_map_selfcheck_note": (
            "max |realized - commanded| over the command set with r_belief == r_phys; "
            "0 confirms the forward map is the exact inverse of mecanum_wheel_targets"
        ),
    }


# --------------------------------------------------------------------------- PART 1b
FLAT_WORLD_XML = """
<mujoco model="wheel_radius_flat_probe">
  <compiler angle="radian"/>
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 8" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="25 25 0.1" contype="1" conaffinity="1"
          friction="1.0 0.005 0.0001" rgba="0.22 0.25 0.29 1"/>
  </worldbody>
</mujoco>
"""


def build_flat_robot():
    """The real S1 v5 robot XML on a flat floor, driven by the repo's driver."""
    spec = mujoco.MjSpec.from_string(FLAT_WORLD_XML.format(dt=SIM_DT))
    tpl = mujoco.MjSpec.from_file(str(S1_V5_XML))
    frame = spec.worldbody.add_frame()
    frame.pos = [0.0, 0.0, 0.0]
    spec.attach(tpl, prefix="", frame=frame)
    model = spec.compile()
    data = mujoco.MjData(model)
    driver = MecanumMuJoCoDriver(model, prefix="", params=MecanumParams())
    root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = int(model.jnt_qposadr[root_jid])
    wheel_dofs = []
    for name in ("wheel_fl_joint", "wheel_fr_joint", "wheel_rl_joint", "wheel_rr_joint"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        wheel_dofs.append(int(model.jnt_dofadr[jid]))
    return model, data, driver, qadr, wheel_dofs


def open_loop_flat(driver, data, qadr, wheel_dofs, r_belief, cmd,
                   warmup=50, measure=40, use_motor=False):
    """Drive a constant command and measure the steady-state realized velocity."""
    from motor_model import MotorConfig, MotorModel

    driver.params.wheel_radius_m = r_belief
    if use_motor:
        driver.motor_model = MotorModel(MotorConfig(enable=True), seed=0)
    else:
        driver.motor_model = None

    mujoco.mj_resetData(driver.model, data)
    data.qpos[qadr + 0] = 0.0
    data.qpos[qadr + 1] = 0.0
    data.qpos[qadr + 2] = 0.0731
    data.qpos[qadr + 3] = 1.0
    data.qpos[qadr + 4] = 0.0
    data.qpos[qadr + 5] = 0.0
    data.qpos[qadr + 6] = 0.0
    mujoco.mj_forward(driver.model, data)

    vx, vy, wz = cmd
    acc = []
    wheel_acc = []
    mu_seen = []
    fn_seen = []
    for step in range(warmup + measure):
        for _ in range(DECIMATION):
            info = driver.apply(data, vx, vy, wz)
            mujoco.mj_step(driver.model, data)
        if step >= warmup:
            st = driver.body_state(data)
            acc.append((st["vbx"], st["vby"], st["wbz"]))
            wheel_acc.append([float(data.qvel[d]) for d in wheel_dofs])
            mu_seen.append(info["mean_mu"])
            fn_seen.append(info["fn_total"])
    arr = np.asarray(acc, dtype=np.float64)
    warr = np.asarray(wheel_acc, dtype=np.float64)
    return {
        "realized_vx_mps": float(arr[:, 0].mean()),
        "realized_vy_mps": float(arr[:, 1].mean()),
        "realized_wz_rps": float(arr[:, 2].mean()),
        "realized_vx_std": float(arr[:, 0].std()),
        "measured_wheel_rad_s": [float(x) for x in warr.mean(axis=0)],
        "mean_mu": float(np.mean(mu_seen)),
        "fn_total": float(np.mean(fn_seen)),
    }


def part1b_open_loop() -> dict:
    """Simulator cross-check of the kinematics on a flat floor."""
    from motor_model import MotorConfig  # noqa: F401  (import check only)

    model, data, driver, qadr, wheel_dofs = build_flat_robot()
    rows = []
    for r_belief in BELIEFS:
        arm = driver.params.half_wheelbase_m + driver.params.half_track_m
        for ci, cmd in enumerate(COMMANDS):
            w = mecanum_wheel_targets(cmd[0], cmd[1], cmd[2],
                                     MecanumParams(wheel_radius_m=r_belief))
            for use_motor in (False, True):
                res = open_loop_flat(driver, data, qadr, wheel_dofs, r_belief,
                                     cmd, use_motor=use_motor)
                rows.append({
                    "r_belief_m": r_belief,
                    "cmd_id": ci,
                    "cmd_vx": cmd[0], "cmd_vy": cmd[1], "cmd_wz": cmd[2],
                    "motor_model": use_motor,
                    "wheel_targets_rad_s": [round(x, 4) for x in w],
                    "measured_wheel_rad_s": [round(x, 4) for x in res["measured_wheel_rad_s"]],
                    "realized_vx_mps": round(res["realized_vx_mps"], 6),
                    "realized_vy_mps": round(res["realized_vy_mps"], 6),
                    "realized_wz_rps": round(res["realized_wz_rps"], 6),
                    "ratio_vx": (round(res["realized_vx_mps"] / cmd[0], 6)
                                 if abs(cmd[0]) > 1e-9 else None),
                    "ratio_vy": (round(res["realized_vy_mps"] / cmd[1], 6)
                                 if abs(cmd[1]) > 1e-9 else None),
                    "ratio_wz": (round(res["realized_wz_rps"] / cmd[2], 6)
                                 if abs(cmd[2]) > 1e-9 else None),
                    "predicted_ratio_rp_over_rb": round(R_PHYS / r_belief, 6),
                    "mean_contact_mu": round(res["mean_mu"], 4),
                    "mean_fn_total_N": round(res["fn_total"], 4),
                })
    # Effective contact friction MuJoCo actually used for the wheel/floor pair.
    contact_mu = []
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        contact_mu.append([float(c.friction[0]), int(c.geom1), int(c.geom2)])
    return {
        "note": (
            "flat floor, same robot XML and same MecanumMuJoCoDriver; "
            "constant command, steady state averaged over the last 40 control steps"
        ),
        "rows": rows,
        "contact_friction_sample": contact_mu[:8],
    }


# --------------------------------------------------------------------------- PART 2
def evaluate_scene(sid: int, args, dev, encoder, student, r_belief: float) -> dict:
    """Mirror of eval_sweep_v2.evaluate_scene with a mutated wheel-radius belief."""
    import torch
    from camera_model import CameraConfig
    from motor_model import MotorConfig
    from phys_models import PhysVisionStudent  # noqa: F401
    from phys_scenes_v2 import SceneV2VecEnv, _scale_action
    from phys_visual_dr import SensorDR, SensorDRConfig, VisualDR, VisualDRConfig
    import train_phys_rl as T

    motor = MotorConfig(enable=True) if args.motor_dr else None
    camera = CameraConfig(enable=True) if args.camera_dr else None
    env = SceneV2VecEnv(
        scene_id=sid, num_envs=args.num_envs, seed=args.seed,
        render_camera=True, motor=motor, camera=camera,
    )

    # ---- the only change with respect to the baseline -------------------
    # `MecanumMuJoCoDriver.__init__` stores its own MecanumParams instance in
    # `self.params`; assigning to that attribute changes the belief used by
    # `mecanum_wheel_targets` and by the roller-traction target inside
    # `apply()`.  The physical wheel (MuJoCo collision cylinder) is untouched.
    nominal_targets = mecanum_wheel_targets(0.4, 0.1, 0.3, MecanumParams())
    for ln in env.lanes:
        ln.driver.params.wheel_radius_m = r_belief
    mutated_targets = mecanum_wheel_targets(0.4, 0.1, 0.3, env.lanes[0].driver.params)
    mutation_check = {
        "definition": "lane.driver.params.wheel_radius_m = r_belief (per lane, after construction)",
        "nominal_wheel_targets_rad_s": [round(x, 4) for x in nominal_targets],
        "mutated_wheel_targets_rad_s": [round(x, 4) for x in mutated_targets],
        "wheel_targets_changed": bool(
            any(abs(a - b) > 1e-9 for a, b in zip(nominal_targets, mutated_targets, strict=True))
        ),
        "mutation_expected_to_change_targets": bool(abs(r_belief - 0.05754) > 1e-12),
        "mutation_effective": bool(
            any(abs(a - b) > 1e-9
                for a, b in zip(nominal_targets, mutated_targets, strict=True))
            == (abs(r_belief - 0.05754) > 1e-12)
        ),
        "per_lane_params_are_distinct_objects": (
            env.lanes[0].driver.params is not env.lanes[1].driver.params
        ),
        "beliefs_read_back": sorted({float(ln.driver.params.wheel_radius_m) for ln in env.lanes}),
    }

    vdr = (VisualDR(VisualDRConfig(enable=True, bg_random=args.bg_dr), seed=args.seed + 7)
           if args.visual_dr else None)
    sdrs = (
        [SensorDR(SensorDRConfig(enable=True), seed=args.seed + 100 + i)
         for i in range(env.num_envs)]
        if args.sensor_dr else None
    )
    ep_params = [vdr.sample_episode() for _ in env.lanes] if vdr else None
    if vdr and args.bg_mode:
        for p in ep_params:
            p["bg_mode"] = args.bg_mode

    def render_ln(i: int) -> np.ndarray:
        return vdr.render(env.lanes[i], ep_params[i]) if vdr else env.lanes[i].render_rgb()

    def prop_ln(i: int) -> np.ndarray:
        p = env.lanes[i].proprio_obs()
        return sdrs[i].apply(p) if sdrs else p

    def resample(i: int) -> None:
        if vdr:
            ep_params[i] = vdr.sample_episode()
        if sdrs:
            sdrs[i].reset_episode()

    try:
        _obs = env.reset()
        if vdr:
            for ln in env.lanes:
                ln.model.light_diffuse[:] = 0.9
                ln.model.light_ambient[:] = 0.12
                ln.model.light_dir[:] = [0.0, 0.0, -1.0]
        protos = [T._enroll_proto(ln, encoder, dev) for ln in env.lanes]
        for i in range(env.num_envs):
            resample(i)

        prog = np.zeros(env.num_envs, dtype=np.float64)
        errs: list[list[float]] = [[] for _ in range(env.num_envs)]
        tips = 0
        wall_hits = 0
        # realized/commanded accumulators (body frame)
        cmd_sum = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        real_sum = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        cmd_abs = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        n_samples = {"vx": 0, "vy": 0, "wz": 0}
        ratio_vals = {"vx": [], "vy": [], "wz": []}
        ratio_vals_free = {"vx": [], "vy": [], "wz": []}
        # wheel-speed-limit diagnostic: how much of the commanded body velocity
        # survives the +-max_wheel_rad_s clip on the wheel targets.
        clip_steps = 0
        clip_n = 0
        clip_loss_sum = 0.0
        v_eff_sum = np.zeros(3, dtype=np.float64)
        v_cmd_sum = np.zeros(3, dtype=np.float64)

        with torch.no_grad():
            for _ in range(args.steps):
                imgs_u8 = np.stack(
                    [render_ln(i).transpose(2, 0, 1) for i in range(env.num_envs)], axis=0,
                )
                props = np.stack([prop_ln(i) for i in range(env.num_envs)], axis=0)
                p_arr = np.stack(protos, axis=0)
                s_act = student(
                    torch.from_numpy(imgs_u8).to(dev, dtype=torch.float32) / 255.0,
                    torch.from_numpy(p_arr).to(dev),
                    torch.from_numpy(props).to(dev),
                ).cpu().numpy()
                _obs, _, dones, infos = env.step(s_act)
                for i, inf in enumerate(infos):
                    prog[i] = max(prog[i], inf["progress_m"])
                    errs[i].append(inf["comp_err_deg"])
                    if inf["hit_wall"]:
                        wall_hits += 1
                    if inf["tipped"]:
                        tips += 1
                    if dones[i]:
                        protos[i] = T._enroll_proto(env.lanes[i], encoder, dev)
                        continue  # the lane was reset: its action buffer is cleared
                    ln = env.lanes[i]
                    r_idx = (ln._delay_idx - ln._cur_lag) % len(ln._delay_buf)
                    a_exec = ln._delay_buf[r_idx]
                    vx_c, vy_c, wz_c, _gyaw_c, _gpitch_c = _scale_action(a_exec)
                    prm = ln.driver.params
                    r_b = prm.wheel_radius_m
                    arm_b = prm.half_wheelbase_m + prm.half_track_m
                    lim = prm.max_wheel_rad_s
                    w_raw = np.array([
                        (vx_c - vy_c - arm_b * wz_c) / r_b,
                        (vx_c + vy_c + arm_b * wz_c) / r_b,
                        (vx_c + vy_c - arm_b * wz_c) / r_b,
                        (vx_c - vy_c + arm_b * wz_c) / r_b,
                    ])
                    w_cl = np.clip(w_raw, -lim, lim)
                    v_eff = np.array([
                        r_b * w_cl.sum() / 4.0,
                        r_b * (-w_cl[0] + w_cl[1] + w_cl[2] - w_cl[3]) / 4.0,
                        r_b * (-w_cl[0] + w_cl[1] - w_cl[2] + w_cl[3]) / (4.0 * arm_b),
                    ])
                    v_eff_sum += v_eff
                    v_cmd_sum += np.array([vx_c, vy_c, wz_c])
                    clip_n += 1
                    if np.any(np.abs(w_raw) > lim + 1e-9):
                        clip_steps += 1
                        clip_loss_sum += float(np.linalg.norm(v_eff - np.array([vx_c, vy_c, wz_c])))
                    st_ln = ln.driver.body_state(ln.data)
                    for key, c, real in (("vx", vx_c, inf["vbx"]),
                                        ("vy", vy_c, inf["vby"]),
                                        ("wz", wz_c, st_ln["wbz"])):
                        if not np.isfinite(real):
                            continue
                        cmd_sum[key] += c
                        real_sum[key] += real
                        cmd_abs[key] += abs(c)
                        n_samples[key] += 1
                        if abs(c) >= 0.05:
                            ratio_vals[key].append(real / c)
                            if not inf["hit_wall"]:
                                ratio_vals_free[key].append(real / c)

        all_errs = np.concatenate([np.array(e) for e in errs])
        lane_means = np.array([np.mean(e) for e in errs])
        metrics = {
            "scene_id": sid,
            "num_envs": env.num_envs,
            "steps": args.steps,
            "progress_mean_m": round(float(prog.mean()), 3),
            "progress_min_m": round(float(prog.min()), 3),
            "err_mean_deg": round(float(all_errs.mean()), 3),
            "err_median_deg": round(float(np.median(all_errs)), 3),
            "err_p95_deg": round(float(np.percentile(all_errs, 95)), 3),
            "worst_env_err_deg": round(float(lane_means.max()), 3),
            "wall_hit_steps": int(wall_hits),
            "tip_events": int(tips),
        }
        speed = {}
        for key in ("vx", "vy", "wz"):
            n = max(n_samples[key], 1)
            vals = ratio_vals[key]
            speed[key] = {
                "n_samples": n_samples[key],
                "mean_cmd": round(cmd_sum[key] / n, 6),
                "mean_abs_cmd": round(cmd_abs[key] / n, 6),
                "mean_realized": round(real_sum[key] / n, 6),
                "ratio_of_sums": (round(real_sum[key] / cmd_sum[key], 6)
                                  if abs(cmd_sum[key]) > 1e-6 else None),
                "mean_of_ratios": (round(float(np.mean(vals)), 6) if vals else None),
                "median_of_ratios": (round(float(np.median(vals)), 6) if vals else None),
                "n_ratio_samples": len(vals),
                "mean_of_ratios_no_wall_steps": (
                    round(float(np.mean(ratio_vals_free[key])), 6)
                    if ratio_vals_free[key] else None),
                "n_ratio_samples_no_wall_steps": len(ratio_vals_free[key]),
            }
        clip = {
            "n_samples": clip_n,
            "steps_with_clipped_wheel_target": clip_steps,
            "frac_steps_clipped": (round(clip_steps / clip_n, 6) if clip_n else None),
            "mean_abs_velocity_loss_mps_when_clipped": (
                round(clip_loss_sum / clip_steps, 6) if clip_steps else None),
            "effective_over_commanded_vx": (
                round(float(v_eff_sum[0] / v_cmd_sum[0]), 6)
                if abs(v_cmd_sum[0]) > 1e-6 else None),
            "effective_over_commanded_vy": (
                round(float(v_eff_sum[1] / v_cmd_sum[1]), 6)
                if abs(v_cmd_sum[1]) > 1e-6 else None),
            "effective_over_commanded_wz": (
                round(float(v_eff_sum[2] / v_cmd_sum[2]), 6)
                if abs(v_cmd_sum[2]) > 1e-6 else None),
            "mean_abs_cmd_vx": round(float(np.mean(np.abs(v_cmd_sum)) / max(clip_n, 1)), 6),
        }
        return {"metrics": metrics, "speed": speed, "mutation_check": mutation_check,
                "wheel_speed_clip": clip}
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[probe] scene {sid} env.close() raised: {exc!r}", flush=True)


def part2_closed_loop(args) -> dict:
    import torch
    from phys_models import PhysVisionStudent
    from phys_rl_env import ACTION_DIM, PROPRIO_DIM
    from wt_encoder import AppearanceEncoder

    dev = torch.device(args.device)
    e_ckpt = torch.load(args.encoder_ckpt, map_location=dev, weights_only=False)
    encoder = AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).to(dev)
    encoder.load_state_dict(e_ckpt["state_dict"])
    encoder.eval()
    student = PhysVisionStudent(
        proto_dim=encoder.emb_dim, proprio_dim=PROPRIO_DIM, act_dim=ACTION_DIM,
    ).to(dev)
    s_ckpt = torch.load(args.student_ckpt, map_location=dev, weights_only=False)
    student.load_state_dict(s_ckpt["state_dict"])
    student.eval()

    out: dict = {}
    for r_belief in args.radii:
        key = f"{r_belief:.5f}"
        out[key] = {"r_belief_m": r_belief, "scenes": {}}
        for sid in args.scenes:
            print(f"[probe] r_belief={r_belief:.5f} scene={sid} ...", flush=True)
            t0 = datetime.now()
            res = evaluate_scene(sid, args, dev, encoder, student, r_belief)
            res["metrics"]["r_belief_m"] = r_belief
            res["wall_clock_s"] = round((datetime.now() - t0).total_seconds(), 1)
            out[key]["scenes"][f"s{sid}"] = res
            print(f"[probe]   -> {res['metrics']}", flush=True)
    return out


# --------------------------------------------------------------------------- merge
def merge(args) -> dict:
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "repo": str(REPO),
            "python": sys.executable,
            "student_ckpt": str(args.student_ckpt),
            "encoder_ckpt": str(args.encoder_ckpt),
            "scenes": list(args.scenes),
            "num_envs": args.num_envs,
            "steps": args.steps,
            "seed": args.seed,
            "device": args.device,
            "motor_dr": args.motor_dr,
            "camera_dr": args.camera_dr,
            "visual_dr": args.visual_dr,
            "sensor_dr": args.sensor_dr,
            "bg_dr": args.bg_dr,
            "robomaster_fovy_override": FOVY_OVERRIDE,
            "beliefs_m": list(BELIEFS),
            "physical_wheel_radius_m": R_PHYS,
            "cad_nominal_belief_m": R_NOMINAL,
            "official_belief_m": R_OFFICIAL,
            "protocol": (
                "identical to train_runs/scripts/eval_sweep_v2.py (same env, student, "
                "prototype enrollment, DR flags, metric set); the only change is "
                "lane.driver.params.wheel_radius_m per lane"
            ),
            "baseline_report": str(TRAIN_RUNS / "fov_v9_real_long300_report.json"),
            "baseline_note": (
                "baseline used the passive MuJoCo viewer (eval_sweep_v2 V._attach); the "
                "viewer only syncs state and does not touch the physics, so the probe "
                "skips it"
            ),
        },
    }
    for src, key in ((args.part1, "part1_kinematics"), (args.part1b, "part1b_open_loop")):
        if src and Path(src).exists():
            report[key] = json.loads(Path(src).read_text(encoding="utf-8"))
    scenes: dict = {}
    if args.part2_glob:
        for pat in args.part2_glob:
            for p in sorted(_glob_mod.glob(pat)):
                blob = json.loads(Path(p).read_text(encoding="utf-8"))
                for rk, rv in blob.get("radii", {}).items():
                    scenes.setdefault(rk, {"r_belief_m": rv["r_belief_m"], "scenes": {}})
                    for sk, sv in rv["scenes"].items():
                        scenes[rk]["scenes"][sk] = sv
    # ---- second, independent run of the SAME protocol (run-to-run noise band)
    repeat: dict = {}
    for pat in (args.part2b_glob or []):
        for p in sorted(_glob_mod.glob(pat)):
            blob = json.loads(Path(p).read_text(encoding="utf-8"))
            for rk, rv in blob.get("radii", {}).items():
                repeat.setdefault(rk, {"r_belief_m": rv["r_belief_m"], "scenes": {}})
                for sk, sv in rv["scenes"].items():
                    repeat[rk]["scenes"][sk] = sv
    noise: dict = {}
    if repeat:
        for rk, rv in repeat.items():
            noise[rk] = {}
            for sk, sv in rv["scenes"].items():
                entry = dict(sv["metrics"])
                entry["wheel_speed_clip"] = sv.get("wheel_speed_clip")
                if rk in scenes and sk in scenes[rk]["scenes"]:
                    a = scenes[rk]["scenes"][sk]["metrics"]
                    entry["repeat_delta_vs_run1"] = {
                        "progress_mean_m": round(
                            sv["metrics"]["progress_mean_m"] - a["progress_mean_m"], 3),
                        "err_mean_deg": round(
                            sv["metrics"]["err_mean_deg"] - a["err_mean_deg"], 3),
                        "wall_hit_steps": (
                            sv["metrics"]["wall_hit_steps"] - a["wall_hit_steps"]),
                    }
                noise[rk][sk] = entry
                # the clip diagnostic only exists in the repeat runs -> copy it over
                if rk in scenes and sk in scenes[rk]["scenes"]:
                    scenes[rk]["scenes"][sk]["wheel_speed_clip"] = sv.get("wheel_speed_clip")
    report["part2_repeat_runs"] = repeat
    report["run_to_run_noise"] = noise
    report["part2_closed_loop"] = {
        "radii": scenes,
        "baseline_v9": {
            "s5": {"progress_mean_m": 3.771, "progress_min_m": 0.009, "err_mean_deg": 64.756,
                  "err_median_deg": 39.885, "err_p95_deg": 127.241, "worst_env_err_deg": 113.198,
                  "wall_hit_steps": 447, "tip_events": 0},
            "s7": {"progress_mean_m": 4.517, "progress_min_m": 3.475, "err_mean_deg": 47.212,
                  "err_median_deg": 23.151, "err_p95_deg": 127.238, "worst_env_err_deg": 59.11,
                  "wall_hit_steps": 321, "tip_events": 0},
        },
    }
    # loss vs the CAD nominal radius, per scene
    losses = {}
    if scenes:
        nominal_key = f"{R_NOMINAL:.5f}"
        if nominal_key in scenes:
            for sk, sv in scenes[nominal_key]["scenes"].items():
                base = sv["metrics"]
                entry = {}
                for rk, rv in scenes.items():
                    if sk in rv["scenes"]:
                        m = rv["scenes"][sk]["metrics"]
                        entry[rk] = {
                            "progress_mean_m": m["progress_mean_m"],
                            "progress_loss_vs_cad_m": round(base["progress_mean_m"] - m["progress_mean_m"], 3),
                            "progress_loss_vs_cad_pct": (round(
                                (base["progress_mean_m"] - m["progress_mean_m"])
                                / base["progress_mean_m"] * 100.0, 2)
                                if base["progress_mean_m"] > 1e-9 else None),
                            "err_mean_deg": m["err_mean_deg"],
                            "wall_hit_steps": m["wall_hit_steps"],
                            "tip_events": m["tip_events"],
                        }
                losses[sk] = entry
    report["loss_vs_cad_nominal"] = losses

    # ---- headline numbers, computed from the data in this report ----------
    def _metric(rk: str, sk: str, field: str, src: dict):
        try:
            return src[rk]["scenes"][sk]["metrics"][field]
        except (KeyError, TypeError):
            return None

    def _mean_runs(rk: str, sk: str, field: str):
        vals = [v for v in (_metric(rk, sk, field, scenes), _metric(rk, sk, field, repeat))
                if v is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    headline = {
        "part1_ideal_roller_ratio_rp_over_rb": {
            k: v["predicted_ratio_rp_over_rb"]
            for k, v in report.get("part1_kinematics", {}).get("per_belief_prediction", {}).items()
        },
        "radius_labels": {
            "0.05000": "official S1 wheel radius (DJI store, 100 mm)",
            "0.05754": "CAD nominal in this repo (mecanum_physics.WHEEL_RADIUS_M)",
            "0.06500": "+13.0% vs CAD nominal 0.05754; +30.0% vs official 0.050 "
                       "(NOT -13%/+13% around the official radius)",
            "0.04350": "-13.0% vs official 0.050; -24.4% vs CAD nominal 0.05754",
            "0.07150": "+43.0% vs official 0.050; +24.3% vs CAD nominal 0.05754 "
                       "(NOT -13%/+13% around the official radius)",
        },
        "closed_loop_mean_of_two_runs": {},
        "realized_over_commanded_vx_mean_of_ratios": {},
        "mean_commanded_vx_mps": {},
        "run_to_run_progress_spread_m": {},
    }
    for rk in sorted(scenes, key=float):
        for sk in sorted(scenes[rk]["scenes"]):
            sp1 = scenes[rk]["scenes"][sk].get("speed", {})
            sp2 = (repeat.get(rk, {}).get("scenes", {}).get(sk, {}) or {}).get("speed", {})
            m1, m2 = sp1.get("vx", {}), sp2.get("vx", {})
            rr = [v for v in (m1.get("mean_of_ratios"), m2.get("mean_of_ratios"))
                  if v is not None]
            cm = [v for v in (m1.get("mean_cmd"), m2.get("mean_cmd")) if v is not None]
            p1v = _metric(rk, sk, "progress_mean_m", scenes)
            p2v = _metric(rk, sk, "progress_mean_m", repeat)
            headline["closed_loop_mean_of_two_runs"].setdefault(rk, {})[sk] = {
                "progress_mean_m": _mean_runs(rk, sk, "progress_mean_m"),
                "err_mean_deg": _mean_runs(rk, sk, "err_mean_deg"),
                "err_median_deg": _mean_runs(rk, sk, "err_median_deg"),
                "err_p95_deg": _mean_runs(rk, sk, "err_p95_deg"),
                "wall_hit_steps_run1": scenes[rk]["scenes"][sk]["metrics"]["wall_hit_steps"],
                "wall_hit_steps_run2": (repeat.get(rk, {}).get("scenes", {})
                                        .get(sk, {}).get("metrics", {}).get("wall_hit_steps")),
            }
            headline["realized_over_commanded_vx_mean_of_ratios"].setdefault(rk, {})[sk] = (
                round(sum(rr) / len(rr), 4) if rr else None)
            headline["mean_commanded_vx_mps"].setdefault(rk, {})[sk] = (
                round(sum(cm) / len(cm), 4) if cm else None)
            if p1v is not None and p2v is not None:
                headline["run_to_run_progress_spread_m"].setdefault(rk, {})[sk] = (
                    round(abs(p2v - p1v), 3))
    off, cad = f"{R_OFFICIAL:.5f}", f"{R_NOMINAL:.5f}"
    headline["official_vs_cad_nominal"] = {
        sk: {
            "progress_mean_m_official": _mean_runs(off, sk, "progress_mean_m"),
            "progress_mean_m_cad": _mean_runs(cad, sk, "progress_mean_m"),
            "progress_delta_official_minus_cad_m": (
                round(_mean_runs(off, sk, "progress_mean_m") - _mean_runs(cad, sk, "progress_mean_m"), 3)
                if _mean_runs(off, sk, "progress_mean_m") is not None
                and _mean_runs(cad, sk, "progress_mean_m") is not None else None),
            "err_mean_official": _mean_runs(off, sk, "err_mean_deg"),
            "err_mean_cad": _mean_runs(cad, sk, "err_mean_deg"),
            "err_delta_official_minus_cad_deg": (
                round(_mean_runs(off, sk, "err_mean_deg") - _mean_runs(cad, sk, "err_mean_deg"), 3)
                if _mean_runs(off, sk, "err_mean_deg") is not None
                and _mean_runs(cad, sk, "err_mean_deg") is not None else None),
        }
        for sk in sorted(scenes.get(off, {}).get("scenes", {}))
    }
    headline["mechanism"] = (
        "MecanumMuJoCoDriver.apply() builds the roller-traction target from the SAME "
        "belief it used for the wheel speed (v_des_roller = w_used * params.wheel_radius_m "
        "/ sqrt2, mecanum_physics.py:245), so the belief cancels: the realized body speed "
        "tracks the commanded speed for every belief (PART 1b, open loop on a flat floor). "
        "The physical wheel radius (0.057543 m, the MuJoCo collision cylinder) is therefore "
        "NOT what propels the robot in the simulator. The residual, small radius sensitivity "
        "in the closed loop comes from the motor model's droop/lag acting in wheel-rad/s "
        "(a 1/r_belief scaling) and, at r_belief=0.0435 only, from the +-18 rad/s "
        "wheel-speed limit clipping."
    )
    headline["hardware_note"] = (
        "The simulator cannot exhibit the radius mismatch, but the hardware path uses the "
        "belief directly: deploy/s1_hal/mock_real_hal.py:273 computes the mecanum wheel "
        "targets with MotorLimits.wheel_radius_m, and deploy/s1_hal/types.py:78 still "
        "defaults that field to 0.05754 while deploy/s1_hal/params.py:93 records the "
        "official 0.050. With a real 50 mm wheel and a 0.05754 belief the robot travels "
        "0.050/0.05754 = 0.869x of the commanded speed (-13.1%)."
    )
    report["headline"] = headline
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_tables(report)
    if args.png:
        make_plot(report, Path(args.png))
    return report


def print_tables(report: dict) -> None:
    p1 = report.get("part1_kinematics")
    if p1:
        print("\n=== PART 1a  ideal-roller prediction (r_physical = %.6f m) ===" % R_PHYS)
        hdr = ("r_belief", "cmd(vx,vy,wz)", "wheel targets [rad/s]", "clip",
               "ratio vx", "ratio vy", "ratio wz")
        print("%-9s %-22s %-46s %-5s %-9s %-9s %-9s" % hdr)
        for r in p1["ideal_roller_rows"]:
            print("%-9.5f %-22s %-46s %-5s %-9s %-9s %-9s" % (
                r["r_belief_m"],
                "(%.2f,%.2f,%.2f)" % (r["cmd_vx"], r["cmd_vy"], r["cmd_wz"]),
                str(r["wheel_targets_rad_s"]),
                str(r["wheel_targets_clipped"]),
                r["ratio_vx"], r["ratio_vy"], r["ratio_wz"]))
        print("predicted ratio r_physical/r_belief per belief:")
        for k, v in p1["per_belief_prediction"].items():
            print("   r_belief=%-9s -> %.6f   (%+.1f%% vs official 0.050, %+.1f%% vs CAD 0.05754)"
                  % (k, v["predicted_ratio_rp_over_rb"], v["pct_vs_official_0.050"],
                     v["pct_vs_cad_nominal_0.05754"]))
        print("inverse-map self check max err: %.3e" % p1["inverse_map_selfcheck_max_err"])

    p1b = report.get("part1b_open_loop")
    if p1b:
        print("\n=== PART 1b  simulator open-loop cross-check (flat floor) ===")
        print("%-9s %-5s %-22s %-10s %-10s %-10s %-10s %-10s %-10s" % (
            "r_belief", "motor", "cmd(vx,vy,wz)", "ratio vx", "ratio vy", "ratio wz",
            "pred vx", "measured w[0]", "mu"))
        for r in p1b["rows"]:
            print("%-9.5f %-5s %-22s %-10s %-10s %-10s %-10s %-10s %-10s" % (
                r["r_belief_m"], str(r["motor_model"]),
                "(%.2f,%.2f,%.2f)" % (r["cmd_vx"], r["cmd_vy"], r["cmd_wz"]),
                r["ratio_vx"], r["ratio_vy"], r["ratio_wz"],
                r["predicted_ratio_rp_over_rb"], r["measured_wheel_rad_s"][0],
                r["mean_contact_mu"]))

    p2 = report.get("part2_closed_loop")
    if p2 and p2.get("radii"):
        print("\n=== PART 2  closed-loop student (scenes 5/7, 8 envs, 300 steps, seed 2026) ===")
        print("%-9s %-6s %-14s %-14s %-12s %-13s %-13s %-9s %-6s" % (
            "r_belief", "scene", "progress_mean", "progress_min", "err_mean",
            "err_median", "err_p95", "wall_hits", "tips"))
        for rk in sorted(p2["radii"], key=lambda x: float(x)):
            for sk in sorted(p2["radii"][rk]["scenes"]):
                m = p2["radii"][rk]["scenes"][sk]["metrics"]
                print("%-9.5f %-6s %-14s %-14s %-12s %-13s %-13s %-9s %-6s" % (
                    float(rk), sk, m["progress_mean_m"], m["progress_min_m"], m["err_mean_deg"],
                    m["err_median_deg"], m["err_p95_deg"], m["wall_hit_steps"], m["tip_events"]))
        print("\n--- realized / commanded body-frame speed (closed loop) ---")
        print("%-9s %-6s %-34s %-34s %-34s" % ("r_belief", "scene", "vx", "vy", "wz"))
        for rk in sorted(p2["radii"], key=lambda x: float(x)):
            for sk in sorted(p2["radii"][rk]["scenes"]):
                sp = p2["radii"][rk]["scenes"][sk]["speed"]
                def fmt(k):
                    d = sp[k]
                    return "cmd %+.3f real %+.3f r=%.3f" % (
                        d["mean_cmd"], d["mean_realized"],
                        d["mean_of_ratios"] if d["mean_of_ratios"] is not None else float("nan"))
                print("%-9.5f %-6s %-34s %-34s %-34s" % (float(rk), sk, fmt("vx"), fmt("vy"), fmt("wz")))
    noise = report.get("run_to_run_noise")
    if noise:
        print("\n=== run-to-run noise: identical config, two independent runs ===")
        print("%-9s %-6s %-14s %-14s %-12s %-12s %-12s" % (
            "r_belief", "scene", "prog run1", "prog run2", "d(prog)",
            "d(err_mean)", "d(wall_hits)"))
        for rk in sorted(noise, key=lambda x: float(x)):
            for sk in sorted(noise[rk]):
                e = noise[rk][sk]
                d = e.get("repeat_delta_vs_run1", {})
                r1 = p2["radii"][rk]["scenes"][sk]["metrics"]
                print("%-9.5f %-6s %-14s %-14s %-12s %-12s %-12s" % (
                    float(rk), sk, r1["progress_mean_m"], e.get("progress_mean_m"),
                    d.get("progress_mean_m"), d.get("err_mean_deg"),
                    d.get("wall_hit_steps")))
        print("(run 1 = the PART 2 table above; run 2 = an independent repeat of the "
              "identical protocol; d = run2 - run1)")
        print("(see the JSON 'run_to_run_noise' block for the exact deltas)")
        print("\n=== wheel-speed-limit clip (fraction of executed steps clipped at "
              "max_wheel_rad_s) ===")
        print("%-9s %-6s %-14s %-16s %-16s %-16s" % (
            "r_belief", "scene", "frac_clipped", "eff/cmd vx", "eff/cmd vy", "eff/cmd wz"))
        for rk in sorted(p2["radii"], key=lambda x: float(x)):
            for sk in sorted(p2["radii"][rk]["scenes"]):
                c = p2["radii"][rk]["scenes"][sk].get("wheel_speed_clip")
                if not c:
                    continue
                print("%-9.5f %-6s %-14s %-16s %-16s %-16s" % (
                    float(rk), sk, c["frac_steps_clipped"],
                    c["effective_over_commanded_vx"], c["effective_over_commanded_vy"],
                    c["effective_over_commanded_wz"]))
    if report.get("loss_vs_cad_nominal"):
        print("\n=== progress loss vs the CAD nominal belief (0.05754 m) ===")
        for sk, entry in report["loss_vs_cad_nominal"].items():
            print(" scene %s" % sk)
            print("%-9s %-14s %-18s %-12s %-12s %-10s" % (
                "r_belief", "progress_mean", "loss_vs_cad(m)", "loss(%)", "err_mean", "wall_hits"))
            for rk in sorted(entry, key=lambda x: float(x)):
                e = entry[rk]
                print("%-9.5f %-14s %-18s %-12s %-12s %-10s" % (
                    float(rk), e["progress_mean_m"], e["progress_loss_vs_cad_m"],
                    e["progress_loss_vs_cad_pct"], e["err_mean_deg"], e["wall_hit_steps"]))


def make_plot(report: dict, png_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p2 = report.get("part2_closed_loop", {})
    radii = p2.get("radii", {})
    if not radii:
        print("[probe] no PART 2 data, skipping the plot")
        return
    keys = sorted(radii, key=float)
    xs = [float(k) for k in keys]
    rep_radii = report.get("part2_repeat_runs", {})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for sid, ax, field, title in (
        ("s5", axes[0], "progress_mean_m", "progress vs wheel-radius belief (scene 5)"),
        ("s7", axes[1], "progress_mean_m", "progress vs wheel-radius belief (scene 7)"),
        ("s5_s7", axes[2], "err_mean_deg", "tracking error vs wheel-radius belief"),
    ):
        if sid == "s5_s7":
            for s, style in (("s5", "o-"), ("s7", "s-")):
                ys = [radii[k]["scenes"][s]["metrics"][field] for k in keys]
                ax.plot(xs, ys, style, label=s)
            ax.set_ylabel("err_mean_deg")
        else:
            ys = [radii[k]["scenes"][sid]["metrics"][field] for k in keys]
            ax.plot(xs, ys, "o-", color="#1f77b4", label="run 1")
            if rep_radii:
                rys = [rep_radii[k]["scenes"][sid]["metrics"][field]
                       for k in keys if k in rep_radii and sid in rep_radii[k]["scenes"]]
                rxs = [float(k) for k in keys if k in rep_radii and sid in rep_radii[k]["scenes"]]
                if rys:
                    ax.plot(rxs, rys, "x--", color="#ff7f0e", ms=7,
                            label="run 2 (repeat, same config)")
            ax.set_ylabel("progress_mean_m")
            base = p2.get("baseline_v9", {}).get(sid)
            if base:
                ax.axhline(base[field], color="gray", ls=":", lw=1.2,
                           label=f"v9 baseline ({base[field]})")
        ax.axvline(R_OFFICIAL, color="#d62728", ls="--", lw=1.2, label="official 0.050 m")
        ax.axvline(R_NOMINAL, color="#2ca02c", ls="--", lw=1.2, label="CAD nominal 0.05754 m")
        ax.set_xlabel("controller wheel-radius belief r_belief [m]")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("S1 vision student: sensitivity to the controller's wheel-radius belief "
                 "(physical wheel r=%.6f m)" % R_PHYS, fontsize=11)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=140)
    print(f"[probe] plot written to {png_path}")


# --------------------------------------------------------------------------- cli
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["part1", "part1b", "part2", "merge"])
    ap.add_argument("--out", default=str(TRAIN_RUNS / "wheel_radius_sensitivity.json"))
    ap.add_argument("--png", default=str(TRAIN_RUNS / "preview" / "wheel_radius_sensitivity.png"))
    ap.add_argument("--part1", default=str(TRAIN_RUNS / "wheel_radius_part1.json"))
    ap.add_argument("--part1b", default=str(TRAIN_RUNS / "wheel_radius_part1b.json"))
    ap.add_argument("--part2-glob", nargs="*", default=[str(TRAIN_RUNS / "wheel_radius_part2_r*.json")])
    ap.add_argument("--part2b-glob", nargs="*",
                    default=[str(TRAIN_RUNS / "wheel_radius_part2b_r*.json")])
    ap.add_argument("--student-ckpt", default=str(TRAIN_RUNS / "student_v9_latency" / "student_best.pt"))
    ap.add_argument("--encoder-ckpt", default=str(
        TRAIN_RUNS.parent / "exports" / "robomaster_world_track" / "appearance_encoder" / "encoder.pt"))
    ap.add_argument("--radii", type=float, nargs="+", default=list(BELIEFS))
    ap.add_argument("--scenes", type=int, nargs="+", default=[5, 7])
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--motor-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--camera-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--visual-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sensor-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bg-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bg-mode", default=None)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.mode == "part1":
        blob = part1_kinematics()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(blob, indent=2), encoding="utf-8")
        print(json.dumps(blob["per_belief_prediction"], indent=2))
        print("written:", args.out)
    elif args.mode == "part1b":
        blob = part1b_open_loop()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(blob, indent=2), encoding="utf-8")
        print("written:", args.out)
    elif args.mode == "part2":
        blob = {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "config": {
                "student_ckpt": args.student_ckpt, "encoder_ckpt": args.encoder_ckpt,
                "scenes": args.scenes, "num_envs": args.num_envs, "steps": args.steps,
                "seed": args.seed, "device": args.device,
                "motor_dr": args.motor_dr, "camera_dr": args.camera_dr,
                "visual_dr": args.visual_dr, "sensor_dr": args.sensor_dr,
                "bg_dr": args.bg_dr, "robomaster_fovy_override": FOVY_OVERRIDE,
            },
            "radii": part2_closed_loop(args),
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(blob, indent=2), encoding="utf-8")
        print("written:", out)
    else:
        merge(args)


if __name__ == "__main__":
    main()
