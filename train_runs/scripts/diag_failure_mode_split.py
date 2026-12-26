"""Diagnostic: split the long-horizon student failure into LOST vs STUCK.

The closed-loop evaluation of the v9 vision student over the real-physics v2 scenes
conflates two different root causes of "no progress over a long horizon":

  (A) LOST  - the gimbal no longer points at the target marker, so the policy steers blind;
  (B) STUCK - the gimbal still points at the marker but the chassis is blocked by a
              wall / pillar / mover and physically cannot move.

This script replays exactly the forward path of `eval_sweep_v2.py` (same env, same DR,
same student / encoder checkpoints, same 300-step protocol) and, per control step and per
lane, records the three failure flags plus a primary label:

  pointing_lost = info["comp_err_deg"] > 25.0
  blocked       = the lag-safe commanded body speed (the command issued 3 steps earlier,
                  scaled with `phys_rl_env._scale_action`) is > 0.15 m/s BUT the measured
                  body speed hypot(info["vbx"], info["vby"]) is < 0.05 m/s, and that raw
                  condition held for >= 3 consecutive steps
  wall_contact  = info["hit_wall"]
  track         = none of the above

Primary label precedence: wall_contact > blocked > pointing_lost > track.

Per lane it then reports the first failure, the progress stall, the decisive pointing
evidence around the stall and a verdict (`lost_first` / `stuck_first` / `mixed` /
`no_failure`). Aggregates (verdict shares, label histogram, median time-to-first-failure,
"was the robot already lost when it first hit a wall" cross-tab, per-step population time
series) are written to `failure_mode_split_report.json` together with a PNG preview.

Measurement only: nothing inside the repository is modified.

Usage:
  python diag_failure_mode_split.py [--steps 300] [--num-envs 8] [--scenes 5 7]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------- paths
TRAIN_RUNS = Path(r"D:\robomaster project\train_runs")
REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT_PHYS = REPO / "tools" / "robomaster" / "world_track_phys"
WT_DIR = REPO / "tools" / "robomaster" / "world_track"
SCRIPTS = TRAIN_RUNS / "scripts"
for _p in (str(WT_PHYS), str(REPO), str(WT_DIR), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_phys_rl as T  # noqa: E402
import train_visible as V  # noqa: E402
from camera_model import CameraConfig  # noqa: E402
from motor_model import MotorConfig  # noqa: E402
from phys_models import PhysVisionStudent  # noqa: E402
from phys_rl_env import ACTION_DIM, PROPRIO_DIM, _scale_action  # noqa: E402
from phys_scenes_v2 import SceneV2VecEnv  # noqa: E402
from phys_visual_dr import (  # noqa: E402
    SensorDR,
    SensorDRConfig,
    VisualDR,
    VisualDRConfig,
)
from wt_encoder import AppearanceEncoder  # noqa: E402

DEFAULT_STUDENT = TRAIN_RUNS / "student_v9_latency" / "student_best.pt"
DEFAULT_ENCODER = (
    TRAIN_RUNS.parent / "exports" / "robomaster_world_track" / "appearance_encoder" / "encoder.pt"
)
DEFAULT_REPORT = TRAIN_RUNS / "failure_mode_split_report.json"
DEFAULT_PNG = TRAIN_RUNS / "preview" / "failure_mode_split.png"
BASELINE_REPORT = TRAIN_RUNS / "fov_v9_real_long300_report.json"

# ----------------------------------------------------------------- flag definitions
POINTING_LOST_DEG = 25.0     # gimbal off the marker by more than this => vision lost
CMD_MOVE_THRESH = 0.15       # m/s commanded (lag-safe) above which the policy "asked to move"
MEAS_MOVE_THRESH = 0.05      # m/s measured below which the chassis "did not move"
BLOCK_CMD_LAG = 3            # steps: use the command issued this many steps earlier
BLOCK_PERSIST = 3            # consecutive steps the raw blocked condition must hold
STALL_PROGRESS_EPS = 0.02    # m gained since the previous advance to count as "progress"
STALL_LOOKBACK = 5           # steps before the stall used for the decisive pointing evidence
MIN_STALL_TAIL = 5           # steps without progress required before a lane counts as stalled
WINDOW_STEPS = 60            # first/last window for the comp_err means
GYAW_LIM_DEG = 250.0         # gimbal yaw command range (phys_rl_env.GYAW_LIM), degrees
BEHIND_DEG = 150.0           # |yaw error| above this => the marker is behind the camera
GIMBAL_OFF_DEG = 10.0        # |yaw error| above this => the marker is clearly off axis
GIMBAL_BRANCH_DEG = 150.0    # |yaw error| below this => away from the atan2 branch cut
LABELS = ("wall_contact", "blocked", "pointing_lost", "track")
VERDICTS = ("lost_first", "stuck_first", "mixed", "no_failure")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-ckpt", default=str(DEFAULT_STUDENT))
    ap.add_argument("--encoder-ckpt", default=str(DEFAULT_ENCODER))
    ap.add_argument("--out-report", default=str(DEFAULT_REPORT))
    ap.add_argument("--out-png", default=str(DEFAULT_PNG))
    ap.add_argument("--scenes", type=int, nargs="+", default=[5, 7])
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--motor-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--camera-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--visual-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sensor-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bg-dr", action=argparse.BooleanOptionalAction, default=True)
    # The baseline run (fov_v9_real_long300_report.json) was produced with the real-camera
    # vertical field of view (80.6 deg) through ROBOMASTER_FOVY_OVERRIDE; keep it by default
    # so the diagnostic describes the same closed loop as the baseline numbers.
    ap.add_argument("--fovy-override", type=float, default=80.6,
                    help="vertical FOV override in degrees (0 disables, keeps the 60 deg model default)")
    ap.add_argument("--attach", action="store_true",
                    help="open a real MuJoCo desktop window (only needed if headless rendering fails)")
    return ap.parse_args()


def _restore_lights(model) -> None:
    """Reset photometric lighting to the clean baseline (mirrors train_distill)."""
    model.light_diffuse[:] = 0.9
    model.light_ambient[:] = 0.12
    model.light_dir[:] = [0.0, 0.0, -1.0]


def _cmd_speed(action: np.ndarray) -> float:
    """Commanded body speed (m/s) of one raw 5-dim student action, env scaling included."""
    vx, vy, _wz, _gyaw, _gpitch = _scale_action(np.asarray(action, dtype=np.float64))
    return math.hypot(vx, vy)


def _wrap_deg(a: np.ndarray) -> np.ndarray:
    """Wrap angles (degrees) to (-180, 180]."""
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _nanmean(a: np.ndarray) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else None


# --------------------------------------------------------------------------- rollout
def rollout_scene(sid: int, args: argparse.Namespace, dev: torch.device,
                  encoder: AppearanceEncoder, student: PhysVisionStudent) -> dict:
    """Run one scene closed-loop and return the raw per-lane per-step records."""
    motor = MotorConfig(enable=True) if args.motor_dr else None
    camera = CameraConfig(enable=True) if args.camera_dr else None
    env = SceneV2VecEnv(
        scene_id=sid, num_envs=args.num_envs, seed=args.seed,
        render_camera=True, motor=motor, camera=camera,
    )
    if args.attach:
        env = V._attach(env, 1)

    vdr = (VisualDR(VisualDRConfig(enable=True, bg_random=args.bg_dr), seed=args.seed + 7)
           if args.visual_dr else None)
    sdrs = (
        [SensorDR(SensorDRConfig(enable=True), seed=args.seed + 100 + i)
         for i in range(env.num_envs)]
        if args.sensor_dr else None
    )
    ep_params = [vdr.sample_episode() for _ in env.lanes] if vdr else None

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

    n = env.num_envs
    rec = [{
        "action": [], "progress_m": [], "comp_err_deg": [], "hit_wall": [], "tipped": [],
        "vbx": [], "vby": [], "lag": [], "done": [], "err_yaw_deg": [], "err_pitch_deg": [],
        "gimbal_actual_deg": [], "gimbal_cmd_deg": [],
    } for _ in range(n)]

    try:
        _obs = env.reset()
        if vdr:
            for ln in env.lanes:
                _restore_lights(ln.model)
        protos = [T._enroll_proto(ln, encoder, dev) for ln in env.lanes]
        for i in range(n):
            resample(i)

        t0 = time.time()
        with torch.no_grad():
            for t in range(args.steps):
                imgs_u8 = np.stack(
                    [render_ln(i).transpose(2, 0, 1) for i in range(n)], axis=0,
                )
                props = np.stack([prop_ln(i) for i in range(n)], axis=0)
                p_arr = np.stack(protos, axis=0)
                s_act = student(
                    torch.from_numpy(imgs_u8).to(dev, dtype=torch.float32) / 255.0,
                    torch.from_numpy(p_arr).to(dev),
                    torch.from_numpy(props).to(dev),
                ).cpu().numpy()
                # Action delay actually applied by the env this step (0..2 steps).
                lags = [int(getattr(env.lanes[i], "_cur_lag", 0)) for i in range(n)]
                _obs, _rews, dones, infos = env.step(s_act)
                for i, inf in enumerate(infos):
                    r = rec[i]
                    r["action"].append(np.asarray(s_act[i], dtype=np.float64).copy())
                    r["progress_m"].append(float(inf["progress_m"]))
                    r["comp_err_deg"].append(float(inf["comp_err_deg"]))
                    r["hit_wall"].append(bool(inf["hit_wall"]))
                    r["tipped"].append(bool(inf["tipped"]))
                    r["vbx"].append(float(inf["vbx"]))
                    r["vby"].append(float(inf["vby"]))
                    r["lag"].append(int(lags[i]))
                    r["done"].append(bool(dones[i]))
                    # Marker bearing in the camera frame (same convention as comp_err_deg).
                    # On a done step the env already reset the lane inside env.step(), so the
                    # lane state no longer matches the reported comp_err_deg: mark it invalid.
                    if dones[i]:
                        r["err_yaw_deg"].append(float("nan"))
                        r["err_pitch_deg"].append(float("nan"))
                        r["gimbal_actual_deg"].append(float("nan"))
                        r["gimbal_cmd_deg"].append(float("nan"))
                    else:
                        ey, ep, _rel = env.lanes[i]._gimbal_angles_to_target()
                        r["err_yaw_deg"].append(math.degrees(float(ey)))
                        r["err_pitch_deg"].append(math.degrees(float(ep)))
                        # gimbal turret yaw: measured joint angle and the command the env
                        # actually applied (rate limited, delayed)
                        r["gimbal_actual_deg"].append(
                            math.degrees(float(env.lanes[i].data.qpos[env.lanes[i].gyaw_qadr])))
                        r["gimbal_cmd_deg"].append(
                            math.degrees(float(env.lanes[i].last_gyaw_cmd)))
                    if dones[i]:
                        if vdr:
                            _restore_lights(env.lanes[i].model)
                        protos[i] = T._enroll_proto(env.lanes[i], encoder, dev)
                        resample(i)
                if (t + 1) % 50 == 0:
                    print(f"[diag] scene {sid}: step {t + 1}/{args.steps} "
                          f"({time.time() - t0:.1f}s)", flush=True)
        return {"scene_id": sid, "num_envs": n, "steps": args.steps, "lanes": rec}
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[diag] scene {sid} env.close() raised: {exc!r}", flush=True)


# ------------------------------------------------------------------------- analysis
def _label(pointing_lost: bool, blocked: bool, wall_contact: bool) -> str:
    if wall_contact:
        return "wall_contact"
    if blocked:
        return "blocked"
    if pointing_lost:
        return "pointing_lost"
    return "track"


def analyze_lane(rec: dict, lane_index: int, scene_id: int) -> dict:
    """Turn one lane's raw per-step record into flags, labels, stall and verdict."""
    comp = np.asarray(rec["comp_err_deg"], dtype=np.float64)
    prog_raw = np.asarray(rec["progress_m"], dtype=np.float64)
    hit_wall = np.asarray(rec["hit_wall"], dtype=bool)
    done = np.asarray(rec["done"], dtype=bool)
    vbx = np.asarray(rec["vbx"], dtype=np.float64)
    vby = np.asarray(rec["vby"], dtype=np.float64)
    lag = np.asarray(rec["lag"], dtype=np.int64)
    n = comp.shape[0]

    cmd = np.array([_cmd_speed(a) for a in rec["action"]], dtype=np.float64)
    meas = np.hypot(vbx, vby)

    # --- gimbal servoing evidence (the mechanism behind "pointing_lost")
    # The student commands the gimbal yaw angle with a[3] (normalised to +/- 250 deg).
    # The policy reacts to the image of step t-1, whose marker bearing is err_yaw[t-1],
    # with the gimbal command change cmd(t) - cmd(t-1).  If the policy were servoing the
    # marker correctly, the sign of that change would match the sign of the bearing.
    ey = np.asarray(rec.get("err_yaw_deg", []), dtype=np.float64)
    ep = np.asarray(rec.get("err_pitch_deg", []), dtype=np.float64)
    gimbal_cmd = np.array([float(a[3]) * GYAW_LIM_DEG for a in rec["action"]], dtype=np.float64)
    d_cmd = np.diff(gimbal_cmd, prepend=gimbal_cmd[0])
    ey_prev = np.concatenate([[np.nan], ey[:-1]]) if ey.size else np.full(n, np.nan)
    servo_valid = (np.isfinite(ey_prev) & (np.abs(ey_prev) > GIMBAL_OFF_DEG)
                    & (np.abs(ey_prev) < GIMBAL_BRANCH_DEG))
    servo_toward = np.sign(d_cmd) == np.sign(ey_prev)
    n_servo_valid = int(servo_valid.sum())
    n_servo_toward = int((servo_toward & servo_valid).sum())
    gimbal_track_correct_frac = (n_servo_toward / n_servo_valid) if n_servo_valid else None
    valid_ey = ey[np.isfinite(ey)]
    frac_target_behind = float(np.mean(np.abs(valid_ey) > BEHIND_DEG)) if valid_ey.size else None
    frac_gimbal_saturated = float(np.mean([abs(float(a[3])) > 0.95 for a in rec["action"]]))

    # --- is the commanded gimbal angle the one that would point at the marker?
    # The camera has no yaw offset relative to the gimbal yaw link (its optical axis is only
    # tilted 10 deg down), so the gimbal yaw that puts the marker on the optical axis is
    # measured_yaw + err_yaw.  `gimbal_cmd_deg` is the command the env really applied this step
    # (action delay + 27 deg/step rate limit already included), `gimbal_actual_deg` the joint.
    gimbal_actual = np.asarray(rec.get("gimbal_actual_deg", []), dtype=np.float64)
    gimbal_applied = np.asarray(rec.get("gimbal_cmd_deg", []), dtype=np.float64)
    if gimbal_actual.size == n and gimbal_applied.size == n:
        desired_gyaw = _wrap_deg(gimbal_actual + ey)
        cmd_vs_desired = _wrap_deg(gimbal_applied - desired_gyaw)
        gimbal_follow_err = _wrap_deg(gimbal_actual - gimbal_applied)
    else:
        cmd_vs_desired = np.full(n, np.nan)
        gimbal_follow_err = np.full(n, np.nan)

    # --- blocked, lag-safe definition (primary): command from BLOCK_CMD_LAG steps earlier,
    #     and the raw condition must hold for BLOCK_PERSIST consecutive steps.
    raw = np.zeros(n, dtype=bool)
    for t in range(n):
        src = t - BLOCK_CMD_LAG
        if src < 0:
            continue  # no lag-safe command available yet
        raw[t] = (cmd[src] > CMD_MOVE_THRESH) and (meas[t] < MEAS_MOVE_THRESH)
    blocked = np.zeros(n, dtype=bool)
    for t in range(n):
        if t >= BLOCK_PERSIST - 1 and bool(raw[t - BLOCK_PERSIST + 1:t + 1].all()):
            blocked[t] = True

    # --- blocked, exact-lag cross-check: use the command the env really executed this step.
    raw_exact = np.zeros(n, dtype=bool)
    for t in range(n):
        src = t - int(lag[t])
        if src < 0:
            continue
        raw_exact[t] = (cmd[src] > CMD_MOVE_THRESH) and (meas[t] < MEAS_MOVE_THRESH)
    blocked_exact = np.zeros(n, dtype=bool)
    for t in range(n):
        if t >= BLOCK_PERSIST - 1 and bool(raw_exact[t - BLOCK_PERSIST + 1:t + 1].all()):
            blocked_exact[t] = True

    pointing_lost = comp > POINTING_LOST_DEG
    wall_contact = hit_wall.copy()
    labels = [_label(bool(pointing_lost[t]), bool(blocked[t]), bool(wall_contact[t]))
              for t in range(n)]

    # --- progress series, made continuous across episode resets (done -> lane.reset()).
    cum = np.zeros(n, dtype=np.float64)
    cum[0] = prog_raw[0]
    for t in range(1, n):
        base = 0.0 if done[t - 1] else prog_raw[t - 1]
        cum[t] = cum[t - 1] + (prog_raw[t] - base)
    n_resets = int(done.sum())

    # --- stall: last step at which progress advanced by more than STALL_PROGRESS_EPS since
    #     the previous such advance.
    anchor = cum[0]
    stall_step = 0
    for t in range(1, n):
        if cum[t] - anchor > STALL_PROGRESS_EPS:
            stall_step = t
            anchor = cum[t]
    stall_tail = n - 1 - stall_step
    stalled = stall_tail >= MIN_STALL_TAIL

    # --- decisive evidence around the stall
    pre = comp[max(0, stall_step - STALL_LOOKBACK):stall_step]
    lost_before_stall = bool(pre.size == STALL_LOOKBACK and bool(np.all(pre > POINTING_LOST_DEG)))
    any_lost_before_stall = bool(pre.size > 0 and bool(np.any(pre > POINTING_LOST_DEG)))
    blocking_before_stall = bool(
        (blocked + wall_contact)[max(0, stall_step - STALL_LOOKBACK):stall_step].any()
    )
    comp_err_at_stall = float(comp[stall_step])
    tail = slice(stall_step + 1, n)
    tail_len = max(0, n - (stall_step + 1))
    tail_speed = float(meas[tail].mean()) if tail_len else 0.0
    tail_cmd = float(cmd[tail].mean()) if tail_len else 0.0
    tail_blocked_frac = float(blocked[tail].mean()) if tail_len else 0.0
    tail_wall_frac = float(wall_contact[tail].mean()) if tail_len else 0.0
    tail_lost_frac = float(pointing_lost[tail].mean()) if tail_len else 0.0
    tail_blocking = bool((blocked[tail].any() or wall_contact[tail].any())) if tail_len else False
    idle_stall = bool(stalled and (not lost_before_stall) and comp_err_at_stall <= POINTING_LOST_DEG
                      and tail_speed < MEAS_MOVE_THRESH and not tail_blocking)

    if not stalled:
        verdict = "no_failure"
    elif lost_before_stall:
        verdict = "lost_first"
    elif (comp_err_at_stall <= POINTING_LOST_DEG and tail_speed < MEAS_MOVE_THRESH
          and tail_blocking):
        verdict = "stuck_first"
    else:
        verdict = "mixed"

    # --- first failure
    first_failure_step = None
    first_failure_label = None
    first_failure_flags = None
    for t in range(n):
        if labels[t] != "track":
            first_failure_step = int(t)
            first_failure_label = labels[t]
            first_failure_flags = {
                "pointing_lost": bool(pointing_lost[t]),
                "blocked": bool(blocked[t]),
                "wall_contact": bool(wall_contact[t]),
            }
            break

    label_hist = Counter(labels)
    flag_hist = {
        "pointing_lost": int(pointing_lost.sum()),
        "blocked": int(blocked.sum()),
        "wall_contact": int(wall_contact.sum()),
        "blocked_exact_lag": int(blocked_exact.sum()),
    }

    # --- cross-tab input: was the robot already lost when it first hit a wall?
    wall_steps = np.flatnonzero(wall_contact)
    first_wall_step = int(wall_steps[0]) if wall_steps.size else None
    wall_crosstab = None
    if first_wall_step is not None:
        pre_wall = comp[max(0, first_wall_step - STALL_LOOKBACK):first_wall_step]
        enough = bool(pre_wall.size == STALL_LOOKBACK)
        wall_crosstab = {
            "first_wall_step": first_wall_step,
            "sufficient_history": enough,
            "lost_all_5_before": bool(enough and bool(np.all(pre_wall > POINTING_LOST_DEG))),
            "lost_any_5_before": bool(pre_wall.size > 0 and bool(np.any(pre_wall > POINTING_LOST_DEG))),
            "comp_err_mean_5_before_deg": round(float(pre_wall.mean()), 3) if pre_wall.size else None,
            "comp_err_at_first_wall_deg": round(float(comp[first_wall_step]), 3),
        }

    # --- cross-tab phase B: the first wall contact that happened while the robot was still
    #     able to see the marker (comp_err <= 25 deg at the contact step).
    wall_steps = np.flatnonzero(wall_contact)
    tracking_wall_steps = (wall_steps[comp[wall_steps] <= POINTING_LOST_DEG]
                           if wall_steps.size else np.array([], dtype=int))
    first_wall_tracking_step = int(tracking_wall_steps[0]) if tracking_wall_steps.size else None
    wall_crosstab_tracking = None
    if first_wall_tracking_step is not None:
        pre_wt = comp[max(0, first_wall_tracking_step - STALL_LOOKBACK):first_wall_tracking_step]
        wall_crosstab_tracking = {
            "first_wall_while_tracking_step": first_wall_tracking_step,
            "sufficient_history": bool(pre_wt.size == STALL_LOOKBACK),
            "lost_all_5_before": bool(pre_wt.size == STALL_LOOKBACK
                                      and bool(np.all(pre_wt > POINTING_LOST_DEG))),
            "comp_err_mean_5_before_deg": round(float(pre_wt.mean()), 3) if pre_wt.size else None,
            "comp_err_at_wall_deg": round(float(comp[first_wall_tracking_step]), 3),
        }
    wall_steps_while_lost = int((wall_contact & pointing_lost).sum())
    wall_steps_while_tracking = int((wall_contact & ~pointing_lost).sum())

    # --- sustained vision loss: the earliest step from which the pointing error never
    #     returns below the threshold (the loss is permanent for the rest of the run).
    sustained_loss_onset_step = None
    for t in range(n - 1, -1, -1):
        if comp[t] > POINTING_LOST_DEG:
            sustained_loss_onset_step = t
        else:
            break
    longest_lost_run = 0
    longest_lost_run_start = None
    run = 0
    run_start = None
    for t in range(n):
        if pointing_lost[t]:
            if run == 0:
                run_start = t
            run += 1
            if run > longest_lost_run:
                longest_lost_run = run
                longest_lost_run_start = run_start
        else:
            run = 0

    def _phase_stats(sl: slice) -> dict | None:
        if sl.start >= sl.stop:
            return None
        prog_before = float(cum[sl.start - 1]) if sl.start > 0 else 0.0
        cvd = np.abs(cmd_vs_desired[sl])
        cvd = cvd[np.isfinite(cvd)]
        gfe = np.abs(gimbal_follow_err[sl])
        gfe = gfe[np.isfinite(gfe)]
        return {
            "steps": int(sl.stop - sl.start),
            "mean_comp_err_deg": round(float(comp[sl].mean()), 3),
            "frac_pointing_lost": round(float(pointing_lost[sl].mean()), 4),
            "frac_blocked": round(float(blocked[sl].mean()), 4),
            "frac_wall_contact": round(float(wall_contact[sl].mean()), 4),
            "mean_cmd_speed": round(float(cmd[sl].mean()), 4),
            "mean_meas_speed": round(float(meas[sl].mean()), 4),
            "progress_gained_m": round(float(cum[sl.stop - 1] - prog_before), 4),
            "mean_abs_cmd_vs_desired_deg": round(float(cvd.mean()), 3) if cvd.size else None,
            "frac_cmd_vs_desired_gt45deg": round(float((cvd > 45.0).mean()), 4) if cvd.size else None,
            "mean_abs_gimbal_follow_err_deg": round(float(gfe.mean()), 3) if gfe.size else None,
            "mean_gimbal_cmd_deg": round(float(np.nanmean(gimbal_applied[sl])), 3)
            if np.isfinite(gimbal_applied[sl]).any() else None,
        }

    if sustained_loss_onset_step is None:
        phase_tracking = _phase_stats(slice(0, n))
        phase_lost = None
    else:
        phase_tracking = _phase_stats(slice(0, sustained_loss_onset_step))
        phase_lost = _phase_stats(slice(sustained_loss_onset_step, n))

    out = {
        "scene_id": scene_id,
        "lane": lane_index,
        "steps": n,
        "resets": n_resets,
        "action_lag_steps": sorted({int(v) for v in lag.tolist()}),
        "first_failure_step": first_failure_step,
        "first_failure_label": first_failure_label,
        "first_failure_flags": first_failure_flags,
        "label_hist": {k: int(label_hist.get(k, 0)) for k in LABELS},
        "flag_hist": flag_hist,
        "stall_step": int(stall_step),
        "stall_tail_steps": int(stall_tail),
        "progress_at_stall": round(float(cum[stall_step]), 4),
        "progress_total": round(float(cum[-1]), 4),
        "progress_total_m": round(float(cum[-1]), 4),
        "progress_max_raw_m": round(float(prog_raw.max()), 4),
        "comp_err_at_stall_deg": round(comp_err_at_stall, 3),
        "comp_err_mean_pre_stall5_deg": round(float(pre.mean()), 3) if pre.size else None,
        "comp_err_mean_first60_deg": round(float(comp[:WINDOW_STEPS].mean()), 3),
        "comp_err_mean_last60_deg": round(float(comp[-WINDOW_STEPS:].mean()), 3),
        "comp_err_mean_deg": round(float(comp.mean()), 3),
        "comp_err_max_deg": round(float(comp.max()), 3),
        "final_comp_err_deg": round(float(comp[-1]), 3),
        "wall_hit_steps": int(wall_contact.sum()),
        "lost_before_stall": lost_before_stall,
        "any_lost_before_stall": any_lost_before_stall,
        "blocking_before_stall": blocking_before_stall,
        "stall_tail_mean_speed": round(tail_speed, 4),
        "stall_tail_mean_cmd_speed": round(tail_cmd, 4),
        "stall_tail_blocked_frac": round(tail_blocked_frac, 4),
        "stall_tail_wall_frac": round(tail_wall_frac, 4),
        "stall_tail_pointing_lost_frac": round(tail_lost_frac, 4),
        "idle_stall": idle_stall,
        "verdict": verdict,
        "first_wall_crosstab": wall_crosstab,
        "first_wall_while_tracking_crosstab": wall_crosstab_tracking,
        "wall_steps_while_pointing_lost": wall_steps_while_lost,
        "wall_steps_while_tracking": wall_steps_while_tracking,
        "frac_steps_pointing_lost": round(float(pointing_lost.mean()), 4),
        "sustained_loss_onset_step": sustained_loss_onset_step,
        "longest_lost_run_steps": int(longest_lost_run),
        "longest_lost_run_start_step": longest_lost_run_start,
        "phase_tracking": phase_tracking,
        "phase_lost": phase_lost,
        "gimbal_track_correct_frac": (round(gimbal_track_correct_frac, 4)
                                      if gimbal_track_correct_frac is not None else None),
        "gimbal_servo_samples": n_servo_valid,
        "gimbal_servo_toward_marker": n_servo_toward,
        "frac_target_behind": (round(frac_target_behind, 4)
                               if frac_target_behind is not None else None),
        "frac_gimbal_cmd_saturated": round(frac_gimbal_saturated, 4),
        "mean_abs_cmd_vs_desired_deg": (round(_nanmean(np.abs(cmd_vs_desired)), 3)
                                        if _nanmean(np.abs(cmd_vs_desired)) is not None else None),
        "frac_cmd_vs_desired_gt45deg": round(float(np.nanmean(np.abs(cmd_vs_desired) > 45.0)), 4)
        if np.isfinite(cmd_vs_desired).any() else None,
        "mean_abs_gimbal_follow_err_deg": (round(_nanmean(np.abs(gimbal_follow_err)), 3)
                                           if _nanmean(np.abs(gimbal_follow_err)) is not None
                                           else None),
        "mean_abs_err_yaw_deg": (round(float(np.abs(valid_ey).mean()), 3)
                                 if valid_ey.size else None),
        "mean_cmd_speed": round(float(cmd.mean()), 4),
        "mean_meas_speed": round(float(meas.mean()), 4),
    }
    series = {
        "comp_err_deg": comp, "cmd_speed": cmd, "meas_speed": meas,
        "progress_m": cum, "pointing_lost": pointing_lost, "blocked": blocked,
        "blocked_exact": blocked_exact, "wall_contact": wall_contact, "labels": labels,
        "err_yaw_deg": ey, "servo_valid": servo_valid, "servo_toward": servo_toward,
        "cmd_vs_desired": cmd_vs_desired, "gimbal_follow_err": gimbal_follow_err,
        "gimbal_cmd_deg": gimbal_applied, "gimbal_actual_deg": gimbal_actual,
    }
    return {"report": out, "series": series}


def _verdict_block(lanes: list[dict]) -> dict:
    counts = Counter(l["verdict"] for l in lanes)
    n = max(1, len(lanes))
    return {
        "n_lanes": len(lanes),
        "counts": {k: int(counts.get(k, 0)) for k in VERDICTS},
        "shares": {k: round(counts.get(k, 0) / n, 4) for k in VERDICTS},
    }


def _crosstab_block(lanes: list[dict]) -> dict:
    with_wall = [l for l in lanes if l["first_wall_crosstab"] is not None]
    enough = [l for l in with_wall if l["first_wall_crosstab"]["sufficient_history"]]
    lost_all = [l for l in enough if l["first_wall_crosstab"]["lost_all_5_before"]]
    lost_any = [l for l in enough if l["first_wall_crosstab"]["lost_any_5_before"]]
    with_wall_tracking = [l for l in lanes
                           if l.get("first_wall_while_tracking_crosstab") is not None]
    wall_steps_lost = int(sum(l.get("wall_steps_while_pointing_lost", 0) for l in lanes))
    wall_steps_tracking = int(sum(l.get("wall_steps_while_tracking", 0) for l in lanes))
    wall_steps_total = wall_steps_lost + wall_steps_tracking
    return {
        "n_lanes": len(lanes),
        "n_lanes_hit_wall": len(with_wall),
        "n_insufficient_history": len(with_wall) - len(enough),
        "n_lost_all_5_steps_before_first_wall": len(lost_all),
        "n_lost_any_of_5_steps_before_first_wall": len(lost_any),
        "frac_lost_all_5_before_first_wall": round(len(lost_all) / len(enough), 4) if enough else None,
        "frac_lost_any_5_before_first_wall": round(len(lost_any) / len(enough), 4) if enough else None,
        "median_first_wall_step": (
            float(np.median([l["first_wall_crosstab"]["first_wall_step"] for l in with_wall]))
            if with_wall else None
        ),
        "phase_b_n_lanes_with_wall_hit_while_tracking": len(with_wall_tracking),
        "phase_b_frac_lanes": (round(len(with_wall_tracking) / max(1, len(lanes)), 4)
                               if lanes else None),
        "wall_contact_steps_while_pointing_lost": wall_steps_lost,
        "wall_contact_steps_while_tracking": wall_steps_tracking,
        "frac_wall_contact_steps_while_pointing_lost": (
            round(wall_steps_lost / wall_steps_total, 4) if wall_steps_total else None),
    }


def _aggregate(lanes: list[dict]) -> dict:
    label_hist = Counter()
    flag_hist = Counter()
    for l in lanes:
        for k, v in l["label_hist"].items():
            label_hist[k] += v
        for k, v in l["flag_hist"].items():
            flag_hist[k] += v
    fails = [l["first_failure_step"] for l in lanes if l["first_failure_step"] is not None]
    stalls = [l["stall_step"] for l in lanes]
    total_steps = sum(l["steps"] for l in lanes)
    return {
        "n_lanes": len(lanes),
        "total_lane_steps": int(total_steps),
        "verdicts": _verdict_block(lanes),
        "label_hist": {k: int(label_hist.get(k, 0)) for k in LABELS},
        "label_frac": {k: round(label_hist.get(k, 0) / max(1, total_steps), 4) for k in LABELS},
        "flag_hist": {k: int(v) for k, v in flag_hist.items()},
        "n_lanes_with_failure": len(fails),
        "median_time_to_first_failure_steps": float(np.median(fails)) if fails else None,
        "mean_time_to_first_failure_steps": round(float(np.mean(fails)), 3) if fails else None,
        "median_stall_step": float(np.median(stalls)) if stalls else None,
        "median_stall_tail_steps": float(np.median([l["stall_tail_steps"] for l in lanes])),
        "n_idle_stall": int(sum(1 for l in lanes if l["idle_stall"])),
        "progress_mean_m": round(float(np.mean([l["progress_total_m"] for l in lanes])), 3),
        "progress_min_m": round(float(np.min([l["progress_total_m"] for l in lanes])), 3),
        "comp_err_mean_deg": round(float(np.mean([l["comp_err_mean_deg"] for l in lanes])), 3)
        if lanes else None,
        "wall_hit_steps": int(sum(l["wall_hit_steps"] for l in lanes)),
        "first_wall_crosstab": _crosstab_block(lanes),
        "n_lanes_sustained_lost_to_end": int(sum(1 for l in lanes
                                                 if l.get("sustained_loss_onset_step") is not None)),
        "frac_lanes_sustained_lost_to_end": round(
            sum(1 for l in lanes if l.get("sustained_loss_onset_step") is not None)
            / max(1, len(lanes)), 4),
        "median_sustained_loss_onset_step": (
            float(np.median([l["sustained_loss_onset_step"] for l in lanes
                             if l.get("sustained_loss_onset_step") is not None]))
            if any(l.get("sustained_loss_onset_step") is not None for l in lanes) else None),
        "frac_steps_pointing_lost": round(
            sum(l.get("frac_steps_pointing_lost", 0.0) * l["steps"] for l in lanes)
            / max(1, total_steps), 4),
        "frac_steps_target_behind": (
            round(float(np.mean([l["frac_target_behind"] for l in lanes
                                 if l.get("frac_target_behind") is not None])), 4)
            if any(l.get("frac_target_behind") is not None for l in lanes) else None),
        "gimbal_servo_samples": int(sum(l.get("gimbal_servo_samples", 0) for l in lanes)),
        "gimbal_servo_toward_marker": int(sum(l.get("gimbal_servo_toward_marker", 0)
                                              for l in lanes)),
        "gimbal_track_correct_frac": (
            round(sum(l.get("gimbal_servo_toward_marker", 0) for l in lanes)
                  / max(1, sum(l.get("gimbal_servo_samples", 0) for l in lanes)), 4)),
        "frac_gimbal_cmd_saturated": (
            round(float(np.mean([l.get("frac_gimbal_cmd_saturated", 0.0) for l in lanes])), 4)
            if lanes else None),
        # pooled (step-weighted) means of the gimbal command-vs-desired and follow errors
        "mean_abs_cmd_vs_desired_deg": _weighted_mean(
            [(l.get("mean_abs_cmd_vs_desired_deg"), l["steps"]) for l in lanes]),
        "frac_cmd_vs_desired_gt45deg": _weighted_mean(
            [(l.get("frac_cmd_vs_desired_gt45deg"), l["steps"]) for l in lanes]),
        "mean_abs_gimbal_follow_err_deg": _weighted_mean(
            [(l.get("mean_abs_gimbal_follow_err_deg"), l["steps"]) for l in lanes]),
    }


def _weighted_mean(pairs: list[tuple]) -> float | None:
    """Step-weighted mean of per-lane values, skipping lanes that have none."""
    num = 0.0
    den = 0.0
    for val, w in pairs:
        if val is None:
            continue
        num += float(val) * float(w)
        den += float(w)
    return round(num / den, 4) if den > 0 else None


def _time_series(series_list: list[dict], steps: int) -> dict:
    """Population means / label fractions per step over a list of lane series."""
    n = len(series_list)
    comp = np.stack([s["comp_err_deg"] for s in series_list], axis=0)
    cmd = np.stack([s["cmd_speed"] for s in series_list], axis=0)
    meas = np.stack([s["meas_speed"] for s in series_list], axis=0)
    prog = np.stack([s["progress_m"] for s in series_list], axis=0)
    lab = np.array([s["labels"] for s in series_list], dtype=object)
    lost_flag = np.stack([s["pointing_lost"] for s in series_list], axis=0)
    ey = np.stack([s["err_yaw_deg"] for s in series_list], axis=0)
    servo_valid = np.stack([s["servo_valid"] for s in series_list], axis=0)
    servo_toward = np.stack([s["servo_toward"] for s in series_list], axis=0)
    cvd = np.stack([s["cmd_vs_desired"] for s in series_list], axis=0)
    gfe = np.stack([s["gimbal_follow_err"] for s in series_list], axis=0)
    gcmd = np.stack([s["gimbal_cmd_deg"] for s in series_list], axis=0)
    with np.errstate(invalid="ignore"):
        mean_abs_ey = np.nanmean(np.abs(ey), axis=0)
        mean_abs_cvd = np.nanmean(np.abs(cvd), axis=0)
        mean_abs_gfe = np.nanmean(np.abs(gfe), axis=0)
        mean_gcmd = np.nanmean(gcmd, axis=0)
    out = {
        "step": list(range(steps)),
        "n_lanes": n,
        "mean_comp_err_deg": [round(float(v), 3) for v in comp.mean(axis=0)],
        "mean_abs_err_yaw_deg": [round(float(v), 3) if np.isfinite(v) else None
                                 for v in mean_abs_ey],
        "mean_cmd_speed": [round(float(v), 4) for v in cmd.mean(axis=0)],
        "mean_meas_speed": [round(float(v), 4) for v in meas.mean(axis=0)],
        "mean_progress_m": [round(float(v), 4) for v in prog.mean(axis=0)],
        "frac_flag_pointing_lost": [round(float(v), 4) for v in lost_flag.mean(axis=0)],
        "mean_abs_cmd_vs_desired_deg": [round(float(v), 3) if np.isfinite(v) else None
                                        for v in mean_abs_cvd],
        "mean_abs_gimbal_follow_err_deg": [round(float(v), 3) if np.isfinite(v) else None
                                           for v in mean_abs_gfe],
        "mean_gimbal_cmd_deg": [round(float(v), 3) if np.isfinite(v) else None
                                for v in mean_gcmd],
        "frac_target_behind": [
            round(float((np.abs(ey[:, t]) > BEHIND_DEG).sum()
                        / max(1, int(np.isfinite(ey[:, t]).sum()))), 4)
            if int(np.isfinite(ey[:, t]).sum()) else None
            for t in range(steps)
        ],
        "frac_gimbal_cmd_toward_marker": [
            round(float((servo_toward[:, t] & servo_valid[:, t]).sum()
                        / max(1, int(servo_valid[:, t].sum()))), 4)
            if int(servo_valid[:, t].sum()) else None
            for t in range(steps)
        ],
        "n_gimbal_servo_samples": [int(servo_valid[:, t].sum()) for t in range(steps)],
    }
    for name in LABELS:
        frac = [(lab[:, t] == name).mean() for t in range(steps)]
        out[f"frac_{name}"] = [round(float(v), 4) for v in frac]
    return out


# ------------------------------------------------------------------------- plotting
def write_png(path: Path, overall_ts: dict, per_scene_ts: dict[str, dict],
              verdicts_overall: dict, verdicts_per_scene: dict[str, dict]) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"[diag] matplotlib unavailable ({exc!r}); PNG skipped", flush=True)
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = overall_ts["step"]
    fig, axes_grid = plt.subplots(2, 3, figsize=(21, 9))
    axes = [axes_grid[0][0], axes_grid[0][1], axes_grid[0][2],
            axes_grid[1][0], axes_grid[1][1], axes_grid[1][2]]

    ax = axes[0]
    ax.plot(steps, overall_ts["mean_comp_err_deg"], color="black", lw=2.0, label="all lanes")
    for key, ts in per_scene_ts.items():
        ax.plot(ts["step"], ts["mean_comp_err_deg"], lw=1.2, alpha=0.8, label=key)
    ax.axhline(POINTING_LOST_DEG, color="tab:red", ls="--", lw=1.0, label="25 deg (lost)")
    ax.set_xlabel("control step")
    ax.set_ylabel("mean comp_err (deg)")
    ax.set_title("(a) population-mean pointing error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    colors = {"track": "tab:green", "pointing_lost": "tab:orange",
              "blocked": "tab:blue", "wall_contact": "tab:red"}
    bottom = np.zeros(len(steps))
    for name in ("track", "pointing_lost", "blocked", "wall_contact"):
        vals = np.asarray(overall_ts[f"frac_{name}"], dtype=float)
        ax.fill_between(steps, bottom, bottom + vals, color=colors[name], label=name, alpha=0.85)
        bottom = bottom + vals
    ax.set_ylim(0, 1)
    ax.set_xlabel("control step")
    ax.set_ylabel("fraction of lanes")
    ax.set_title("(b) primary label fractions (all lanes)")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[2]
    groups = ["overall"] + list(verdicts_per_scene.keys())
    width = 0.8 / len(groups)
    xs = np.arange(len(VERDICTS))
    for gi, g in enumerate(groups):
        block = verdicts_overall if g == "overall" else verdicts_per_scene[g]
        shares = [block["shares"][v] for v in VERDICTS]
        ax.bar(xs + gi * width - 0.4 + width / 2, shares, width=width, label=g)
    ax.set_xticks(xs)
    ax.set_xticklabels(VERDICTS, rotation=20, ha="right")
    ax.set_ylabel("share of lanes")
    ax.set_title("(c) verdict shares")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    # (d) mechanism of the loss: marker bearing and gimbal servoing behaviour.
    ax = axes[3]
    ey = [v for v in overall_ts.get("mean_abs_err_yaw_deg", []) if v is not None]
    if ey:
        ax.plot(steps[:len(ey)], ey, color="tab:purple", lw=1.8, label="mean |yaw error| (deg)")
    ax.axhline(POINTING_LOST_DEG, color="tab:red", ls="--", lw=1.0, label="25 deg (lost)")
    ax.set_xlabel("control step")
    ax.set_ylabel("mean |marker yaw error| (deg)", color="tab:purple")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    toward = overall_ts.get("frac_gimbal_cmd_toward_marker", [])
    pairs = [(s, v) for s, v in zip(steps, toward) if v is not None]
    if pairs:
        ax2.plot([p[0] for p in pairs], [p[1] for p in pairs], color="tab:green", lw=1.5,
                 label="gimbal cmd toward marker")
    behind = overall_ts.get("frac_target_behind", [])
    pairs_b = [(s, v) for s, v in zip(steps, behind) if v is not None]
    if pairs_b:
        ax2.plot([p[0] for p in pairs_b], [p[1] for p in pairs_b], color="tab:blue", lw=1.2,
                 ls=":", label="marker behind camera")
    ax2.set_ylabel("fraction", color="tab:green")
    ax2.set_ylim(0, 1)
    ax.set_title("(d) marker bearing and gimbal servoing")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="upper left")

    # (e) who is at fault: the gimbal actuator or the policy that commands it.
    ax = axes[4]
    cvd = [v for v in overall_ts.get("mean_abs_cmd_vs_desired_deg", []) if v is not None]
    if cvd:
        ax.plot(steps[:len(cvd)], cvd, color="tab:red", lw=1.8,
                label="applied gimbal cmd vs the angle that would centre the marker")
    gfe = [v for v in overall_ts.get("mean_abs_gimbal_follow_err_deg", []) if v is not None]
    if gfe:
        ax.plot(steps[:len(gfe)], gfe, color="tab:blue", lw=1.8,
                label="gimbal joint vs its own command (actuator error)")
    ax.set_yscale("log")
    ax.set_xlabel("control step")
    ax.set_ylabel("mean |angle error| (deg)")
    ax.set_title("(e) the policy stops aiming the camera")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3, which="both")

    # (f) commanded vs measured body speed: the "told to move, did not move" evidence.
    ax = axes[5]
    ax.plot(steps, overall_ts["mean_cmd_speed"], color="tab:blue", lw=1.6,
            label="mean commanded speed (m/s)")
    ax.plot(steps, overall_ts["mean_meas_speed"], color="tab:orange", lw=1.6,
            label="mean measured speed (m/s)")
    ax.axhline(MEAS_MOVE_THRESH, color="tab:red", ls="--", lw=1.0,
               label=f"{MEAS_MOVE_THRESH} m/s (not moving)")
    ax2 = ax.twinx()
    blk = overall_ts.get("frac_blocked", [])
    pairs_blk = [(s, v) for s, v in zip(steps, blk) if v is not None]
    if pairs_blk:
        ax2.plot([p[0] for p in pairs_blk], [p[1] for p in pairs_blk], color="tab:green",
                 lw=1.4, label="fraction of lanes blocked")
    ax2.set_ylabel("fraction of lanes", color="tab:green")
    ax2.set_ylim(0, 1)
    ax.set_xlabel("control step")
    ax.set_ylabel("speed (m/s)")
    ax.set_title("(f) commanded vs measured speed")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


# ----------------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    if args.fovy_override and args.fovy_override > 0:
        os.environ["ROBOMASTER_FOVY_OVERRIDE"] = str(args.fovy_override)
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

    baseline = None
    if BASELINE_REPORT.exists():
        try:
            baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[diag] baseline report unreadable: {exc!r}", flush=True)

    scenes: dict[str, dict] = {}
    all_lane_reports: list[dict] = []
    all_series: list[dict] = []
    per_scene_ts: dict[str, dict] = {}
    verdicts_per_scene: dict[str, dict] = {}

    t_start = time.time()
    for sid in args.scenes:
        print(f"[diag] rolling out scene {sid} "
              f"(envs={args.num_envs}, steps={args.steps}, seed={args.seed}) ...", flush=True)
        raw = rollout_scene(sid, args, dev, encoder, student)
        lane_reports, lane_series = [], []
        for i, rec in enumerate(raw["lanes"]):
            res = analyze_lane(rec, i, sid)
            lane_reports.append(res["report"])
            lane_series.append(res["series"])
        ts = _time_series(lane_series, args.steps)
        per_scene_ts[f"s{sid}"] = ts
        agg = _aggregate(lane_reports)
        verdicts_per_scene[f"s{sid}"] = agg["verdicts"]
        scenes[f"s{sid}"] = {
            "scene_id": sid,
            "num_envs": raw["num_envs"],
            "steps": raw["steps"],
            "lanes": lane_reports,
            "aggregate": agg,
            "time_series": ts,
        }
        all_lane_reports.extend(lane_reports)
        all_series.extend(lane_series)
        print(f"[diag] scene {sid} done in {time.time() - t_start:.1f}s", flush=True)

    overall_ts = _time_series(all_series, args.steps) if all_series else {}
    overall_agg = _aggregate(all_lane_reports)

    png_path = None
    if overall_ts:
        png_path = write_png(Path(args.out_png), overall_ts, per_scene_ts,
                             overall_agg["verdicts"], verdicts_per_scene)

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "wall_clock_s": round(time.time() - t_start, 1),
        "config": {
            **{k: v for k, v in vars(args).items()},
            "fovy_override_env": os.environ.get("ROBOMASTER_FOVY_OVERRIDE"),
        },
        "definitions": {
            "pointing_lost": f'info["comp_err_deg"] > {POINTING_LOST_DEG} deg '
                             "(gimbal/camera axis vs target marker)",
            "blocked": f"lag-safe commanded speed (command issued {BLOCK_CMD_LAG} steps earlier, "
                       f"scaled by phys_rl_env._scale_action) > {CMD_MOVE_THRESH} m/s AND measured "
                       f"speed hypot(info['vbx'], info['vby']) < {MEAS_MOVE_THRESH} m/s, held for "
                       f">= {BLOCK_PERSIST} consecutive steps",
            "wall_contact": 'info["hit_wall"] (chassis vs wall/pillar/narrow/start-gate/mover geom)',
            "track": "none of the above",
            "primary_label_precedence": "wall_contact > blocked > pointing_lost > track",
            "stall_step": f"last step at which progress_m advanced by more than "
                          f"{STALL_PROGRESS_EPS} m since the previous such advance",
            "verdict_lost_first": f"stalled (>= {MIN_STALL_TAIL} steps without progress) AND "
                                  f"comp_err > {POINTING_LOST_DEG} deg at every one of the "
                                  f"{STALL_LOOKBACK} steps before the stall",
            "verdict_stuck_first": f"stalled AND NOT lost_first AND comp_err_at_stall <= "
                                   f"{POINTING_LOST_DEG} deg AND mean measured speed over the "
                                   f"stall tail < {MEAS_MOVE_THRESH} m/s AND at least one "
                                   "blocked/wall_contact step inside the stall tail",
            "verdict_mixed": "stalled but neither root cause is cleanly established "
                             "(e.g. pointing only degraded after the stall began, or the robot "
                             "stopped without any blocked/wall evidence)",
            "verdict_no_failure": f"not stalled (fewer than {MIN_STALL_TAIL} steps without "
                                  "progress at the end of the run)",
            "blocked_exact_lag": "cross-check flag using the command the env really executed "
                                 "(lane._cur_lag) instead of the fixed 3-step lag",
            "sustained_loss_onset_step": "earliest step from which comp_err_deg stays above "
                                        f"{POINTING_LOST_DEG} deg for the rest of the run",
            "phase_tracking / phase_lost": "the run split at sustained_loss_onset_step: before it "
                                           "the marker was still visible, after it the robot is "
                                           "blind",
            "gimbal_track_correct_frac": "share of off-axis steps (|yaw error| in "
                                          f"({GIMBAL_OFF_DEG}, {GIMBAL_BRANCH_DEG}) deg) where the "
                                          "sign of the commanded gimbal-yaw change matches the "
                                          "sign of the marker bearing, i.e. the policy servoed the "
                                          "gimbal toward the marker instead of away from it",
            "wall_crosstab_phase_b": "first wall contact that happened while the robot could still "
                                     "see the marker (comp_err <= "
                                     f"{POINTING_LOST_DEG} deg at the contact step)",
            "frac_target_behind": f"share of steps with |marker yaw error| > {BEHIND_DEG} deg "
                                  "(the marker is behind the camera)",
            "cmd_vs_desired_deg": "angular distance (deg, wrapped to (-180,180]) between the gimbal "
                                  "yaw command the env actually applied (action delay + 27 deg/step "
                                  "rate limit applied) and the gimbal yaw that would put the marker "
                                  "on the optical axis (measured yaw + marker yaw error)",
            "gimbal_follow_err_deg": "angular distance (deg) between the measured gimbal yaw joint "
                                     "and the applied gimbal command: how well the actuator itself "
                                     "follows the policy",
        },
        "baseline_reference": None if baseline is None else {
            "source": str(BASELINE_REPORT),
            "scenes": baseline.get("scenes"),
        },
        "scenes": scenes,
        "aggregate_overall": overall_agg,
        "time_series_overall": overall_ts,
        "png": png_path,
    }
    out_path = Path(args.out_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------- stdout summary
    print("\n================ FAILURE MODE SPLIT (v9 student, long horizon) ================")
    print(f"config: scenes={args.scenes} envs={args.num_envs} steps={args.steps} "
          f"seed={args.seed} fovy={os.environ.get('ROBOMASTER_FOVY_OVERRIDE')} "
          f"motor_dr={args.motor_dr} camera_dr={args.camera_dr} visual_dr={args.visual_dr} "
          f"sensor_dr={args.sensor_dr} bg_dr={args.bg_dr}")
    for key, sc in scenes.items():
        a = sc["aggregate"]
        v = a["verdicts"]
        print(f"\n[{key}] lanes={a['n_lanes']} progress_mean={a['progress_mean_m']} m "
              f"wall_hit_steps={a['wall_hit_steps']}")
        print(f"  verdicts: " + "  ".join(
            f"{k}={v['counts'][k]} ({v['shares'][k]:.0%})" for k in VERDICTS))
        print(f"  labels : " + "  ".join(
            f"{k}={a['label_hist'][k]} ({a['label_frac'][k]:.1%})" for k in LABELS))
        print(f"  flags  : " + "  ".join(f"{k}={val}" for k, val in a["flag_hist"].items()))
        print(f"  median time-to-first-failure = {a['median_time_to_first_failure_steps']} steps "
              f"(lanes with a failure: {a['n_lanes_with_failure']}/{a['n_lanes']})")
        ct = a["first_wall_crosstab"]
        print(f"  wall cross-tab: {ct['n_lanes_hit_wall']}/{ct['n_lanes']} lanes hit a wall; "
              f"{ct['n_lost_all_5_steps_before_first_wall']} were already lost for all 5 steps "
              f"before the first hit "
              f"(frac={ct['frac_lost_all_5_before_first_wall']}); "
              f"{ct['n_lost_any_of_5_steps_before_first_wall']} for at least one of them "
              f"(frac={ct['frac_lost_any_5_before_first_wall']}); "
              f"insufficient history={ct['n_insufficient_history']}")
        print(f"  wall contact steps: {ct['wall_contact_steps_while_pointing_lost']} while lost / "
              f"{ct['wall_contact_steps_while_tracking']} while still tracking "
              f"(frac lost = {ct['frac_wall_contact_steps_while_pointing_lost']}); lanes whose first "
              f"wall hit happened while tracking = "
              f"{ct['phase_b_n_lanes_with_wall_hit_while_tracking']}/{ct['n_lanes']}")
        print(f"  sustained vision loss to the end of the run: "
              f"{a['n_lanes_sustained_lost_to_end']}/{a['n_lanes']} lanes "
              f"(median onset step {a['median_sustained_loss_onset_step']}); "
              f"steps pointing_lost = {a['frac_steps_pointing_lost']:.1%}; "
              f"marker behind camera = {a['frac_steps_target_behind']}")
        print(f"  gimbal servoing: {a['gimbal_servo_toward_marker']}/{a['gimbal_servo_samples']} "
              f"off-axis steps commanded the gimbal toward the marker "
              f"({a['gimbal_track_correct_frac']:.1%}); saturated cmd = "
              f"{a['frac_gimbal_cmd_saturated']:.1%}")
        print(f"  applied gimbal command vs the angle that would centre the marker: "
              f"mean |err| = {a['mean_abs_cmd_vs_desired_deg']} deg, "
              f"share > 45 deg = {a['frac_cmd_vs_desired_gt45deg']}; "
              f"gimbal joint vs its own command: mean |err| = "
              f"{a['mean_abs_gimbal_follow_err_deg']} deg")
    a = overall_agg
    v = a["verdicts"]
    print("\n[OVERALL] lanes=%d  total lane-steps=%d" % (a["n_lanes"], a["total_lane_steps"]))
    print("  verdicts: " + "  ".join(
        f"{k}={v['counts'][k]} ({v['shares'][k]:.0%})" for k in VERDICTS))
    print("  labels : " + "  ".join(
        f"{k}={a['label_hist'][k]} ({a['label_frac'][k]:.1%})" for k in LABELS))
    print("  flags  : " + "  ".join(f"{k}={val}" for k, val in a["flag_hist"].items()))
    print(f"  median time-to-first-failure = {a['median_time_to_first_failure_steps']} steps")
    print(f"  median stall step = {a['median_stall_step']}, "
          f"median stall tail = {a['median_stall_tail_steps']} steps, "
          f"idle stalls = {a['n_idle_stall']}")
    ct = a["first_wall_crosstab"]
    print(f"  wall cross-tab: {ct['n_lanes_hit_wall']}/{ct['n_lanes']} lanes hit a wall; "
          f"frac already lost for all 5 steps before = {ct['frac_lost_all_5_before_first_wall']}; "
          f"frac lost in at least one of the 5 steps = {ct['frac_lost_any_5_before_first_wall']}")
    print(f"  wall contact steps: {ct['wall_contact_steps_while_pointing_lost']} while lost / "
          f"{ct['wall_contact_steps_while_tracking']} while still tracking "
          f"(frac lost = {ct['frac_wall_contact_steps_while_pointing_lost']})")
    print(f"  sustained vision loss to the end: {a['n_lanes_sustained_lost_to_end']}/{a['n_lanes']} "
          f"lanes (median onset {a['median_sustained_loss_onset_step']}); "
          f"gimbal commanded toward the marker in {a['gimbal_track_correct_frac']:.1%} of the "
          f"off-axis steps ({a['gimbal_servo_samples']} samples)")
    print(f"  applied gimbal command vs the angle that would centre the marker: "
          f"mean |err| = {a['mean_abs_cmd_vs_desired_deg']} deg, "
          f"share > 45 deg = {a['frac_cmd_vs_desired_gt45deg']}; "
          f"gimbal joint vs its own command: mean |err| = "
          f"{a['mean_abs_gimbal_follow_err_deg']} deg")
    print(f"\n[diag] report -> {out_path}")
    print(f"[diag] png    -> {png_path}")
    print(f"[diag] wall clock {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
