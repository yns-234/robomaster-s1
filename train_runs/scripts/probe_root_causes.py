"""Root-cause probes for the failure modes reported from the desktop screenshots.

Run:  python train_runs/scripts/probe_root_causes.py --out train_runs/root_causes.json

1. OPEN-LOOP DRIFT  Pure vx / vy / wz commands on a flat, wall-free floor. If the chassis
   yaws or slides with a pure translation command, the fault is in the physics/driver, not
   in the policy.
2. WHEEL TORQUE     Per-wheel normal force, surface mu, desired vs actual roller speed and
   Coulomb saturation. This is the simulation stand-in for "is the motor torque normal?".
3. MOVER DEAD ZONE  Commanded sinusoid vs realized slide-joint position of every moving
   obstacle: RMS / max error, stuck fraction, amplitude ratio, phase lag.
4. GIMBAL LAG       Yaw step response and tracking of a 540 deg/s ramp.
5. POLICY BIAS      v9 student on a flat wall-free floor, DR off, 16 lanes: sign of the
   lateral drift and the mean commanded vy / wz.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_sweep_v2 as EV  # noqa: E402  (sets up the repo import paths)

import phys_scenes_v2 as PS  # noqa: E402

TRAIN_RUNS = Path(r"D:\robomaster project\train_runs")
DEFAULT_STUDENT = TRAIN_RUNS / "student_v9_latency" / "student_best.pt"
DEFAULT_ENCODER = (TRAIN_RUNS.parent / "exports" / "robomaster_world_track"
                   / "appearance_encoder" / "encoder.pt")


# ───────────────────────────── helpers ─────────────────────────────
def strip_world_collisions(model: mujoco.MjModel) -> int:
    """Disable collisions for every geom that is neither the floor nor part of the robot.

    This is the "remove the walls" switch used by the probes: the robot keeps its own
    collision envelope, but walls, pillars, terrain blocks and movers stop interacting.
    """
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    robot_bodies = {base}
    changed = True
    while changed:
        changed = False
        for b in range(model.nbody):
            if int(model.body_parentid[b]) in robot_bodies and b not in robot_bodies:
                robot_bodies.add(b)
                changed = True
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    n = 0
    for g in range(model.ngeom):
        if g == floor or int(model.geom_bodyid[g]) in robot_bodies:
            continue
        model.geom_contype[g] = 0
        model.geom_conaffinity[g] = 0
        n += 1
    return n


def place_robot(model, data, meta, x: float, y: float, yaw: float) -> None:
    qa = meta["root_qadr"]
    data.qpos[qa + 0] = x
    data.qpos[qa + 1] = y
    data.qpos[qa + 2] = 0.0731
    data.qpos[qa + 3] = math.cos(0.5 * yaw)
    data.qpos[qa + 4] = 0.0
    data.qpos[qa + 5] = 0.0
    data.qpos[qa + 6] = math.sin(0.5 * yaw)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ───────────────────────────── 1+2. open-loop drift + wheel torque ─────────────────────────────
def probe_drift(cfg, steps: int = 300, x0: float = 9.0, y0: float = 9.0) -> dict:
    out: dict = {}
    for name, cmd in (("pure_vx", (0.30, 0.0, 0.0)),
                      ("pure_vy", (0.0, 0.20, 0.0)),
                      ("pure_wz", (0.0, 0.0, 0.80))):
        model, data, _track, meta = PS.build_scene_v2_model(cfg, attach_robot=True)
        n_stripped = strip_world_collisions(model)
        drv = meta["driver"]
        place_robot(model, data, meta, x0, y0, 0.0)
        st0 = drv.body_state(data)
        yaw = 0.0
        prev_yaw = st0["yaw"]
        diag_acc: dict[int, list] = {i: [] for i in range(4)}
        traj = []
        for _k in range(steps):
            for _ in range(PS.DECIMATION):
                diag: dict = {}
                drv.apply(data, cmd[0], cmd[1], cmd[2], diag=diag)
                mujoco.mj_step(model, data)
                for wi, d in diag.items():
                    diag_acc[wi].append(d)
            st = drv.body_state(data)
            yaw += wrap(st["yaw"] - prev_yaw)
            prev_yaw = st["yaw"]
            traj.append((st["x"], st["y"], yaw, st["vbx"], st["vby"], st["wbz"]))
        arr = np.asarray(traj, dtype=np.float64)
        # displacement expressed in the START body frame (x forward, y left)
        dx_w = arr[-1, 0] - st0["x"]
        dy_w = arr[-1, 1] - st0["y"]
        c, s = math.cos(-st0["yaw"]), math.sin(-st0["yaw"])
        fwd = c * dx_w - s * dy_w
        lat = s * dx_w + c * dy_w
        wheels = {}
        for wi, wn in enumerate(("fl", "fr", "rl", "rr")):
            rows = diag_acc[wi]
            if not rows:
                wheels[wn] = {"contact_frac": 0.0}
                continue
            fn = np.array([r["fn"] for r in rows])
            vdes = np.array([r["v_des"] for r in rows])
            vact = np.array([r["v_act"] for r in rows])
            frol = np.array([r["f_roller"] for r in rows])
            flim = np.array([r["f_limit"] for r in rows])
            sat = np.array([1.0 if r["saturated"] else 0.0 for r in rows])
            con = np.array([1.0 if r["contact"] else 0.0 for r in rows])
            wheels[wn] = {
                "contact_frac": round(float(con.mean()), 4),
                "fn_mean_N": round(float(fn.mean()), 3),
                "fn_min_N": round(float(fn.min()), 3),
                "mu_mean": round(float(np.mean([r["mu"] for r in rows])), 3),
                "roller_speed_err_mean_m_s": round(float((vdes - vact).mean()), 4),
                "traction_mean_N": round(float(frol.mean()), 3),
                "traction_limit_mean_N": round(float(flim.mean()), 3),
                "saturated_frac": round(float(sat.mean()), 4),
            }
        out[name] = {
            "cmd": {"vx": cmd[0], "vy": cmd[1], "wz": cmd[2]},
            "steps": steps,
            "seconds": round(steps * PS.CONTROL_DT, 2),
            "world_geoms_stripped": n_stripped,
            "yaw_drift_deg": round(math.degrees(yaw), 3),
            "forward_m": round(fwd, 3),
            "lateral_left_m": round(lat, 3),
            "realized_vx_mean": round(float(arr[:, 3].mean()), 4),
            "realized_vy_mean": round(float(arr[:, 4].mean()), 4),
            "realized_wz_mean": round(float(arr[:, 5].mean()), 4),
            "wheels": wheels,
        }
    return out


# ───────────────────────────── 3. mover dead zone ─────────────────────────────
def probe_movers(cfg, seconds: float = 20.0) -> dict:
    model, data, _track, meta = PS.build_scene_v2_model(cfg, attach_robot=False)
    specs = meta["mover_specs"]
    aids = meta["mover_aids"]
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"mover_{i}_j")
            for i in range(len(specs))]
    qadr = [int(model.jnt_qposadr[j]) for j in jids]
    vadr = [int(model.jnt_dofadr[j]) for j in jids]
    n = int(seconds / PS.SIM_DT)
    cmd_hist = np.zeros((n, len(specs)))
    pos_hist = np.zeros((n, len(specs)))
    vel_hist = np.zeros((n, len(specs)))
    for k in range(n):
        t = k * PS.SIM_DT
        for i, (aid, mv) in enumerate(zip(aids, specs, strict=True)):
            cmd_hist[k, i] = mv.amp * math.sin(2 * math.pi * mv.freq * t + mv.phase)
            data.ctrl[aid] = cmd_hist[k, i]
        mujoco.mj_step(model, data)
        for i in range(len(specs)):
            pos_hist[k, i] = float(data.qpos[qadr[i]])
            vel_hist[k, i] = float(data.qvel[vadr[i]])
    out: dict = {}
    for i, mv in enumerate(specs):
        err = pos_hist[:, i] - cmd_hist[:, i]
        v_cmd = np.gradient(cmd_hist[:, i], PS.SIM_DT)
        stuck = (np.abs(vel_hist[:, i]) < 0.005) & (np.abs(v_cmd) > 0.05)
        # phase lag from the fundamental component
        t = np.arange(n) * PS.SIM_DT
        w = 2 * math.pi * mv.freq
        a_c = 2.0 * np.mean(cmd_hist[:, i] * np.sin(w * t))
        b_c = 2.0 * np.mean(cmd_hist[:, i] * np.cos(w * t))
        a_r = 2.0 * np.mean(pos_hist[:, i] * np.sin(w * t))
        b_r = 2.0 * np.mean(pos_hist[:, i] * np.cos(w * t))
        ph_c = math.atan2(b_c, a_c)
        ph_r = math.atan2(b_r, a_r)
        amp_c = math.hypot(a_c, b_c)
        amp_r = math.hypot(a_r, b_r)
        out[f"mover_{i}"] = {
            "amp_cmd_m": round(float(mv.amp), 4),
            "freq_hz": round(float(mv.freq), 4),
            "mass_kg": round(float(mv.mass), 3),
            "tracking_rms_m": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "tracking_max_m": round(float(np.max(np.abs(err))), 4),
            "amp_realized_over_cmd": round(amp_r / max(amp_c, 1e-9), 4),
            "phase_lag_deg": round(math.degrees(wrap(ph_r - ph_c)), 2),
            "stuck_frac": round(float(stuck.mean()), 4),
            "peak_speed_cmd_m_s": round(float(np.max(np.abs(v_cmd))), 4),
            "peak_speed_realized_m_s": round(float(np.max(np.abs(vel_hist[:, i]))), 4),
        }
    return out


# ───────────────────────────── 4. gimbal lag ─────────────────────────────
def probe_gimbal(cfg) -> dict:
    model, data, _track, meta = PS.build_scene_v2_model(cfg, attach_robot=True)
    strip_world_collisions(model)
    drv = meta["driver"]
    aid = meta["gyaw_aid"]
    qadr = meta["gimbal_yaw_qadr"]
    vadr = meta["gimbal_yaw_vadr"]
    for _ in range(250):
        drv.apply(data, 0.0, 0.0, 0.0)
        mujoco.mj_step(model, data)
    target = math.radians(90.0)
    max_rate = 0.0
    t90 = None
    n = int(2.0 / PS.SIM_DT)
    for k in range(n):
        data.ctrl[aid] = target
        drv.apply(data, 0.0, 0.0, 0.0)
        mujoco.mj_step(model, data)
        ang = float(data.qpos[qadr])
        max_rate = max(max_rate, abs(float(data.qvel[vadr])))
        if t90 is None and ang >= 0.9 * target:
            t90 = k * PS.SIM_DT
    ss_err = target - float(data.qpos[qadr])
    # ramp at the policy's assumed 540 deg/s
    ramp_rate = math.radians(540.0)
    ang_cmd = 0.0
    lag = []
    n_r = int(0.3 / PS.SIM_DT)
    for _k in range(n_r):
        ang_cmd += ramp_rate * PS.SIM_DT
        data.ctrl[aid] = min(ang_cmd, math.radians(120.0))
        drv.apply(data, 0.0, 0.0, 0.0)
        mujoco.mj_step(model, data)
        lag.append(ang_cmd - float(data.qpos[qadr]))
    return {
        "step_target_deg": 90.0,
        "max_rate_deg_s": round(math.degrees(max_rate), 1),
        "t90_s": round(t90, 4) if t90 is not None else None,
        "steady_state_err_deg": round(math.degrees(ss_err), 3),
        "ramp_rate_deg_s": 540.0,
        "ramp_lag_mean_deg": round(math.degrees(float(np.mean(lag))), 2),
        "ramp_lag_max_deg": round(math.degrees(float(np.max(lag))), 2),
        "joint_damping": 0.5,
        "actuator_kp": 8.0,
        "actuator_forcerange": 5.0,
    }


# ───────────────────────────── 5. policy bias ─────────────────────────────
def probe_policy_bias(scene_id: int, steps: int, num_envs: int, device: str) -> dict:
    dev = torch.device(device)
    e_ckpt = torch.load(DEFAULT_ENCODER, map_location="cpu", weights_only=False)
    encoder = EV.AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).eval()
    encoder.load_state_dict(e_ckpt["state_dict"])
    s_ckpt = torch.load(DEFAULT_STUDENT, map_location="cpu", weights_only=False)
    student = EV.PhysVisionStudent(int(s_ckpt["proto_dim"]), int(s_ckpt["proprio_dim"]),
                                    int(s_ckpt["act_dim"])).eval()
    student.load_state_dict(s_ckpt["state_dict"])
    encoder = encoder.to(dev)
    student = student.to(dev)

    env = EV.SceneV2VecEnv(scene_id=scene_id, num_envs=num_envs, seed=2026,
                           render_camera=True, motor=None, camera=None)
    env = EV.V._attach(env, 1)
    stripped = [strip_world_collisions(ln.model) for ln in env.lanes]
    _obs = env.reset()
    for ln in env.lanes:
        EV._restore_lights(ln.model)
    protos = [EV.T._enroll_proto(ln, encoder, dev) for ln in env.lanes]

    start = []
    for ln in env.lanes:
        st = ln.driver.body_state(ln.data)
        s_now, d_now = ln.track.project(st["x"], st["y"])
        start.append({"s": s_now, "d": d_now, "yaw": st["yaw"]})
    acts_all = []
    with torch.no_grad():
        for _k in range(steps):
            rgbs = [ln.render_rgb() for ln in env.lanes]
            imgs = np.stack([r.transpose(2, 0, 1) for r in rgbs], axis=0)
            props = np.stack([ln.proprio_obs() for ln in env.lanes], axis=0)
            p_arr = np.stack(protos, axis=0)
            act = student(
                torch.from_numpy(imgs).to(dev, dtype=torch.float32) / 255.0,
                torch.from_numpy(p_arr).to(dev),
                torch.from_numpy(props).to(dev),
            ).cpu().numpy()
            acts_all.append(act.copy())
            _o, _r, _d, _i = env.step(act)
    acts = np.stack(acts_all, axis=0)  # steps x envs x 5
    lanes = []
    for i, ln in enumerate(env.lanes):
        st = ln.driver.body_state(ln.data)
        s_now, d_now = ln.track.project(st["x"], st["y"])
        a = acts[:, i, :]
        lanes.append({
            "lane": i,
            "d_start_m": round(float(start[i]["d"]), 4),
            "d_end_m": round(float(d_now), 4),
            "d_drift_m": round(float(d_now - start[i]["d"]), 4),
            "yaw_cmd_mean": round(float(a[:, 2].mean()), 4),
            "vy_cmd_mean": round(float(a[:, 1].mean()), 4),
            "vx_cmd_mean": round(float(a[:, 0].mean()), 4),
            "yaw_cmd_first30": round(float(a[:30, 2].mean()), 4),
            "vy_cmd_first30": round(float(a[:30, 1].mean()), 4),
            "final_yaw_deg": round(math.degrees(st["yaw"]), 2),
        })
    drift = np.array([ln["d_drift_m"] for ln in lanes])
    env.close()
    return {
        "scene_id": scene_id,
        "num_envs": num_envs,
        "steps": steps,
        "world_geoms_stripped_per_lane": stripped,
        "lanes": lanes,
        "left_drift_lanes": int(np.sum(drift > 0.02)),
        "right_drift_lanes": int(np.sum(drift < -0.02)),
        "mean_d_drift_m": round(float(drift.mean()), 4),
        "mean_vy_cmd": round(float(acts[:, :, 1].mean()), 4),
        "mean_wz_cmd": round(float(acts[:, :, 2].mean()), 4),
        "note": "positive d = left of the track centreline; world collisions stripped "
                "(flat floor, no walls, no movers), DR off",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", type=int, default=1)
    ap.add_argument("--drift-steps", type=int, default=300)
    ap.add_argument("--mover-seconds", type=float, default=20.0)
    ap.add_argument("--policy-steps", type=int, default=100)
    ap.add_argument("--policy-envs", type=int, default=16)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-policy", action="store_true")
    ap.add_argument("--out", default=str(TRAIN_RUNS / "root_causes.json"))
    args = ap.parse_args()

    cfg = PS.get_scene_v2(args.scene)
    report: dict = {"generated_by": "probe_root_causes.py", "scene_id": args.scene,
                    "scene_title": cfg.title}
    t0 = time.time()
    report["open_loop_drift"] = probe_drift(cfg, steps=args.drift_steps)
    print(f"[root] drift done ({time.time() - t0:.1f} s)", flush=True)
    report["movers"] = probe_movers(cfg, seconds=args.mover_seconds)
    print(f"[root] movers done ({time.time() - t0:.1f} s)", flush=True)
    report["gimbal"] = probe_gimbal(cfg)
    print(f"[root] gimbal done ({time.time() - t0:.1f} s)", flush=True)
    if not args.skip_policy:
        report["policy_bias"] = probe_policy_bias(args.scene, args.policy_steps,
                                                 args.policy_envs, args.device)
        print(f"[root] policy done ({time.time() - t0:.1f} s)", flush=True)

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[root] wrote {args.out}")
    d = report["open_loop_drift"]
    for k, v in d.items():
        print(f"  {k}: yaw_drift={v['yaw_drift_deg']} deg fwd={v['forward_m']} m "
              f"lat_left={v['lateral_left_m']} m vx={v['realized_vx_mean']} "
              f"vy={v['realized_vy_mean']} wz={v['realized_wz_mean']}", flush=True)
    for k, v in report["movers"].items():
        print(f"  {k}: rms={v['tracking_rms_m']} max={v['tracking_max_m']} "
              f"amp_ratio={v['amp_realized_over_cmd']} lag={v['phase_lag_deg']} deg "
              f"stuck={v['stuck_frac']}", flush=True)
    g = report["gimbal"]
    print(f"  gimbal: max_rate={g['max_rate_deg_s']} deg/s t90={g['t90_s']} s "
          f"ss_err={g['steady_state_err_deg']} deg ramp_lag_mean={g['ramp_lag_mean_deg']} deg",
          flush=True)
    if "policy_bias" in report:
        p = report["policy_bias"]
        print(f"  policy: left={p['left_drift_lanes']} right={p['right_drift_lanes']} "
              f"mean_d={p['mean_d_drift_m']} m mean_vy={p['mean_vy_cmd']} "
              f"mean_wz={p['mean_wz_cmd']}", flush=True)


if __name__ == "__main__":
    main()
