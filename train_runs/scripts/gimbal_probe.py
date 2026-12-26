r"""One-off WS2 probe: gimbal motor dynamics, render speed, detector, expert/PD loops.

Run:
  $env:PYTHONDONTWRITEBYTECODE='1'
  & 'D:\robomaster project\jumper-main\jumper-main\.venv-sim\Scripts\python.exe' `
    'D:\robomaster project\train_runs\scripts\gimbal_probe.py'
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
WT = REPO / "tools" / "robomaster" / "world_track_phys"
sys.path.insert(0, str(WT))
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402

from gimbal_model import (  # noqa: E402
    CAM_H, CAM_W, CONTROL_DT, OMEGA_MAX, SIM_DT, GimbalTrackEnv,
)
from gimbal_vision import ShapeDetector  # noqa: E402
from gimbal_control import PDTracker, expert_action  # noqa: E402


def check_motor_dynamics() -> None:
    env = GimbalTrackEnv(seed=0, render=False, dr=False)
    env.reset(seed=0, shape="sphere", traj="orbit", speed=1.0)
    m, d = env.model, env.data
    print(f"[model] nq={m.nq} nv={m.nv} nu={m.nu} ngeom={m.ngeom}")
    print(f"[model] yaw range={m.jnt_range[0]} pitch range={m.jnt_range[1]}")
    print(f"[model] act dynprm(tau_m)={m.actuator_dynprm[:, 0]} "
          f"gain(kv)={m.actuator_gainprm[:, 0]} forcerange={m.actuator_forcerange}")

    # 1) First-order lag: step command 3 rad/s, log yaw velocity rise.
    d.ctrl[:] = [3.0, 0.0]
    ts, vs = [], []
    for i in range(200):  # 0.4 s
        mujoco.mj_step(m, d)
        ts.append((i + 1) * SIM_DT)
        vs.append(float(d.qvel[0]))
    vs = np.array(vs)
    ss = float(vs[-1])
    i63 = int(np.argmax(vs >= 0.63 * ss))
    print(f"[lag] step cmd=3.0 rad/s -> ss={ss:.3f} rad/s, 63% rise at t={ts[i63]:.3f}s "
          f"(tau_m=0.04 expected ~0.04-0.06s)")
    assert ts[i63] > 0.015, "motor response looks instantaneous; lag missing"

    # 2) Angle limit: drive yaw positive for 2 s, then 3) torque clamp while stalled
    #    against the limit (qvel ~ 0, filtered command ~ 6 -> kv*6 = 7.2 > clamp 2.0).
    for _ in range(1000):
        d.ctrl[:] = [OMEGA_MAX, 0.0]
        mujoco.mj_step(m, d)
    yaw_end = float(d.qpos[0])
    print(f"[limit] yaw after 2s at +6 rad/s cmd = {yaw_end:.4f} rad (limit 2.79)")
    assert yaw_end <= 2.79 + 0.02
    fmax = 0.0
    for _ in range(100):
        d.ctrl[:] = [OMEGA_MAX, 0.0]
        mujoco.mj_step(m, d)
        fmax = max(fmax, float(np.abs(d.actuator_force).max()))
    print(f"[torque] max |actuator_force| while stalled at limit = {fmax:.3f} N m (clamp 2.0)")
    assert 1.9 <= fmax <= 2.0 + 1e-6
    env.close()


def check_render_and_detector() -> None:
    env = GimbalTrackEnv(seed=1, render=True, dr=False)
    det = ShapeDetector()
    for shape in ("sphere", "box", "cylinder"):
        info = env.reset(seed=11, shape=shape, traj="orbit", speed=0.8)
        rgb = env.render(clean=True)
        t0 = time.perf_counter()
        for _ in range(60):
            env.render(clean=True)
        ms = (time.perf_counter() - t0) / 60 * 1000
        d = det.detect(rgb)
        gu, gv, vis = env.gt_pixel()
        print(f"[render] {shape}: {ms:.2f} ms/frame @ {CAM_W}x{CAM_H}")
        print(f"[detect] {shape}: found={d.found} class={d.shape_class} "
              f"center=({d.cx:.1f},{d.cy:.1f}) gt=({gu:.1f},{gv:.1f}) vis={vis} "
              f"area={d.area:.0f} circ={d.circularity:.2f} asp={d.aspect:.2f} "
              f"sol={d.solidity:.2f} ext={d.extent:.2f}")
        assert d.found and abs(d.cx - gu) < 6 and abs(d.cy - gv) < 6
    # DR robustness: photometric jitter + lighting.
    env_dr = GimbalTrackEnv(seed=2, render=True, dr=True)
    ok = 0
    for i in range(12):
        env_dr.reset(seed=100 + i)
        det.set_hint(env_dr.hint_rgb)
        rgb = env_dr.render()
        d = det.detect(rgb)
        gu, gv, vis = env_dr.gt_pixel()
        good = d.found and vis and math.hypot(d.cx - gu, d.cy - gv) < 12
        ok += int(good)
        if not good:
            print(f"[dr-detect] MISS seed={100+i} found={d.found} "
                  f"center=({d.cx:.1f},{d.cy:.1f}) gt=({gu:.1f},{gv:.1f})")
    print(f"[dr-detect] {ok}/12 detections within 12px of GT under visual DR")
    env.close()
    env_dr.close()


def closed_loop(controller_factory, seeds, steps=250, speed=1.25, label=""):
    env = GimbalTrackEnv(seed=5, render=True, dr=True)
    det = ShapeDetector()
    errs, lost = [], 0
    for sd in seeds:
        info = env.reset(seed=sd, traj="sweep", speed=speed)
        det.set_hint(env.hint_rgb)
        ctrl = controller_factory()
        ctrl.reset()
        prev = None
        for _ in range(steps):
            rgb = env.render()
            d = det.detect(rgb, prev_center=prev)
            prev = (d.cx, d.cy) if d.found else prev
            cmd = ctrl.act(d, env.proprio())
            env.step(cmd)
            if d.found:
                errs.append(math.hypot(d.cx - CAM_W / 2, d.cy - CAM_H / 2))
            else:
                lost += 1
    env.close()
    e = np.array(errs)
    print(f"[{label}] mean={e.mean():.2f}px p95={np.percentile(e, 95):.2f}px "
          f"lost={lost}/{steps * len(seeds)}")
    return float(e.mean())


def check_expert_and_pd() -> None:
    env = GimbalTrackEnv(seed=6, render=True, dr=True)
    det = ShapeDetector()
    errs = []
    for sd in (201, 202, 203):
        env.reset(seed=sd, traj="sweep", speed=1.25)
        det.set_hint(env.hint_rgb)
        prev = None
        for _ in range(250):
            rgb = env.render()
            d = det.detect(rgb, prev_center=prev)
            prev = (d.cx, d.cy) if d.found else prev
            env.step(expert_action(env))
            if d.found:
                errs.append(math.hypot(d.cx - CAM_W / 2, d.cy - CAM_H / 2))
    e = np.array(errs)
    print(f"[expert] mean={e.mean():.2f}px p95={np.percentile(e, 95):.2f}px")
    env.close()

    seeds = (301, 302, 303, 304)
    results = []
    for kp in (6.0, 10.0, 14.0):
        for kd in (0.05, 0.12, 0.25):
            m = closed_loop(lambda kp=kp, kd=kd: PDTracker(kp=kp, kd=kd),
                            seeds, steps=200, label=f"PD kp={kp} kd={kd}")
            results.append((m, kp, kd))
    results.sort()
    print("[PD sweep] best:", results[0])


if __name__ == "__main__":
    check_motor_dynamics()
    check_render_and_detector()
    check_expert_and_pd()
