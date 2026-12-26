"""One-off probe (outside repo): WS2 learned gimbal tracker in the REAL MuJoCo loop.

What this adds over ``probe_gimbal_pd.py`` (PD baseline) and
``probe_gimbal_learn.py`` (synthetic-only):

  1. Real MuJoCo loop: every step renders a frame from the simulated camera,
     runs the CV detector, and advances the physics (10 substeps @ 2 ms).
  2. Head-to-head PD baseline vs ``LearnedGimbalTracker`` under identical
     episodes (same seed -> same target colour / trajectory / motor DR).
  3. Shape generalisation: the detector colour hint is enrolled on a SPHERE
     episode and then reused on BOX / CYLINDER episodes, so the appearance
     template is transferred to a silhouette the tracker never saw.
  4. Camera-FOV sensitivity: the model camera is rebuilt with a different
     ``fovy`` (58 deg nominal -> 61.9 deg real-equivalent -> 90 deg stress) and
     the tracker's own FOV constants are switched to the true value, because a
     robot knows its own lens.

Metrics
-------
err_deg      : true angle between the camera optical axis and the true target
               ray (deg). Recomputed here from the model, independent of the
               tracker's internal estimate, and FOV-correct by construction.
gt_out_frac  : fraction of steps where the target is outside the image.
det_miss_vis : detector failed while the target WAS inside the image
               (perception loss, not a control failure).

Outputs
-------
D:\\robomaster project\\train_runs\\gimbal_learned_report.json
D:\\robomaster project\\train_runs\\preview\\gimbal_learned_*.png / .gif
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
OUT = Path(r"D:\robomaster project\train_runs")
PRE = OUT / "preview"
PRE.mkdir(parents=True, exist_ok=True)
for p in (str(REPO / "tools" / "robomaster" / "world_track_phys"), str(REPO),
          str(REPO / "tools" / "robomaster" / "world_track")):
    if p not in sys.path:
        sys.path.insert(0, p)

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402

import gimbal_control  # noqa: E402
import gimbal_tracker_learn  # noqa: E402
from gimbal_control import PDTracker  # noqa: E402
from gimbal_model import (  # noqa: E402
    CAM_H, CAM_W, SHAPES, TRAJS, GimbalTrackEnv, build_gimbal_xml,
)
from gimbal_tracker_learn import LearnedGimbalTracker  # noqa: E402
from gimbal_vision import ShapeDetector  # noqa: E402

# --- camera FOV ladder ------------------------------------------------------ #
# 58 deg is what the repo model renders (gimbal_model.FOVY_DEG).
# 61.9 deg is the vertical equivalent of a 120 deg diagonal lens on a 4:3
# frame:  tan(d/2)^2 = tan(v/2)^2 * (1 + (4/3)^2) -> v = 61.9 deg.
# 90 deg is a stress case (a 120 deg lens read as horizontal-ish).
FOV_LADDER = (("nominal_58", 58.0), ("real_diag_62", 61.9), ("wide_stress_90", 90.0))

STEPS = 150
SEED = 1


class FovEnv(GimbalTrackEnv):
    """GimbalTrackEnv whose camera renders with an overridden vertical FOV."""

    def __init__(self, fovy_deg: float, **kwargs) -> None:
        self.fovy_deg = float(fovy_deg)
        super().__init__(**kwargs)

    def _rig(self, shape: str):
        if shape not in self._rigs:
            xml = build_gimbal_xml(shape).replace('fovy="58"', f'fovy="{self.fovy_deg}"')
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            renderer = (
                mujoco.Renderer(model, height=CAM_H, width=CAM_W)
                if self.render_enabled else None
            )
            self._rigs[shape] = (model, data, renderer)
        return self._rigs[shape]


def set_tracker_fov(fovy_deg: float) -> None:
    """Point the trackers' pixel->bearing conversion at the true lens FOV."""
    tan_v = math.tan(math.radians(fovy_deg) / 2.0)
    tan_h = tan_v * CAM_W / CAM_H
    for mod in (gimbal_control, gimbal_tracker_learn):
        mod.TAN_V = tan_v
        mod.TAN_H = tan_h


def true_angles(env: GimbalTrackEnv, fovy_deg: float) -> tuple[float, bool]:
    """(angle between optical axis and target ray [deg], target inside image)."""
    cam_pos, rot = env.cam_pose()
    pos, _ = env.target_state()
    pc = rot.T @ (pos - cam_pos)
    fwd = -pc[2]
    if fwd <= 1e-3:
        return (180.0, False)
    f = (CAM_H / 2) / math.tan(math.radians(fovy_deg) / 2.0)
    u = CAM_W / 2 + f * pc[0] / fwd
    v = CAM_H / 2 - f * pc[1] / fwd
    in_frame = bool(0 <= u < CAM_W and 0 <= v < CAM_H)
    angle = math.degrees(math.atan2(math.hypot(pc[0], pc[1]), fwd))
    return (angle, in_frame)


def make_tracker(kind: str):
    if kind == "pd":
        t = PDTracker()
    else:
        t = LearnedGimbalTracker()
    return t


def run_episode(env: FovEnv, det: ShapeDetector, tracker, fovy_deg: float,
                steps: int, capture: list | None = None,
                capture_every: int = 0) -> dict:
    """Run one episode; returns the metric dict."""
    errs: list[float] = []
    gt_out = 0
    det_miss_visible = 0
    visible = 0
    det_found = 0
    states: dict[str, int] = {}
    for k in range(steps):
        rgb = env.render()
        d = det.detect(rgb)
        cmd = tracker.act(d, env.proprio())
        env.step(cmd)
        angle, in_frame = true_angles(env, fovy_deg)
        if in_frame:
            visible += 1
            errs.append(angle)
        else:
            gt_out += 1
        if d.found:
            det_found += 1
        elif in_frame:
            det_miss_visible += 1
        diag = getattr(tracker, "diagnostics", None)
        if callable(diag):
            st = diag().get("state", "track")
            states[st] = states.get(st, 0) + 1
        if capture is not None and capture_every and k % capture_every == 0:
            capture.append(rgb.copy())
    out = {
        "err_mean_deg": round(float(np.mean(errs)), 3) if errs else None,
        "err_p95_deg": round(float(np.percentile(errs, 95)), 3) if errs else None,
        "err_max_deg": round(float(np.max(errs)), 3) if errs else None,
        "gt_out_frac": round(gt_out / steps, 3),
        "det_miss_frac": round((steps - det_found) / steps, 3),
        "det_miss_visible_frac": round(det_miss_visible / max(visible, 1), 3),
        "in_frame_frac": round(visible / steps, 3),
        "steps": steps,
    }
    if states:
        out["state_hist"] = states
    diag = getattr(tracker, "diagnostics", None)
    if callable(diag):
        d = diag()
        for k in ("rls_updates", "rls_clipped_steps", "weight_row_norm"):
            if k in d:
                out[k] = d[k]
    return out


def main() -> None:
    quick = "--quick" in sys.argv
    fov_names = FOV_LADDER[:1] if quick else FOV_LADDER
    steps = 40 if quick else STEPS
    shapes = SHAPES[:1] if quick else SHAPES
    trajs = TRAJS[:1] if quick else TRAJS
    seeds = [SEED] if quick else [SEED]

    report: dict = {
        "generated_by": "probe_gimbal_learned_real.py",
        "quick": quick,
        "training": False,
        "mujoco_stepping": True,
        "rendering": True,
        "steps_per_episode": steps,
        "seeds": seeds,
        "camera": {"width": CAM_W, "height": CAM_H,
                   "aspect": round(CAM_W / CAM_H, 4)},
        "fov_note": (
            "58 deg is the repo model's rendered fovy; 61.9 deg is the vertical "
            "equivalent of a 120 deg diagonal lens on a 4:3 frame; 90 deg is a "
            "stress case. Trackers are given the true FOV because a robot knows "
            "its own lens."
        ),
        "episodes": [],
        "summary": {},
    }

    envs: dict[float, FovEnv] = {}
    strip: list = []
    gif: list = []

    for fov_name, fovy in fov_names:
        env = envs.get(fovy)
        if env is None:
            env = FovEnv(fovy, seed=0, render=True, dr=True)
            envs[fovy] = env
        set_tracker_fov(fovy)

        for kind in ("pd", "learned"):
            for shape in shapes:
                for traj in trajs:
                    for seed in seeds:
                        det = ShapeDetector()
                        tracker = make_tracker(kind)
                        tracker.reset()
                        info = env.reset(seed=seed, shape=shape, traj=traj)
                        det.set_hint(env.hint_rgb)
                        cap = [] if (kind == "learned" and shape == "sphere"
                                     and traj == "orbit") else None
                        m = run_episode(env, det, tracker, fovy, steps, cap, 20)
                        rec = {
                            "tracker": kind, "fov": fov_name, "fovy_deg": fovy,
                            "shape": shape, "traj": traj, "seed": seed,
                            "hint_source": "self",
                            "speed": round(float(info["speed"]), 3),
                            "tau_m": round(float(info["tau_m"]), 4),
                            "kv": round(float(info["kv"]), 3),
                            "cmd_lag": int(info["cmd_lag"]),
                            **m,
                        }
                        report["episodes"].append(rec)
                        if cap:
                            strip.extend(cap[:6])
                            gif.extend(cap)
                        print(json.dumps(rec), flush=True)

        # --- shape generalisation: hint enrolled on a SPHERE, reused elsewhere --- #
        if not quick:
            set_tracker_fov(fovy)
            for shape in shapes:
                if shape == "sphere":
                    continue
                for traj in trajs:
                    for seed in seeds:
                        det = ShapeDetector()
                        tracker = LearnedGimbalTracker()
                        tracker.reset()
                        # Enrol the colour hint on a sphere episode (same seed ->
                        # same target colour, different silhouette).
                        env.reset(seed=seed, shape="sphere", traj=traj)
                        transferred_hint = env.hint_rgb
                        info = env.reset(seed=seed, shape=shape, traj=traj)
                        det.set_hint(transferred_hint)
                        m = run_episode(env, det, tracker, fovy, steps)
                        rec = {
                            "tracker": "learned", "fov": fov_name, "fovy_deg": fovy,
                            "shape": shape, "traj": traj, "seed": seed,
                            "hint_source": "sphere_transfer",
                            "speed": round(float(info["speed"]), 3),
                            "tau_m": round(float(info["tau_m"]), 4),
                            "kv": round(float(info["kv"]), 3),
                            "cmd_lag": int(info["cmd_lag"]),
                            **m,
                        }
                        report["episodes"].append(rec)
                        print(json.dumps(rec), flush=True)

    for env in envs.values():
        env.close()

    # --- summary ------------------------------------------------------------- #
    def agg(rows: list[dict]) -> dict:
        if not rows:
            return {}
        em = [r["err_mean_deg"] for r in rows if r["err_mean_deg"] is not None]
        vis = [r["det_miss_visible_frac"] for r in rows]
        lost = [r["gt_out_frac"] for r in rows]
        return {
            "n_episodes": len(rows),
            "err_mean_deg_avg": round(float(np.mean(em)), 3) if em else None,
            "err_mean_deg_worst": round(float(np.max(em)), 3) if em else None,
            "det_miss_visible_avg": round(float(np.mean(vis)), 4),
            "gt_out_frac_avg": round(float(np.mean(lost)), 4),
            "combos": [f"{r['shape']}/{r['traj']}" for r in rows],
        }

    report["summary"]["by_tracker_fov"] = {}
    for fov_name, _ in fov_names:
        for kind in ("pd", "learned"):
            rows = [r for r in report["episodes"]
                    if r["tracker"] == kind and r["fov"] == fov_name
                    and r["hint_source"] == "self"]
            report["summary"]["by_tracker_fov"][f"{fov_name}/{kind}"] = agg(rows)
    report["summary"]["by_shape_hint"] = {}
    for src in ("self", "sphere_transfer"):
        rows = [r for r in report["episodes"]
                if r["tracker"] == "learned" and r["hint_source"] == src
                and r["fov"] == fov_names[0][0]]
        report["summary"]["by_shape_hint"][src] = agg(rows)

    (OUT / "gimbal_learned_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    if strip:
        imageio.imwrite(PRE / "gimbal_learned_strip.png",
                        np.concatenate(strip[:6], axis=1))
    if gif:
        imageio.mimsave(PRE / "gimbal_learned_orbit.gif", gif, duration=0.1)

    print(json.dumps(report["summary"], indent=2))
    print(f"SAVED {OUT / 'gimbal_learned_report.json'}")


if __name__ == "__main__":
    main()
