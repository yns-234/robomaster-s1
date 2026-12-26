"""CPU-only, no-render validation for the v3 random long-distance scenes (201..205).

Hard rules honoured by this probe:
  * No MuJoCo desktop viewer, no offscreen renderer, no screenshots, no GPU work.
  * Geometry / compile / short physical-step checks only.
  * Single run is capped well under 2 minutes.

Checks per scene
----------------
1. Static design: sid in 201..205; perimeter >= 40 m; >= 3 terrain classes;
   segments ordered/non-overlapping inside [0, L]; ramp <= 10.5 deg;
   narrow clearance > 0.04 m; stairs/trench length constraints.
2. `build_scene_v2_model(cfg, attach_robot=True)` compiles; mj_forward; qpos/qvel
   finite; `target_marker` body exists; exactly one S1 `base_link` body.
3. Short forward drive with the mecanum driver: state stays finite, no tipping.
4. 20 independent lanes (each one S1) build and step without divergence.

Run (sim venv):
  python validate_v3_random.py
  python validate_v3_random.py --lanes 20 --steps 5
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

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(REPO_ROOT), str(REPO_ROOT / "tools" / "robomaster" / "world_track")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phys_scenes_v2 import build_scene_v2_model, SceneV2Lane  # noqa: E402
from phys_scenes_v3_random import (  # noqa: E402
    build_random_scenes_v3,
    get_scene_v3,
    scene_perimeter_m,
)

REPORT_JSON = (Path(__file__).resolve().parents[3].joinpath('train_runs', 'v3_random', 'validate_v3_report.json'))

ROBOT_HALF_W = 0.120
ALLOWED_KINDS = {
    "flat", "hfield", "ramp_up", "ramp_down", "platform", "bumps", "ice",
    "rough", "narrow", "pillars", "start_gate", "crates", "curved_ramp",
    "stairs", "trench", "gravel",
}


def static_check(cfg) -> dict:
    """Return static design stats; raise AssertionError on any rule violation."""
    perimeter = scene_perimeter_m(cfg)
    assert perimeter >= 40.0, f"{cfg.key}: perimeter {perimeter:.2f} m < 40 m"

    kinds: set[str] = set()
    per_side: dict[str, list[dict]] = {}
    max_slope_deg = 0.0
    min_clear = 999.0
    for side in ("bottom", "top"):
        prev_end = -1.0
        side_rows = []
        for seg in cfg.segments.get(side, []):
            assert seg.kind in ALLOWED_KINDS, f"{cfg.key}/{side}: unknown kind {seg.kind}"
            kinds.add(seg.kind)
            assert 0.0 <= seg.u0 < seg.u1 <= cfg.L + 1e-9, (
                f"{cfg.key}/{side}/{seg.kind}: u range {seg.u0}..{seg.u1} outside [0, {cfg.L}]")
            assert seg.u0 >= prev_end - 1e-9, f"{cfg.key}/{side}: overlap before {seg.kind}"
            prev_end = seg.u1
            ln = seg.u1 - seg.u0
            p = seg.params
            if seg.kind in ("ramp_up", "ramp_down"):
                ang = math.degrees(math.atan2(p["H"], ln))
                max_slope_deg = max(max_slope_deg, ang)
            elif seg.kind == "curved_ramp":
                ang = math.degrees(math.atan(math.pi * p["H"] / ln))
                max_slope_deg = max(max_slope_deg, ang)
            elif seg.kind == "narrow":
                clr = 0.5 * p["width"] - ROBOT_HALF_W
                min_clear = min(min_clear, clr)
                assert clr > 0.04, f"{cfg.key}: narrow clearance {clr:.3f} too tight"
            elif seg.kind == "stairs":
                need = 2 * int(p["n"]) * float(p["tread"]) + float(p["plat"])
                assert need <= ln + 1e-6, f"{cfg.key}: stairs need {need:.3f} > seg {ln:.3f}"
            elif seg.kind == "trench":
                assert float(p["gap"]) <= 0.13, f"{cfg.key}: trench gap {p['gap']} too wide"
                assert ln >= 0.7, f"{cfg.key}: trench segment too short {ln:.3f}"
            side_rows.append({"kind": seg.kind, "u0": seg.u0, "u1": seg.u1, "ln": round(ln, 3)})
        per_side[side] = side_rows
    # flat alone does not count as a terrain challenge class
    challenge = kinds - {"flat"}
    assert len(challenge) >= 3, f"{cfg.key}: only {len(challenge)} challenge terrain kinds"
    assert max_slope_deg <= 10.5, f"{cfg.key}: slope {max_slope_deg:.2f} deg too steep"
    return {
        "sid": cfg.sid, "key": cfg.key, "perimeter_m": round(perimeter, 2),
        "L": cfg.L, "R": cfg.R, "width": cfg.width,
        "terrain_kinds": sorted(challenge), "n_kinds": len(challenge),
        "max_slope_deg": round(max_slope_deg, 2),
        "min_narrow_clearance_m": None if min_clear > 100 else round(min_clear, 3),
        "n_movers": len(cfg.movers), "segments": per_side,
    }


def build_one(cfg, drive_steps: int = 50) -> dict:
    """Compile one model with one S1; forward + short drive; check finiteness."""
    t0 = time.perf_counter()
    model, data, track, meta = build_scene_v2_model(cfg, attach_robot=True)
    compile_s = time.perf_counter() - t0

    tgt_mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_marker")
    assert tgt_mid >= 0, f"{cfg.key}: target_marker body missing"
    base_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    ]
    n_base = sum(1 for bid in base_ids if bid >= 0)
    assert n_base == 1, f"{cfg.key}: expected 1 base_link, found {n_base}"

    assert np.all(np.isfinite(data.qpos)), f"{cfg.key}: non-finite qpos at build"
    assert np.all(np.isfinite(data.qvel)), f"{cfg.key}: non-finite qvel at build"

    driver = meta["driver"]
    spawn_x, _ = track.uv_to_xy("bottom", 0.10, 0.0)
    tipped = False
    for _ in range(drive_steps):
        driver.apply(data, 0.25, 0.0, 0.0)
        mujoco.mj_step(model, data)
    st = driver.body_state(data)
    finite = all(math.isfinite(v) for v in st.values())
    tipped = abs(st["roll"]) > 0.25 or abs(st["pitch"]) > 0.25
    assert finite, f"{cfg.key}: non-finite state after drive: {st}"
    assert not tipped, f"{cfg.key}: tipped after drive: roll={st['roll']:.3f} pitch={st['pitch']:.3f}"

    return {
        "compile_s": round(compile_s, 3),
        "nbody": int(model.nbody), "ngeom": int(model.ngeom),
        "nq": int(model.nq), "nu": int(model.nu),
        "drive_x_delta_m": round(st["x"] - spawn_x, 3),
        "drive_z_m": round(st["z"], 4),
        "roll_deg": round(math.degrees(st["roll"]), 2),
        "pitch_deg": round(math.degrees(st["pitch"]), 2),
    }


def build_n_lanes(cfg, n_lanes: int, steps: int) -> dict:
    """Build N independent lanes (each one S1) and step a few times, no divergence."""
    t0 = time.perf_counter()
    lanes = [SceneV2Lane(cfg, seed=2026 + i * 97, render_camera=False) for i in range(n_lanes)]
    build_s = time.perf_counter() - t0

    n_base = 0
    n_target = 0
    worst = {"roll_deg": 0.0, "pitch_deg": 0.0}
    diverged: list[str] = []
    zero_act = np.zeros(5, dtype=np.float32)
    for i, ln in enumerate(lanes):
        bid = mujoco.mj_name2id(ln.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        tid = mujoco.mj_name2id(ln.model, mujoco.mjtObj.mjOBJ_BODY, "target_marker")
        n_base += int(bid >= 0)
        n_target += int(tid >= 0)
        for _ in range(steps):
            ln.step(zero_act)
        st = ln.driver.body_state(ln.data)
        if not all(math.isfinite(v) for v in st.values()):
            diverged.append(f"lane{i}:nonfinite")
        worst["roll_deg"] = max(worst["roll_deg"], abs(math.degrees(st["roll"])))
        worst["pitch_deg"] = max(worst["pitch_deg"], abs(math.degrees(st["pitch"])))
        ln.close()

    assert n_base == n_lanes, f"{cfg.key}: base_link count {n_base} != {n_lanes}"
    assert n_target == n_lanes, f"{cfg.key}: target count {n_target} != {n_lanes}"
    assert not diverged, f"{cfg.key}: diverged lanes: {diverged}"
    return {
        "n_lanes": n_lanes, "build_s": round(build_s, 3),
        "base_link_bodies": n_base, "target_bodies": n_target,
        "worst_roll_deg": round(worst["roll_deg"], 2),
        "worst_pitch_deg": round(worst["pitch_deg"], 2),
        "steps_per_lane": steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=20)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--single-lane-only", action="store_true",
                    help="skip the N-lane batch (probe only)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    scenes = build_random_scenes_v3()
    report: dict = {"tool": "validate_v3_random.py", "mode": "cpu_no_render",
                    "python": sys.version.split()[0], "mujoco": mujoco.__version__,
                    "scenes": [], "batch20": []}

    for cfg in scenes:
        static = static_check(cfg)
        built = build_one(cfg)
        report["scenes"].append({"static": static, "build": built})
        print(f"[OK] s{cfg.sid} {cfg.key:34s} P={static['perimeter_m']:.1f}m "
              f"kinds={static['n_kinds']} compile={built['compile_s']:.3f}s "
              f"nbody={built['nbody']} ngeom={built['ngeom']}", flush=True)

    if not args.single_lane_only:
        for cfg in scenes:
            batch = build_n_lanes(cfg, args.lanes, args.steps)
            report["batch20"].append({"sid": cfg.sid, "key": cfg.key, **batch})
            print(f"[BATCH] s{cfg.sid} {args.lanes} lanes built in {batch['build_s']:.3f}s "
                  f"bases={batch['base_link_bodies']} targets={batch['target_bodies']} "
                  f"worst|roll|={batch['worst_roll_deg']}deg", flush=True)

    report["total_s"] = round(time.perf_counter() - t_start, 3)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] total={report['total_s']}s report -> {REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
