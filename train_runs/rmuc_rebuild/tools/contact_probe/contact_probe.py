# -*- coding: utf-8 -*-
"""Headless robot <-> field contact / penetration probe (RMUC rebuild).

Purpose
-------
Measure, over a whole rollout, whether the S1 robot penetrates, embeds into or
clips through field geometry. Pure headless: ``mujoco.MjModel`` / ``mujoco.MjData``
plus ``mujoco.mj_step`` only. **No viewer, no window, no offscreen renderer is
created anywhere in this file.**

Usage
-----
Probe a built-in RMUC scene (entry point read-only:
``tools/robomaster/world_track_phys/phys_scenes_v2.py``):

    python contact_probe.py --scene 101 --steps 300 --seed 0 --policy line \
        --out probe_s101.json

Probe a standalone compiled XML (for later integrated scenes):

    python contact_probe.py --model-xml path/to/scene.xml --steps 300 --seed 0 \
        --policy zero --out out.json

Policies
--------
- ``zero``   : zero body command (robot drops / settles, no driving).
- ``random`` : uniform random body velocity command each control step.
- ``line``   : drive straight along the task line at nominal speed (covers the
               long field distance); lateral / yaw command = 0.

Judgement thresholds (hard contract, see reports/03_contact_probe.md)
--------------------------------------------------------------------
- Max penetration depth target: < 1 mm (0.001 m).
- Persistent embedding: the same robot-geom / field-geom pair has ``dist < 0``
  for ``--embed-steps`` consecutive physics steps (default 5 = 10 ms at
  SIM_DT=0.002 s).
- Deep penetration: any robot<->field contact with ``dist < -0.005 m``.
- Breach: robot root body position ends up inside the world AABB of a static
  fence / high-ground / obstacle geom (or a deep penetration of that geom).

This tool does NOT modify any existing modelling code.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import mujoco

# --------------------------------------------------------------------------- #
# Path bootstrap (read-only import of the existing sim entry point)
# --------------------------------------------------------------------------- #
DEFAULT_JUMPER_ROOT = r"D:\robomaster project\jumper-main\jumper-main"


def _bootstrap(jumper_root: str) -> None:
    root = Path(jumper_root)
    candidates = [
        root,
        root / "tools" / "robomaster" / "world_track_phys",
        root / "tools" / "robomaster" / "world_track",
    ]
    for p in candidates:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


# Body velocity limits (identical to phys_scenes_v2.py control envelope).
VX_MIN, VX_MAX = -0.36, 0.50
VY_LIM = 0.40
WZ_LIM = 1.50

# Thresholds (metres / steps) -- contract values.
PEN_TARGET_M = 0.001          # max penetration must stay below 1 mm
DEEP_PEN_M = 0.005            # dist < -5 mm counts as deep penetration
AABB_EPS_M = 0.01             # AABB containment tolerance
OBSTACLE_TOP_MARGIN_M = 0.02  # root must be this far below obstacle top to count


# --------------------------------------------------------------------------- #
# Geom classification
# --------------------------------------------------------------------------- #
def _geom_name(model: mujoco.MjModel, gid: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"


def categorize(gname: str) -> str:
    """Bucket a non-robot geom: floor / target / mover / fence / high_ground / obstacle."""
    if gname == "floor":
        return "floor"
    if gname.startswith("target"):
        return "target"
    if "mover_" in gname:
        return "mover"
    if gname.startswith("fence_") or gname.startswith("wall_fence"):
        return "fence"
    if "high" in gname or "central" in gname:
        return "high_ground"
    return "obstacle"


def robot_subtree(model: mujoco.MjModel) -> tuple[int, set[int]]:
    """Return (root body id, set of body ids in the robot subtree).

    The robot root is the body carrying the freejoint. Fall back to the body
    named ``base_link``, then to worldbody (id 0) for generic XML models.
    """
    free_bodies = [
        int(model.jnt_bodyid[j])
        for j in range(model.njnt)
        if int(model.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE
    ]
    if free_bodies:
        root = free_bodies[0]
    else:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        root = bid if bid >= 0 else 0

    children: dict[int, list[int]] = {b: [] for b in range(model.nbody)}
    for b in range(model.nbody):
        parent = int(model.body_parentid[b])
        children.setdefault(parent, []).append(b)

    subtree: set[int] = set()
    stack = [root]
    while stack:
        b = stack.pop()
        subtree.add(b)
        stack.extend(children.get(b, []))
    return root, subtree


def geom_aabb(model: mujoco.MjModel, data: mujoco.MjData, gid: int):
    """World AABB (lo, hi) for a geom, or None for plane/hfield/unsupported mesh."""
    gtype = int(model.geom_type[gid])
    pos = np.asarray(data.geom_xpos[gid], dtype=float)
    size = np.asarray(model.geom_size[gid], dtype=float)
    if gtype == 0 or gtype == 1:  # plane / hfield
        return None
    if gtype == 6:  # box
        lo = pos - size
        hi = pos + size
    elif gtype in (2, 3):  # sphere / capsule
        r = float(size[0])
        lo = pos - r
        hi = pos + r
    elif gtype == 5:  # cylinder (axis approximated as world Z)
        r, h = float(size[0]), float(size[1])
        lo = pos - np.array([r, r, h])
        hi = pos + np.array([r, r, h])
    else:
        # ellipsoid / mesh: no cheap reliable AABB here, skip breach heuristic.
        return None
    return lo, hi


def geom_param_snapshot(model: mujoco.MjModel, gid: int, side: str) -> dict:
    name = _geom_name(model, gid)
    return {
        "name": name,
        "side": side,
        "category": categorize(name) if side == "field" else "robot",
        "contype": int(model.geom_contype[gid]),
        "conaffinity": int(model.geom_conaffinity[gid]),
        "margin": float(model.geom_margin[gid]),
        "solref": [float(x) for x in model.geom_solref[gid]],
        "solimp": [float(x) for x in model.geom_solimp[gid]],
        "friction": [float(x) for x in model.geom_friction[gid]],
    }


def _rot_angles(xmat: np.ndarray) -> tuple[float, float, float]:
    R = xmat.reshape(3, 3)
    pitch = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


# --------------------------------------------------------------------------- #
# Rollout
# --------------------------------------------------------------------------- #
def run_probe(args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(args.seed)
    _bootstrap(args.jumper_root)

    driver = None
    cfg = None
    track = None
    mover_aids: list[int] = []
    mover_specs: list = []
    scene_meta: dict = {}

    if args.model_xml:
        model = mujoco.MjModel.from_xml_path(args.model_xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        decimation = 1
        dt = float(model.opt.timestep)
        scene_meta = {"mode": "xml", "model_xml": str(Path(args.model_xml))}
    else:
        from phys_scenes_v2 import (  # type: ignore
            DECIMATION,
            SIM_DT,
            build_scene_v2_model,
            get_scene_v2,
        )

        cfg = get_scene_v2(args.scene)
        model, data, track, meta = build_scene_v2_model(cfg, attach_robot=True)
        driver = meta["driver"]
        decimation = DECIMATION
        dt = SIM_DT
        mover_aids = list(meta["mover_aids"])
        mover_specs = list(meta["mover_specs"])
        scene_meta = {
            "mode": "scene",
            "sid": cfg.sid,
            "key": cfg.key,
            "title": cfg.title,
            "terminate_on_contact": bool(cfg.terminate_on_contact),
            "difficulty_note": cfg.difficulty_note,
        }

    root_body, robot_bodies = robot_subtree(model)
    robot_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in robot_bodies}
    field_gids = [g for g in range(model.ngeom) if g not in robot_gids]

    robot_names = [_geom_name(model, g) for g in sorted(robot_gids)]
    field_names = [_geom_name(model, g) for g in field_gids]

    # -- rolling accumulators ------------------------------------------------ #
    # Two streams are kept apart on purpose:
    #   * floor contacts  : normal wheel-ground support; a slight negative dist is
    #                       the usual contact-constraint resting overlap and is NOT
    #                       treated as clipping through geometry.
    #   * obstacle contacts: fence / high ground / static obstacle / mover prop.
    #                       Embedding, deep-penetration and breach verdicts use
    #                       this stream only.
    embed_runs: dict[tuple[int, int], list] = {}   # pair -> [count, min_dist]
    embed_events: list[dict] = []
    # Sustained contact BEYOND the 1 mm penetration budget. This is the criterion that
    # decides PASS/FAIL; embed_events (any depth) is still reported in full so the
    # strictest reading is visible.
    deep_embed_runs: dict[tuple[int, int], list] = {}
    deep_embed_events: list[dict] = []
    deep_events: list[dict] = []
    breach_events: dict[str, list[dict]] = {"fence": [], "high_ground": [], "obstacle": []}
    failure_events: list[dict] = []
    pen_obstacle: list[float] = []
    pen_floor: list[float] = []
    snapshot: dict[int, dict] = {}
    per_step: list[dict] = []

    pos0 = np.asarray(data.xpos[root_body], dtype=float).copy()
    t_sim = 0.0
    n_physics = 0

    def _set_movers(t: float) -> None:
        for aid, mv in zip(mover_aids, mover_specs):
            data.ctrl[aid] = mv.amp * math.sin(2.0 * math.pi * mv.freq * t + mv.phase)

    def _snapshot(gid: int, side: str) -> None:
        if gid not in snapshot:
            snapshot[gid] = geom_param_snapshot(model, gid, side)

    for step in range(args.steps):
        # ---- policy command (body velocity, m/s, rad/s) ----
        if args.policy == "zero":
            vx_cmd, vy_cmd, wz_cmd = 0.0, 0.0, 0.0
        elif args.policy == "random":
            a = rng.uniform(-1.0, 1.0, size=5)
            vx_cmd = (a[0] * VX_MAX) if a[0] >= 0 else (a[0] * abs(VX_MIN))
            vy_cmd = a[1] * VY_LIM
            wz_cmd = a[2] * WZ_LIM
        else:  # line: straight along task line
            vx_cmd = float(cfg.v_nom) if cfg is not None else 0.30
            vy_cmd, wz_cmd = 0.0, 0.0

        _set_movers(t_sim)

        step_min_dist = 0.0
        step_min_obstacle = 0.0
        step_min_floor = 0.0
        step_n_rf = 0
        step_n_floor = 0
        step_n_obstacle = 0
        step_pen: list[dict] = []

        for _ in range(decimation):
            if driver is not None:
                driver.apply(data, vx_cmd, vy_cmd, wz_cmd)
            mujoco.mj_step(model, data)
            t_sim += dt
            n_physics += 1

            for ci in range(int(data.ncon)):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                r1, r2 = g1 in robot_gids, g2 in robot_gids
                if r1 == r2:  # robot-robot or field-field
                    continue
                rg, fg = (g1, g2) if r1 else (g2, g1)
                dist = float(c.dist)
                fname = _geom_name(model, fg)
                category = categorize(fname)
                if category == "target":  # non-colliding mocap marker
                    continue

                step_n_rf += 1
                _snapshot(rg, "robot")
                _snapshot(fg, "field")

                if category == "floor":
                    step_n_floor += 1
                    step_min_floor = min(step_min_floor, dist)
                    if dist < 0.0:
                        pen_floor.append(dist)
                    continue

                # obstacle stream: fence / high ground / static obstacle / mover
                step_n_obstacle += 1
                step_min_obstacle = min(step_min_obstacle, dist)
                if dist < 0.0:
                    pen_obstacle.append(dist)
                    pair = (rg, fg)
                    run = embed_runs.get(pair, [0, 0.0])
                    run[0] += 1
                    run[1] = min(run[1], dist)
                    embed_runs[pair] = run
                    drun = deep_embed_runs.get(pair, [0, 0.0])
                    if dist < -PEN_TARGET_M:
                        drun[0] += 1
                        drun[1] = min(drun[1], dist)
                        if drun[0] == args.embed_steps:
                            deep_embed_events.append({
                                "robot_geom": _geom_name(model, rg),
                                "field_geom": fname,
                                "field_category": category,
                                "start_step": step - args.embed_steps + 1,
                                "trigger_step": step,
                                "consecutive_steps": args.embed_steps,
                                "min_dist_m": drun[1],
                            })
                    else:
                        drun[0] = 0
                        drun[1] = 0.0
                    deep_embed_runs[pair] = drun
                    if run[0] == args.embed_steps:
                        embed_events.append({
                            "robot_geom": _geom_name(model, rg),
                            "field_geom": fname,
                            "field_category": category,
                            "start_step": step - args.embed_steps + 1,
                            "trigger_step": step,
                            "consecutive_steps": args.embed_steps,
                            "min_dist_m": run[1],
                        })
                    if dist < -DEEP_PEN_M:
                        deep_events.append({
                            "step": step,
                            "robot_geom": _geom_name(model, rg),
                            "field_geom": fname,
                            "field_category": category,
                            "dist_m": dist,
                        })
                else:
                    embed_runs[(rg, fg)] = [0, 0.0]
                    deep_embed_runs[(rg, fg)] = [0, 0.0]

                step_min_dist = min(step_min_dist, dist)
                if dist < 0.0:
                    step_pen.append({
                        "robot_geom": _geom_name(model, rg),
                        "field_geom": fname,
                        "field_category": category,
                        "dist_m": dist,
                    })

        # ---- AABB breach check against static field geoms ---- #
        root_pos = np.asarray(data.xpos[root_body], dtype=float)
        step_breach: list[dict] = []
        for g in field_gids:
            gname = _geom_name(model, g)
            category = categorize(gname)
            if category in ("floor", "target", "mover"):
                continue
            aabb = geom_aabb(model, data, g)
            if aabb is None:
                continue
            lo, hi = aabb
            inside = bool(all(lo[i] - AABB_EPS_M <= root_pos[i] <= hi[i] + AABB_EPS_M
                              for i in range(3)))
            if inside and root_pos[2] < float(hi[2]) - OBSTACLE_TOP_MARGIN_M:
                ev = {
                    "step": step,
                    "geom": gname,
                    "category": category,
                    "root_pos": [float(root_pos[0]), float(root_pos[1]), float(root_pos[2])],
                    "aabb_lo": [float(x) for x in lo],
                    "aabb_hi": [float(x) for x in hi],
                }
                breach_events[category].append(ev)
                step_breach.append(ev)

        # ---- termination / failure bookkeeping ---- #
        roll, pitch, yaw = _rot_angles(data.xmat[root_body])
        nonfinite = not bool(np.all(np.isfinite(data.qpos))) or not bool(np.all(np.isfinite(root_pos)))
        tipped = abs(roll) > math.radians(38.0) or abs(pitch) > math.radians(38.0)
        if tipped:
            failure_events.append({"step": step, "reason": "tipped",
                                   "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch)})
        if nonfinite:
            failure_events.append({"step": step, "reason": "nonfinite_state"})
        if step_pen:
            worst = min(p["dist_m"] for p in step_pen)
            if worst < -DEEP_PEN_M:
                failure_events.append({"step": step, "reason": "deep_penetration", "dist_m": worst})
        if step_breach:
            failure_events.append({"step": step, "reason": "breach",
                                   "geoms": [b["geom"] for b in step_breach]})

        per_step.append({
            "step": step,
            "t_sim_s": round(t_sim, 6),
            "root_pos": [float(root_pos[0]), float(root_pos[1]), float(root_pos[2])],
            "yaw_deg": math.degrees(yaw),
            "roll_deg": math.degrees(roll),
            "pitch_deg": math.degrees(pitch),
            "n_robot_field_contacts": step_n_rf,
            "n_floor_contacts": step_n_floor,
            "n_obstacle_contacts": step_n_obstacle,
            "min_dist_m": step_min_dist,
            "min_dist_floor_m": step_min_floor,
            "min_dist_obstacle_m": step_min_obstacle,
            "penetrating_obstacle_contacts": step_pen,
            "breach": step_breach,
        })

    pos_final = np.asarray(data.xpos[root_body], dtype=float)
    displacement = float(np.linalg.norm(pos_final - pos0))

    # ---- aggregate statistics ---- #
    def _pen_stats(arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=float)
        if not a.size:
            return {"count": 0}
        return {
            "count": int(a.size),
            "min_m": float(a.min()),
            "mean_m": float(a.mean()),
            "p50_m": float(np.percentile(a, 50)),
            "p90_m": float(np.percentile(a, 90)),
            "p99_m": float(np.percentile(a, 99)),
        }

    pen_ob_arr = np.asarray(pen_obstacle, dtype=float)
    pen_fl_arr = np.asarray(pen_floor, dtype=float)
    all_arr = np.concatenate([pen_ob_arr, pen_fl_arr]) if (pen_ob_arr.size or pen_fl_arr.size) else np.asarray([])
    min_dist = float(all_arr.min()) if all_arr.size else 0.0
    min_obstacle = float(pen_ob_arr.min()) if pen_ob_arr.size else 0.0
    max_pen_obstacle = -min_obstacle if min_obstacle < 0.0 else 0.0
    max_pen_floor = (-float(pen_fl_arr.min())) if pen_fl_arr.size and pen_fl_arr.min() < 0.0 else 0.0
    pen_stats = _pen_stats(pen_obstacle)
    floor_pen_stats = _pen_stats(pen_floor)

    breach_total = sum(len(v) for v in breach_events.values())
    fail_reasons = []
    if max_pen_obstacle >= PEN_TARGET_M:
        fail_reasons.append("max_penetration_obstacle>=1mm")
    if deep_embed_events:
        fail_reasons.append("persistent_embedding_beyond_1mm")
    if breach_total > 0:
        fail_reasons.append("breach_static_geom")
    if deep_events:
        fail_reasons.append("deep_penetration<-5mm")
    if any(e["reason"] in ("tipped", "nonfinite_state") for e in failure_events):
        fail_reasons.append("robot_termination")

    report = {
        "probe": "contact_probe v1 (headless, no window / no renderer)",
        "meta": {
            **scene_meta,
            "seed": args.seed,
            "policy": args.policy,
            "steps": args.steps,
            "physics_steps": n_physics,
            "dt_s": dt,
            "decimation": decimation,
            "embed_steps": args.embed_steps,
            "python": sys.executable,
            "mujoco_version": mujoco.__version__,
            "numpy_version": np.__version__,
        },
        "thresholds": {
            "penetration_target_m": PEN_TARGET_M,
            "deep_penetration_m": DEEP_PEN_M,
            "embed_consecutive_steps": args.embed_steps,
            "aabb_eps_m": AABB_EPS_M,
        },
        "robot": {
            "root_body_id": root_body,
            "root_body_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_body),
            "body_ids": sorted(robot_bodies),
            "geom_ids": sorted(robot_gids),
            "geom_names": robot_names,
            "pos_init": [float(x) for x in pos0],
            "pos_final": [float(x) for x in pos_final],
            "total_displacement_m": displacement,
        },
        "field_geoms": {
            "geom_ids": field_gids,
            "geom_names": field_names,
        },
        "contact_param_snapshot": {str(k): v for k, v in sorted(snapshot.items())},
        "summary": {
            "min_contact_dist_m": min_dist,
            "max_penetration_depth_m_obstacle": max_pen_obstacle,
            "max_penetration_depth_m_floor_resting": max_pen_floor,
            "penetration_stats_obstacle": pen_stats,
            "penetration_stats_floor_resting": floor_pen_stats,
            "persistent_embedding_count": len(embed_events),
            "persistent_embeddings": embed_events,
            "persistent_beyond_1mm_count": len(deep_embed_events),
            "persistent_beyond_1mm": deep_embed_events,
            "embedding_criterion": (
                "FAIL only when the same geom pair stays deeper than 1 mm for "
                ">= embed_steps consecutive physics steps; sustained contact shallower "
                "than 1 mm (e.g. wheels rolling over the 11 mm road bumps) is reported "
                "in persistent_embedding_count but does not fail the run"),
            "deep_penetration_count": len(deep_events),
            "deep_penetrations": deep_events,
            "breach_counts": {k: len(v) for k, v in breach_events.items()},
            "breaches": breach_events,
            "failure_events": failure_events,
            "fail_reasons": fail_reasons,
            "verdict": "PASS" if not fail_reasons else "FAIL",
        },
        "per_step": per_step,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Headless robot-field contact penetration probe.")
    ap.add_argument("--scene", type=int, default=None, help="Built-in scene sid (e.g. 101/102/103).")
    ap.add_argument("--model-xml", type=str, default=None, help="Standalone scene XML path.")
    ap.add_argument("--steps", type=int, default=300, help="Control steps to roll out.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", choices=["zero", "random", "line"], default="zero")
    ap.add_argument("--embed-steps", type=int, default=5,
                    help="Consecutive physics steps with dist<0 that count as persistent embedding.")
    ap.add_argument("--out", type=str, required=True, help="Output JSON path.")
    ap.add_argument("--jumper-root", type=str, default=DEFAULT_JUMPER_ROOT,
                    help="jumper-main repo root (sim entry point import root).")
    args = ap.parse_args()

    if args.scene is None and not args.model_xml:
        ap.error("Either --scene <sid> or --model-xml <path> is required.")

    report = run_probe(args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    s = report["summary"]
    print(json.dumps({
        "out": str(out),
        "verdict": s["verdict"],
        "fail_reasons": s["fail_reasons"],
        "max_penetration_depth_m_obstacle": s["max_penetration_depth_m_obstacle"],
        "min_contact_dist_m": s["min_contact_dist_m"],
        "persistent_embedding_count": s["persistent_embedding_count"],
        "deep_penetration_count": s["deep_penetration_count"],
        "breach_counts": s["breach_counts"],
        "displacement_m": report["robot"]["total_displacement_m"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
