"""Independent CPU numerical verification for "N scene copies + N S1 robots" (v3 hard requirement).

This script does NOT modify any existing file. It is a standalone probe that:

  * builds `--num-envs` independent scene-copy models (each copy carries ONE S1 robot),
    using either the existing v2 catalogue (`--scene-source existing`) or the parallel
    random-scene module `phys_scenes_v3_random.build_random_scenes_v3()`
    (`--scene-source v3`, imported with try/except protection);
  * per copy, counts robot bodies / joints / actuators, ngeom, target body presence,
    records model compile time, per-step CPU physics time, RSS memory, and checks
    `mj_forward` and N `mj_step` calls for NaN / non-finite values and divergence;
  * writes a JSON report (default `D:\\robomaster project\\train_runs\\v3_random\\verify_v3_cpu_report.json`).

Hard rules honoured here:
  * CPU only. No MuJoCo desktop window, no `mujoco.Renderer`, no render, no screenshot,
    no GPU, no policy / closed-loop evaluation.
  * Short run: single invocation targets < 2 minutes. Use `--num-envs 2` for a fast smoke
    test first; the real 20-copy check then runs with the default `--num-envs 20`.
  * Every conclusion comes from a real run. Anything not actually exercised is recorded
    as "未验证" instead of being estimated.

Exit codes
  0  all requested scenes built and passed the finite-value / divergence / count checks.
  2  scenes ran, but one or more failed a check (NaN, divergence, count mismatch, ...).
  3  `--scene-source v3`: the parallel module is missing or could not be imported
     ("未验证：模块缺失"). No fabricated result is produced.
  1  unexpected fatal error.

Usage examples
  python verify_v3_cpu.py --scene-source existing --num-envs 2 --steps 20
  python verify_v3_cpu.py --scene-source existing --scene-ids 1 --num-envs 20 --steps 30
  python verify_v3_cpu.py --scene-source v3 --num-envs 20 --steps 30 \
      --report D:\\robomaster project\\train_runs\\v3_random\\verify_v3_cpu_report.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (
    str(THIS_DIR),
    str(REPO_ROOT),
    str(REPO_ROOT / "tools" / "robomaster" / "world_track"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Read-only import of the existing v2 scene builder. This module is NOT edited.
from phys_scenes_v2 import build_scene_v2_model, get_scene_v2  # noqa: E402

REPORT_DEFAULT = (Path(__file__).resolve().parents[3].joinpath('train_runs', 'v3_random', 'verify_v3_cpu_report.json'))
V3_MODULE_PATH = THIS_DIR / "phys_scenes_v3_random.py"

# Expected S1 v5 parts (names as attached without prefix in the v2 builder).
ROBOT_BODIES = {
    "base_link", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr",
    "gimbal_yaw_link", "gimbal_pitch_link",
}
ROBOT_JOINTS = {
    "root", "wheel_fl_joint", "wheel_fr_joint", "wheel_rl_joint", "wheel_rr_joint",
    "gimbal_yaw", "gimbal_pitch",
}
ROBOT_ACTUATORS = {"act_gyaw", "act_gpitch"}

# Divergence guard: a robot that leaves this 120 m box or sinks through the floor is
# treated as diverged (physics blew up), not as normal motion.
_DIVERGE_XY_M = 60.0
_DIVERGE_Z_MIN = -0.05


def _rss_mb() -> float | None:
    """Current process resident memory in MiB, or None when unavailable."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return None


def _count_model(model: mujoco.MjModel) -> dict:
    """Count robot parts and locate the target in one compiled model."""
    info = {
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "njnt": int(model.njnt),
        "nu": int(model.nu),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "robot_bodies": 0,
        "robot_joints": 0,
        "robot_actuators": 0,
        "target_present": False,
        "target_geom_present": False,
    }
    for b in range(model.nbody):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if nm in ROBOT_BODIES:
            info["robot_bodies"] += 1
        if nm == "target_marker":
            info["target_present"] = True
    for j in range(model.njnt):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if nm in ROBOT_JOINTS:
            info["robot_joints"] += 1
    for a in range(model.nu):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or ""
        if nm in ROBOT_ACTUATORS:
            info["robot_actuators"] += 1
    info["target_geom_present"] = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom") >= 0
    )
    return info


def _finite(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    arrays = [np.asarray(data.qpos), np.asarray(data.qvel)]
    if model.nu > 0:
        arrays.append(np.asarray(data.act))
    return all(np.isfinite(a).all() for a in arrays)


def _rollout(model: mujoco.MjModel, data: mujoco.MjData, meta: dict, steps: int) -> dict:
    """Run `steps` raw `mj_step` calls on one copy; measure CPU time and check NaN/explosion."""
    qa = int(meta["root_qadr"])
    per_step_ms: list[float] = []
    nan_detected = False
    divergent = False
    steps_run = 0

    forward_finite = _finite(model, data)
    for k in range(steps):
        t0 = time.perf_counter()
        mujoco.mj_step(model, data)
        per_step_ms.append((time.perf_counter() - t0) * 1000.0)
        steps_run = k + 1
        if not _finite(model, data):
            nan_detected = True
            break
        x = float(data.qpos[qa + 0])
        y = float(data.qpos[qa + 1])
        z = float(data.qpos[qa + 2])
        if abs(x) > _DIVERGE_XY_M or abs(y) > _DIVERGE_XY_M or z < _DIVERGE_Z_MIN:
            divergent = True
            break

    return {
        "forward_finite": bool(forward_finite),
        "steps_run": int(steps_run),
        "steps_requested": int(steps),
        "nan_detected": bool(nan_detected),
        "divergent": bool(divergent),
        "mean_step_ms": float(np.mean(per_step_ms)) if per_step_ms else None,
        "max_step_ms": float(np.max(per_step_ms)) if per_step_ms else None,
    }


def _load_v3_factory():
    """Import the parallel random-scene module defensively.

    Returns (factory, perimeter_fn, None) on success, or (None, None, reason)
    when the module is missing / unreadable / lacks `build_random_scenes_v3()`.
    `perimeter_fn` is the module's `scene_perimeter_m(cfg)` helper when present.
    """
    if not V3_MODULE_PATH.exists():
        return None, None, f"module file not found: {V3_MODULE_PATH.name}"
    spec = importlib.util.spec_from_file_location("phys_scenes_v3_random", V3_MODULE_PATH)
    if spec is None or spec.loader is None:
        return None, None, "could not build import spec for phys_scenes_v3_random.py"
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules before exec: dataclass() resolves cls.__module__ there.
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001 - reported verbatim in the JSON report
        sys.modules.pop(spec.name, None)
        return None, None, f"import error: {type(exc).__name__}: {exc}"
    factory = getattr(mod, "build_random_scenes_v3", None)
    if factory is None:
        return None, None, "build_random_scenes_v3() not found in phys_scenes_v3_random.py"
    perimeter_fn = getattr(mod, "scene_perimeter_m", None)
    return factory, perimeter_fn, None


def _resolve_scenes(args: argparse.Namespace) -> tuple[list, str, object]:
    """Return the list of scene cfgs for the chosen source, a status note, and the
    perimeter helper (None for existing source)."""
    if args.scene_source == "existing":
        ids = args.scene_ids or [1]
        return [get_scene_v2(sid) for sid in ids], "existing v2 catalogue", None
    factory, perimeter_fn, reason = _load_v3_factory()
    if factory is None:
        raise UnverifiedModuleMissing(reason)
    cfgs = list(factory())
    if args.scene_ids:
        wanted = set(args.scene_ids)
        cfgs = [c for c in cfgs if int(getattr(c, "sid", -1)) in wanted]
    return cfgs, "v3 random scenes (parallel module)", perimeter_fn


class UnverifiedModuleMissing(Exception):
    """Raised when the v3 module is absent, so the scene family stays 未验证."""


def verify_one_scene(cfg, num_envs: int, steps: int, perimeter_fn=None) -> dict:
    """Build `num_envs` copies of one scene and run the CPU numerical checks."""
    issues: list[str] = []
    rss_before = _rss_mb()
    t0 = time.perf_counter()

    # Track geometry / path length (read from the module when available).
    L = getattr(cfg, "L", None)
    R = getattr(cfg, "R", None)
    width = getattr(cfg, "width", None)
    path_length_m: float | None = None
    path_length_source = "unavailable"
    if callable(perimeter_fn):
        try:
            path_length_m = float(perimeter_fn(cfg))
            path_length_source = "module scene_perimeter_m"
        except Exception:  # noqa: BLE001
            path_length_m = None
    if path_length_m is None and L is not None and R is not None:
        path_length_m = 2.0 * float(L) + 2.0 * math.pi * float(R)
        path_length_source = "computed from cfg.L / cfg.R"

    models: list[tuple[mujoco.MjModel, mujoco.MjData, dict]] = []
    build_errors: list[str] = []
    for i in range(num_envs):
        try:
            model, data, _track, meta = build_scene_v2_model(cfg, attach_robot=True)
            models.append((model, data, meta))
        except Exception as exc:  # noqa: BLE001
            build_errors.append(f"copy {i}: {type(exc).__name__}: {exc}")
    compile_s = time.perf_counter() - t0
    rss_after_build = _rss_mb()

    per_copy: list[dict] = []
    rollouts: list[dict] = []
    for model, data, meta in models:
        info = _count_model(model)
        per_copy.append(info)
        rollouts.append(_rollout(model, data, meta, steps))

    # Aggregate counts across all copies.
    totals = {
        "copies": len(models),
        "robot_bodies": sum(c["robot_bodies"] for c in per_copy),
        "robot_joints": sum(c["robot_joints"] for c in per_copy),
        "robot_actuators": sum(c["robot_actuators"] for c in per_copy),
        "targets": sum(1 for c in per_copy if c["target_present"]),
        "ngeom": sum(c["ngeom"] for c in per_copy),
        "nbody": sum(c["nbody"] for c in per_copy),
    }

    # Per-copy expected S1 part counts (one S1 v5 = 7 bodies / 7 joints / 2 actuators).
    EXPECT_B, EXPECT_J, EXPECT_A = 7, 7, 2
    for i, c in enumerate(per_copy):
        if c["robot_bodies"] != EXPECT_B:
            issues.append(f"copy {i}: robot bodies {c['robot_bodies']} != {EXPECT_B}")
        if c["robot_joints"] != EXPECT_J:
            issues.append(f"copy {i}: robot joints {c['robot_joints']} != {EXPECT_J}")
        if c["robot_actuators"] != EXPECT_A:
            issues.append(f"copy {i}: robot actuators {c['robot_actuators']} != {EXPECT_A}")
        if not c["target_present"] or not c["target_geom_present"]:
            issues.append(f"copy {i}: target body/geom missing")
    for i, r in enumerate(rollouts):
        if not r["forward_finite"]:
            issues.append(f"copy {i}: mj_forward produced non-finite state")
        if r["nan_detected"]:
            issues.append(f"copy {i}: NaN after {r['steps_run']} mj_step calls")
        if r["divergent"]:
            issues.append(f"copy {i}: state diverged after {r['steps_run']} mj_step calls")

    rss_after_rollout = _rss_mb()

    mean_step_ms = [r["mean_step_ms"] for r in rollouts if r["mean_step_ms"] is not None]
    scene_result = {
        "sid": int(getattr(cfg, "sid", -1)),
        "key": str(getattr(cfg, "key", "")),
        "title": str(getattr(cfg, "title", "")),
        "track_L_m": None if L is None else round(float(L), 3),
        "track_R_m": None if R is None else round(float(R), 3),
        "track_width_m": None if width is None else round(float(width), 3),
        "path_length_m": None if path_length_m is None else round(path_length_m, 3),
        "path_length_source": path_length_source,
        "compile_s": round(compile_s, 3),
        "copies_built": len(models),
        "build_errors": build_errors,
        "per_copy": per_copy,
        "totals": totals,
        "rollout": {
            "mean_step_ms": round(float(np.mean(mean_step_ms)), 4) if mean_step_ms else None,
            "max_step_ms": round(float(np.max(mean_step_ms)), 4) if mean_step_ms else None,
            "per_copy": rollouts,
        },
        "memory_mb": {
            "before": rss_before,
            "after_build": rss_after_build,
            "after_rollout": rss_after_rollout,
        },
        "ok": len(issues) == 0 and not build_errors,
        "issues": issues,
    }
    return scene_result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--scene-source", choices=("existing", "v3"), default="existing",
        help="existing: phys_scenes_v2.get_scene_v2; v3: phys_scenes_v3_random.build_random_scenes_v3()",
    )
    ap.add_argument("--scene-ids", type=int, nargs="+", default=None,
                    help="optional scene id filter (default: existing -> scene 1)")
    ap.add_argument("--num-envs", type=int, default=20,
                    help="number of independent scene copies (one S1 per copy)")
    ap.add_argument("--steps", type=int, default=30,
                    help="raw mj_step calls per copy after mj_forward")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--report", default=str(REPORT_DEFAULT),
                    help="JSON report output path")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    report_path = Path(args.report)

    report: dict = {
        "tool": "verify_v3_cpu.py",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scene_source": args.scene_source,
        "num_envs": args.num_envs,
        "steps": args.steps,
        "seed": args.seed,
        "cpu_only": True,
        "render": False,
        "window": False,
        "gpu": False,
        "status": "running",
        "exit_code": 0,
        "scenes": [],
        "notes": [],
    }

    try:
        cfgs, source_note, perimeter_fn = _resolve_scenes(args)
        report["source_note"] = source_note
        if not cfgs:
            report["status"] = "failed"
            report["notes"].append("no scenes resolved for the requested filter")
            report["exit_code"] = 2
        else:
            any_failed = False
            for cfg in cfgs:
                res = verify_one_scene(cfg, args.num_envs, args.steps, perimeter_fn)
                report["scenes"].append(res)
                tag = "OK" if res["ok"] else "FAIL"
                print(
                    f"[{tag}] sid={res['sid']} {res['key']} copies={res['copies_built']} "
                    f"compile={res['compile_s']}s "
                    f"mean_step={res['rollout']['mean_step_ms']}ms "
                    f"issues={len(res['issues'])}"
                )
                if not res["ok"]:
                    any_failed = True
            report["status"] = "failed" if any_failed else "passed"
            report["exit_code"] = 2 if any_failed else 0
    except UnverifiedModuleMissing as exc:
        # v3 module not present: explicit 未验证, non-zero but clear exit code 3.
        report["status"] = "unverified_module_missing"
        report["exit_code"] = 3
        report["notes"].append(f"未验证：模块缺失 — {exc}")
        print(f"[UNVERIFIED] 未验证：模块缺失 — {exc}")
    except Exception as exc:  # noqa: BLE001
        report["status"] = "error"
        report["exit_code"] = 1
        report["notes"].append(f"fatal: {type(exc).__name__}: {exc}")
        print(f"[ERROR] {type(exc).__name__}: {exc}")

    report["wall_s"] = round(time.perf_counter() - started, 3)

    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"REPORT -> {report_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] could not write report: {type(exc).__name__}: {exc}")
        return 1

    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
