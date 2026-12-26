"""CPU-only numerical verification for the v3 env layer: 5 scenes x N copies, each
copy = one S1 + one rich random target (shape / size / colour / texture / motion
randomised through ``targets_v3_random``).

This script does NOT modify any existing file. It builds lanes through the new
``phys_scenes_v3_env`` module and checks:

  * every copy compiles; ``mj_forward`` + N raw ``mj_step`` calls stay finite and
    do not diverge;
  * per-copy robot body / joint / actuator counts, target body presence,
    ngeom / nbody / njnt / nu;
  * compile time, per-step CPU physics time, RSS memory;
  * the target really moves (world pose differs before vs after the rollout);
  * shape / texture / motion-mode diversity across all sampled targets.

Hard rules honoured:
  * CPU only. No MuJoCo desktop window, no ``mujoco.Renderer``, no render, no
    screenshot, no GPU, no closed-loop policy / evaluation.
  * Single invocation targets < 2 minutes. Use ``--num-envs 2`` for a fast smoke
    first; the real check then runs the default ``--num-envs 20``.
  * Every conclusion comes from a real run. Anything not exercised is recorded
    as ``未验证`` instead of estimated.

Exit codes
----------
  0  all requested scenes built and passed the finite / divergence / count checks.
  2  scenes ran, but one or more failed a check.
  3  env / target module missing or unimportable ("未验证：模块缺失").
  1  unexpected fatal error.

Usage
-----
  python verify_v3_env_cpu.py --num-envs 2 --steps 10
  python verify_v3_env_cpu.py --num-envs 20 --steps 30
  python verify_v3_env_cpu.py --scene-ids 201 202 --num-envs 20 --steps 30 \
      --report D:\\robomaster project\\train_runs\\v3_random\\verify_v3_env_cpu_report.json
"""

from __future__ import annotations

import argparse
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
for _p in (str(THIS_DIR), str(REPO_ROOT), str(REPO_ROOT / "tools" / "robomaster" / "world_track")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REPORT_DEFAULT = (Path(__file__).resolve().parents[3].joinpath('train_runs', 'v3_random', 'verify_v3_env_cpu_report.json'))

# Imported after path setup so the missing-module exit path stays explicit.
try:
    import phys_scenes_v3_env as env_mod  # noqa: E402
    from phys_scenes_v3_random import build_random_scenes_v3  # noqa: E402
except Exception as exc:  # noqa: BLE001
    env_mod = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _IMPORT_ERROR = None

# Divergence guard: robot leaving this 120 m box or sinking through the floor.
_DIVERGE_XY_M = 60.0
_DIVERGE_Z_MIN = -0.05
# Target displacement below this (m) after the rollout counts as "not moving"
# (pause_pulse may sit still during its off-duty window; reported, not fatal).
_TGT_MOVE_EPS = 1e-3


def _rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001
        return None


def _finite(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    arrays = [np.asarray(data.qpos), np.asarray(data.qvel)]
    if model.nu > 0:
        arrays.append(np.asarray(data.act))
    return all(np.isfinite(a).all() for a in arrays)


def _count_model(model: mujoco.MjModel) -> dict:
    info = {
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "njnt": int(model.njnt),
        "nu": int(model.nu),
        "robot_bodies": 0,
        "robot_joints": 0,
        "robot_actuators": 0,
        "target_present": False,
        "target_geom_count": 0,
    }
    for b in range(model.nbody):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if nm in env_mod.ROBOT_BODIES:
            info["robot_bodies"] += 1
    for j in range(model.njnt):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if nm in env_mod.ROBOT_JOINTS:
            info["robot_joints"] += 1
    for a in range(model.nu):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or ""
        if nm in env_mod.ROBOT_ACTUATORS:
            info["robot_actuators"] += 1
    return info


def _rollout(lane, steps: int) -> dict:
    """Raw mj_step loop on one lane; advance the mocap target with physical time."""
    model, data = lane.model, lane.data
    qa = lane.root_qadr
    per_step_ms: list[float] = []
    nan_detected = False
    divergent = False
    steps_run = 0

    p0 = lane.target_pose().copy()
    forward_finite = _finite(model, data)

    for k in range(steps):
        t0 = time.perf_counter()
        mujoco.mj_step(model, data)
        per_step_ms.append((time.perf_counter() - t0) * 1000.0)
        steps_run = k + 1

        # Advance the rich target along its v3 motion pattern at physical time.
        lane.t_sim = float(data.time)
        lane._place_target()

        if not _finite(model, data):
            nan_detected = True
            break
        x = float(data.qpos[qa + 0])
        y = float(data.qpos[qa + 1])
        z = float(data.qpos[qa + 2])
        if abs(x) > _DIVERGE_XY_M or abs(y) > _DIVERGE_XY_M or z < _DIVERGE_Z_MIN:
            divergent = True
            break

    mujoco.mj_forward(model, data)
    p1 = lane.target_pose().copy()
    displacement = float(np.linalg.norm(p1 - p0))

    return {
        "forward_finite": bool(forward_finite),
        "steps_run": int(steps_run),
        "steps_requested": int(steps),
        "nan_detected": bool(nan_detected),
        "divergent": bool(divergent),
        "mean_step_ms": float(np.mean(per_step_ms)) if per_step_ms else None,
        "max_step_ms": float(np.max(per_step_ms)) if per_step_ms else None,
        "target_displacement_m": round(displacement, 5),
        "target_moved": bool(displacement > _TGT_MOVE_EPS),
    }


def verify_one_scene(sid: int, num_envs: int, steps: int, seed: int) -> dict:
    issues: list[str] = []
    rss_before = _rss_mb()
    t0 = time.perf_counter()

    from phys_scenes_v3_random import get_scene_v3
    cfg = get_scene_v3(sid)
    lanes: list[env_mod.V3Lane] = []
    build_errors: list[str] = []
    for i in range(num_envs):
        try:
            lanes.append(env_mod.V3Lane(cfg, seed=seed + sid * 1000 + i * 97))
        except Exception as exc:  # noqa: BLE001
            build_errors.append(f"copy {i}: {type(exc).__name__}: {exc}")
    compile_s = time.perf_counter() - t0
    rss_after_build = _rss_mb()

    per_copy: list[dict] = []
    rollouts: list[dict] = []
    shape_counts: dict[str, int] = {}
    texture_counts: dict[str, int] = {}
    motion_counts: dict[str, int] = {}

    EXPECT_B, EXPECT_J, EXPECT_A = 7, 7, 2
    for i, lane in enumerate(lanes):
        info = _count_model(lane.model)
        feat = lane.target_feature()
        tgt = feat["target"]
        mot = feat["motion"]
        info["target_present"] = lane.target_body_id() >= 0
        info["target_geom_count"] = len(lane.target_geom_ids())
        info["feature"] = {
            "shape": tgt["shape"],
            "texture": tgt["texture"],
            "motion": mot["mode"],
            "radius": tgt["radius"],
            "dims": tgt["dims"],
            "rgba": tgt["rgba"],
            "accent": tgt["accent"],
            "n_parts": len(tgt.get("parts", [])),
        }
        shape_counts[tgt["shape"]] = shape_counts.get(tgt["shape"], 0) + 1
        texture_counts[tgt["texture"]] = texture_counts.get(tgt["texture"], 0) + 1
        motion_counts[mot["mode"]] = motion_counts.get(mot["mode"], 0) + 1

        roll = _rollout(lane, steps)
        per_copy.append(info)
        rollouts.append(roll)

        if info["robot_bodies"] != EXPECT_B:
            issues.append(f"copy {i}: robot bodies {info['robot_bodies']} != {EXPECT_B}")
        if info["robot_joints"] != EXPECT_J:
            issues.append(f"copy {i}: robot joints {info['robot_joints']} != {EXPECT_J}")
        if info["robot_actuators"] != EXPECT_A:
            issues.append(f"copy {i}: robot actuators {info['robot_actuators']} != {EXPECT_A}")
        if not info["target_present"]:
            issues.append(f"copy {i}: rich target body missing")
        if info["target_geom_count"] < 1:
            issues.append(f"copy {i}: target has no geom")
        if not roll["forward_finite"]:
            issues.append(f"copy {i}: mj_forward produced non-finite state")
        if roll["nan_detected"]:
            issues.append(f"copy {i}: NaN after {roll['steps_run']} mj_step calls")
        if roll["divergent"]:
            issues.append(f"copy {i}: state diverged after {roll['steps_run']} mj_step calls")
        if not roll["target_moved"]:
            # Not fatal: pause_pulse can be stationary in its off-duty window.
            issues.append(f"copy {i}: target displacement {roll['target_displacement_m']} m "
                          f"(below {_TGT_MOVE_EPS}; check motion mode {mot['mode']})")

    rss_after_rollout = _rss_mb()
    mean_step_ms = [r["mean_step_ms"] for r in rollouts if r["mean_step_ms"] is not None]

    totals = {
        "copies": len(lanes),
        "robot_bodies": sum(c["robot_bodies"] for c in per_copy),
        "robot_joints": sum(c["robot_joints"] for c in per_copy),
        "robot_actuators": sum(c["robot_actuators"] for c in per_copy),
        "targets": sum(1 for c in per_copy if c["target_present"]),
        "ngeom": sum(c["ngeom"] for c in per_copy),
        "nbody": sum(c["nbody"] for c in per_copy),
    }

    cfg0 = lanes[0].cfg if lanes else None
    scene_result = {
        "sid": sid,
        "key": str(getattr(cfg0, "key", "")),
        "title": str(getattr(cfg0, "title", "")),
        "compile_s": round(compile_s, 3),
        "copies_built": len(lanes),
        "build_errors": build_errors,
        "per_copy": per_copy,
        "totals": totals,
        "rollout": {
            "mean_step_ms": round(float(np.mean(mean_step_ms)), 4) if mean_step_ms else None,
            "max_step_ms": round(float(np.max(mean_step_ms)), 4) if mean_step_ms else None,
            "per_copy": rollouts,
        },
        "target_distribution": {
            "shape": dict(sorted(shape_counts.items())),
            "texture": dict(sorted(texture_counts.items())),
            "motion": dict(sorted(motion_counts.items())),
        },
        "memory_mb": {"before": rss_before, "after_build": rss_after_build,
                      "after_rollout": rss_after_rollout},
        "ok": len(issues) == 0 and not build_errors,
        "issues": issues,
    }
    for lane in lanes:
        lane.close()
    return scene_result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-ids", type=int, nargs="+", default=None,
                    help="v3 scene ids (default 201..205)")
    ap.add_argument("--num-envs", type=int, default=20,
                    help="independent copies per scene (one S1 + one target each)")
    ap.add_argument("--steps", type=int, default=30,
                    help="raw mj_step calls per copy after mj_forward")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--report", default=str(REPORT_DEFAULT))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    report_path = Path(args.report)

    report: dict = {
        "tool": "verify_v3_env_cpu.py",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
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
        "unverified": [],
    }

    if env_mod is None:
        report["status"] = "unverified_module_missing"
        report["exit_code"] = 3
        report["notes"].append(f"未验证：模块缺失 — {_IMPORT_ERROR}")
    else:
        try:
            if args.scene_ids:
                scene_ids = args.scene_ids
            else:
                scene_ids = [c.sid for c in build_random_scenes_v3()]
            any_failed = False
            global_shape: dict[str, int] = {}
            global_texture: dict[str, int] = {}
            global_motion: dict[str, int] = {}

            for sid in scene_ids:
                res = verify_one_scene(sid, args.num_envs, args.steps, args.seed)
                report["scenes"].append(res)
                for k, v in res["target_distribution"]["shape"].items():
                    global_shape[k] = global_shape.get(k, 0) + v
                for k, v in res["target_distribution"]["texture"].items():
                    global_texture[k] = global_texture.get(k, 0) + v
                for k, v in res["target_distribution"]["motion"].items():
                    global_motion[k] = global_motion.get(k, 0) + v
                tag = "OK" if res["ok"] else "FAIL"
                print(f"[{tag}] sid={res['sid']} {res['key']} copies={res['copies_built']} "
                      f"compile={res['compile_s']}s mean_step={res['rollout']['mean_step_ms']}ms "
                      f"issues={len(res['issues'])}", flush=True)
                if not res["ok"]:
                    any_failed = True

            report["global_target_distribution"] = {
                "shape": dict(sorted(global_shape.items())),
                "texture": dict(sorted(global_texture.items())),
                "motion": dict(sorted(global_motion.items())),
            }
            report["status"] = "failed" if any_failed else "passed"
            report["exit_code"] = 2 if any_failed else 0

            # Honest unverified list (not exercised by this CPU probe).
            report["unverified"] = [
                "闭环策略跟踪性能：未加载任何策略/教师学生网络，未出跟踪误差/进度/碰障指标。",
                "渲染与视觉：未创建 Renderer/桌面窗口，未出 RGB 帧，未做相机视线 mj_ray 检查。",
                "长距离全程遍历：短探针仅从出生平地起步，各坡道/台阶/沟渠/hfield 段端到端通行能力未连续长 rollout 验证。",
                "GPU 训练/评估：未跑 PPO/蒸馏/评测 sweep；8 GB 显存下稳态训练内存占用未测。",
                "真机部署：未接实体 S1；几何参数保持真机可部署接口与安全限位，但未上真机验证。",
                "目标沿环线自主跟随：当前目标按世界坐标系内的 v3 运动模式推进，未自动沿体育场环线绕圈。",
            ]
        except Exception as exc:  # noqa: BLE001
            report["status"] = "error"
            report["exit_code"] = 1
            report["notes"].append(f"fatal: {type(exc).__name__}: {exc}")
            print(f"[ERROR] {type(exc).__name__}: {exc}")

    report["wall_s"] = round(time.perf_counter() - started, 3)

    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"REPORT -> {report_path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] could not write report: {type(exc).__name__}: {exc}")
        return 1

    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
