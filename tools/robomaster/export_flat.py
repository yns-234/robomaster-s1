#!/usr/bin/env python3
"""Export a trained `robomaster.flat` policy as a RoboMaster S1 deployment bundle.

Why this exists next to `scripts/export.py`:
  `scripts/export.py` writes the joint-PD deployment contract of the Jumper
  hexapod (`control.kp / kd / effort_limit` read from each actuator's
  `stiffness` / `damping` / `force_limit` attributes).  The S1 model's actuators
  are MuJoCo XML `<velocity>` / `<position>` elements wrapped by `XmlActuator`,
  which has none of those attributes -- `scripts/export.py` stops with
  `AttributeError: 'XmlActuator' object has no attribute 'stiffness'`.
  The S1 is driven on hardware through `chassis.drive_speed(vx, vy, wz_deg)`,
  not through per-joint PD targets, so the honest contract is the velocity one
  written here.  `scripts/` stays untouched.

Outputs into --out:
    actor.onnx   [1, obs_dim] -> [1, 3]; raw observations in, mean action out
    layout.json  S1 velocity contract (schema robomaster_s1_velocity_contract/1)
    README.md    how to build the observation and map actions on the PC side
    model_N.pt   copy of the checkpoint this bundle was built from

Usage (repo root, in .venv-sim):
    python tools/robomaster/export_flat.py ^
        --checkpoint logs/robomaster_s1/robomaster.flat/<run>/model_299.pt ^
        --out "exports/robomaster_flat_v1"
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML

TASK_ID = "robomaster.flat"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.flat"
DEFAULT_OUT = REPO_ROOT.parent.parent / "exports" / "robomaster_flat_v1"

# Observation terms this contract can describe, and how the PC builds them on
# the real robot.  Anything the actor carries outside this table fails the
# export instead of shipping a bundle the deployment side cannot feed.
_SUPPORTED_TERMS = {
    "base_ang_vel": {
        "dim": 3,
        "hardware_source": "S1 IMU gyro angular velocity (rad/s), body frame; "
                           "verify axis mapping and sign on hardware",
    },
    "command": {
        "dim": 3,
        "hardware_source": "PC operator command [vx m/s, vy m/s, wz rad/s], body frame",
    },
    "actions": {
        "dim": 3,
        "hardware_source": "previous raw policy output a_{t-1}; zeros at t=0",
    },
}

_ACTION_NAMES = ("vx", "vy", "wz")


def _resolve_ckpt(raw: str | None) -> Path:
    from mjrl.checkpoint import newest_checkpoint

    if raw is None:
        ckpt = newest_checkpoint(DEFAULT_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[export] no checkpoint under {DEFAULT_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[export] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[export] checkpoint does not exist: {path}")
    return path


def _checkpoint_ref(ckpt: Path) -> dict:
    ckpt = ckpt.resolve()
    where = ckpt.relative_to(REPO_ROOT) if ckpt.is_relative_to(REPO_ROOT) else ckpt
    return {"path": str(where), "run": str(where.parent), "iteration": ckpt.stem}


def _obs_block(env) -> tuple[list[dict], int]:
    om = env.observation_manager
    names = list(om.active_terms["actor"])
    dims = [int(d[0]) for d in om.group_obs_term_dim["actor"]]
    terms, off = [], 0
    for name, dim in zip(names, dims, strict=True):
        if name not in _SUPPORTED_TERMS:
            raise SystemExit(
                f"[export] actor observation term {name!r} has no PC deployment "
                f"source; supported: {sorted(_SUPPORTED_TERMS)}"
            )
        if name == "base_lin_vel":
            raise SystemExit(
                "[export] actor observes base_lin_vel, which the S1 cannot measure"
            )
        terms.append({
            "name": name,
            "dim": dim,
            "offset": off,
            "hardware_source": _SUPPORTED_TERMS[name]["hardware_source"],
        })
        off += dim
    return terms, off


def _action_block(env, env_cfg, agent_cfg) -> dict:
    act_terms = list(env.action_manager.active_terms)
    if len(act_terms) != 1:
        raise SystemExit(f"[export] expected exactly 1 action term, got {act_terms}")
    term_name = act_terms[0]
    term = env.action_manager.get_term(term_name)
    targets = list(term.target_names)
    if len(targets) != 3:
        raise SystemExit(f"[export] expected 3 chassis actions, got {targets}")

    cfg = term.cfg
    scale = cfg.scale
    if isinstance(scale, dict):
        scale_vals = [float(scale[t]) for t in targets]
    else:
        scale_vals = [float(scale)] * len(targets)
    clip_after_scale = None
    if isinstance(cfg.clip, dict):
        clip_after_scale = {
            name: [float(cfg.clip[t][0]), float(cfg.clip[t][1])]
            for name, t in zip(_ACTION_NAMES, targets, strict=True)
        }

    return {
        "term": term_name,
        "dim": len(targets),
        "joint_order": targets,
        "names": list(_ACTION_NAMES),
        "units": ["m/s", "m/s", "rad/s"],
        "frame": "chassis body frame (x forward, y left, yaw CCW positive); "
                 "verify axes and signs on hardware before ground tests",
        "scale": dict(zip(_ACTION_NAMES, scale_vals, strict=True)),
        "clip_after_scale": clip_after_scale,
        "transform": "body_cmd[i] = clip(raw_action[i] * scale[i], clip_after_scale[i])",
        "raw_action_clip": getattr(agent_cfg, "clip_actions", None),
    }


def build_contract(env, env_cfg, agent_cfg, ckpt: Path) -> dict:
    robot = env.scene["robot"]
    obs_terms, obs_dim = _obs_block(env)
    action = _action_block(env, env_cfg, agent_cfg)

    twist = env_cfg.commands["twist"]
    ranges = twist.ranges
    command_ranges = {
        "vx": [float(ranges.lin_vel_x[0]), float(ranges.lin_vel_x[1])],
        "vy": [float(ranges.lin_vel_y[0]), float(ranges.lin_vel_y[1])],
        "wz": [float(ranges.ang_vel_z[0]), float(ranges.ang_vel_z[1])],
    }

    step_dt = float(env.step_dt)
    control = {
        "control_hz": round(1.0 / step_dt, 6),
        "control_dt": step_dt,
        "physics_dt": float(env.physics_dt),
        "decimation": int(env_cfg.decimation),
    }

    joints = list(robot.joint_names)
    action_joints = action["joint_order"]
    locked = [j for j in joints if j not in action_joints]

    actor_cfg = agent_cfg.actor
    contract = {
        "_schema": "robomaster_s1_velocity_contract/1",
        "_source": "tools/robomaster/export_flat.py -- re-export whenever the "
                   "env / robot / agent config or checkpoint changes",
        "_checkpoint": _checkpoint_ref(ckpt),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "model": "robomaster_s1",
        "robot": {
            "model_xml": str(S1_XML.relative_to(REPO_ROOT)),
            "joints": joints,
            "actuated_chassis_joints": action_joints,
            "locked_joints": locked,
            "sdk_drive": "chassis.drive_speed(vx, vy, wz_deg, timeout=...)",
            "sdk_yaw_unit": "deg/s (rad/s * 57.2957795)",
            "sdk_timeout_hint_s": [0.1, 0.2],
        },
        "control": control,
        "observation": {
            "dim": obs_dim,
            "normalization": "baked_into_onnx",
            "assembly": "concatenate terms in order below -> float32[1, dim] -> actor.onnx",
            "terms": obs_terms,
            "initial_values": {
                "actions": [0.0, 0.0, 0.0],
                "note": "actions term holds the previous raw policy output; feed the "
                        "raw ONNX output back on the next step",
            },
        },
        "action": action,
        "command_ranges_trained": command_ranges,
        "network": {
            "actor_hidden_dims": [int(h) for h in actor_cfg.hidden_dims],
            "activation": str(actor_cfg.activation),
            "obs_normalization": bool(actor_cfg.obs_normalization),
        },
        "deploy_notes": [
            "Feed RAW observations to actor.onnx: observation normalisation is baked in.",
            "Observation order: [base_ang_vel(3), command(3), actions(3)].",
            "Actions are raw policy outputs (float32[3]); map to body-frame velocity "
            "with action.scale and action.clip_after_scale, then call "
            "chassis.drive_speed(vx, vy, deg(wz), timeout).",
            "wz is trained in rad/s; chassis.drive_speed takes deg/s.",
            "Axis mapping and signs (forward +x, left +y, CCW +yaw) must be verified "
            "on the real robot in a cradle/airborne test before any ground test.",
            "Gimbal joints are locked, not controlled by this policy.",
            "This contract is for the S1 velocity-tracking task only; position-level "
            "navigation and visual tasks are separate future contracts.",
        ],
    }
    return contract


def _validate(contract: dict) -> None:
    obs = contract["observation"]
    total = sum(t["dim"] for t in obs["terms"])
    if total != obs["dim"]:
        raise SystemExit(f"[export] observation terms sum {total} != dim {obs['dim']}")
    if not any(t["name"] == "base_ang_vel" for t in obs["terms"]):
        raise SystemExit("[export] expected a base_ang_vel observation term")
    if any(t["name"] == "base_lin_vel" for t in obs["terms"]):
        raise SystemExit("[export] actor observes base_lin_vel (unmeasurable on S1)")
    act = contract["action"]
    if act["dim"] != 3 or len(act["joint_order"]) != 3:
        raise SystemExit(f"[export] expected 3 action dimensions, got {act}")
    print(
        f"[export] contract ok  obs={obs['dim']} terms="
        f"{[t['name'] for t in obs['terms']]}  act={act['dim']} "
        f"joints={act['joint_order']}  control={contract['control']['control_hz']}Hz"
    )


def _validate_onnx(path: Path, contract: dict, policy, device) -> None:
    import onnx

    m = onnx.load(str(path))
    ishape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    oshape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    if ishape[-1] != contract["observation"]["dim"]:
        raise SystemExit(
            f"[export] ONNX input {ishape} != observation dim {contract['observation']['dim']}"
        )
    if oshape[-1] != contract["action"]["dim"]:
        raise SystemExit(
            f"[export] ONNX output {oshape} != action dim {contract['action']['dim']}"
        )
    print(f"[export] ONNX shape  {ishape} -> {oshape}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("[export] WARNING: onnxruntime missing; numeric check skipped")
        return

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(8):
        x = rng.normal(0, 1, size=(1, contract["observation"]["dim"])).astype(np.float32)
        y_onnx = sess.run(None, {iname: x})[0]
        with torch.inference_mode():
            groups = getattr(policy, "obs_groups", None) or ["actor"]
            from tensordict import TensorDict

            td = TensorDict(
                {g: torch.from_numpy(x).to(device) for g in groups},
                batch_size=[x.shape[0]],
                device=device,
            )
            y_torch = policy(td).cpu().numpy()
        worst = max(worst, float(np.abs(y_onnx - y_torch).max()))
    if worst > 1e-4:
        raise SystemExit(
            f"[export] ONNX and torch policy outputs disagree, max difference {worst:.3e}"
        )
    print(f"[export] ONNX values  max difference from torch policy {worst:.2e}")


def write_readme(path: Path, contract: dict) -> None:
    o = contract["observation"]
    a = contract["action"]
    c = contract["control"]
    lines = [
        f"# RoboMaster S1 速度跟踪部署包：{contract['task']}",
        "",
        f"来源 checkpoint：`{contract['_checkpoint']['path']}`（{contract['_checkpoint']['iteration']}）",
        "由 `tools/robomaster/export_flat.py` 从活的仿真环境自动生成，**不要手改**。",
        "",
        "## 文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        f"| `actor.onnx` | 输入 `[1, {o['dim']}]` 原始观测 → 输出 `[1, {a['dim']}]` 平均动作；观测归一化已烘进图里 |",
        "| `layout.json` | 机读契约（真机 PC 端部署脚本只读它，不抄数） |",
        "| `README.md` | 本文件 |",
        f"| `{Path(contract['_checkpoint']['path']).name}` | 这份策略对应的 checkpoint 副本 |",
        "",
        "## 怎么拼观测（9 维 float32，按顺序拼接）",
        "",
        "| 区间 | 项 | 维数 | 真机上从哪来 |",
        "|---|---|---|---|",
    ]
    for t in o["terms"]:
        lines.append(
            f"| `[{t['offset']}:{t['offset'] + t['dim']}]` | `{t['name']}` | {t['dim']} | {t['hardware_source']} |"
        )
    lines += [
        "",
        "- ONNX 已经包含观测归一化（`obs_normalization`），**直接喂原始值，不要再归一化一次**。",
        "- `actions` 项是上一拍策略的**原始输出**（3 维），第一拍填 `[0, 0, 0]`。",
        "",
        "## 怎么把动作变成真机指令",
        "",
        "```",
        "body_cmd = clip(raw_action * scale, low, high)   # 逐轴，见 layout.json",
        "chassis.drive_speed(body_cmd[0], body_cmd[1], body_cmd[2] * 57.2957795, timeout=0.1~0.2)",
        "```",
        "",
        f"- 控制频率：**{c['control_hz']:.0f} Hz**（每拍 {c['control_dt'] * 1000:.0f} ms）",
        f"- 缩放 scale：{json.dumps(a['scale'])}",
        f"- 裁剪 clip_after_scale：{json.dumps(a['clip_after_scale'])}",
        "- 动作单位：`vx, vy` 米/秒，`wz` 弧度/秒；SDK 的 z 是**度/秒**，要 ×57.2958。",
        "- 指令范围（训练时用的）：" + json.dumps(contract["command_ranges_trained"]),
        "",
        "## 真机前必读",
        "",
    ]
    for note in contract["deploy_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="model_*.pt (default: newest run)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()

    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[export] checkpoint {ckpt}")
    print(f"[export] out        {out}")

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend=args.backend, device=args.device, num_envs=1, training=False)
    use_backend(res)

    import tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner

    env_cfg = tasks.load_env_cfg(TASK_ID, asset=S1_XML, play=True)
    env_cfg.scene.num_envs = 1
    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=res.device)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = tasks.load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=res.device)
        runner.load(
            str(ckpt), load_cfg={"actor": True}, strict=True, map_location=res.device
        )
        policy = runner.get_inference_policy(device=res.device)

        contract = build_contract(env, env_cfg, agent_cfg, ckpt)
        _validate(contract)

        runner.export_policy_to_onnx(str(out), "actor.onnx")
        _validate_onnx(out / "actor.onnx", contract, policy, res.device)
    finally:
        env.close()

    (out / "layout.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_readme(out / "README.md", contract)
    shutil.copy2(ckpt, out / ckpt.name)

    print(f"\n[export] done -> {out}")
    for f in sorted(out.iterdir()):
        print(f"    {f.name:<16}{f.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()