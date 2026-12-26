#!/usr/bin/env python3
"""从 4a `robomaster.avoid` checkpoint 导出 actor ONNX（含观测归一化 + 动作裁剪）。

与 `export_flat.py` 同一套做法，但面向蛇形避障策略：
  * 观测（actor，27 维）= 陀螺角速度(3) + 障碍相对位姿/半径(15) + 目标方向/距离(3)
    + 走廊状态(3) + 上一拍动作(3)；
  * 动作（3 维）= body-frame `(vx, vy, wz)`，原始策略输出先裁剪到 [-1, 1] 再随
    契约里的 scale / clip 映射成真机速度；
  * 观测归一化（EmpiricalNormalization）已经烘进 ONNX 图，部署侧**不要再归一化一次**。

输出到 `--out`（默认 `exports/robomaster_sim2real/avoid_onnx`）：
    actor.onnx   [1, 27] 原始观测 -> [1, 3] 裁剪后平均动作
    layout.json  机读契约（观测拼接顺序、动作 scale/clip、控制频率、网络结构）
    README.md    部署侧怎么拼观测、怎么把动作映射成 S1 速度
    model_N.pt   该 checkpoint 副本

用法（仓库根目录，`.venv-sim`）：
    python tools/robomaster/export_onnx_avoid.py ^
        --checkpoint logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_100.pt ^
        --out "exports/robomaster_sim2real/avoid_onnx"

说明：
  * 默认 `--device cpu`，只做 CPU 前向；不启动 GPU 长任务。
  * 本脚本不修改任何正在训练的文件；`logs/` 下的 checkpoint 只读复制。
  * ONNX 固定 batch=1（静态形状）；如需动态 batch，见 `validate_onnx_avoid.py`
    末尾的动态轴说明。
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
import torch.nn as nn

from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML

TASK_ID = "robomaster.avoid"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.avoid"
DEFAULT_OUT = REPO_ROOT.parent.parent / "exports" / "robomaster_sim2real" / "avoid_onnx"

# actor 观测项 -> 维数与真机/仿真来源说明。
_SUPPORTED_TERMS: dict[str, dict] = {
    "base_ang_vel": {
        "dim": 3,
        "hardware_source": "S1 IMU 陀螺角速度 (rad/s)，body frame；上机前核对轴向与符号",
    },
    "obstacles": {
        "dim": 15,
        "hardware_source": "5 个障碍在 body frame 的相对 (dx/4, dy/4, r/0.3)；4a 为教师特权量，"
                           "真机视觉模型（4b）需自行输出等价量",
    },
    "goal": {
        "dim": 3,
        "hardware_source": "目标方向单位向量 + 归一化距离 (goal_x, 0)",
    },
    "corridor": {
        "dim": 3,
        "hardware_source": "走廊状态 (y/half_width, sin yaw, cos yaw)",
    },
    "actions": {
        "dim": 3,
        "hardware_source": "上一拍策略原始输出 a_{t-1}；第一拍填 [0, 0, 0]",
    },
}

_ACTION_NAMES = ("vx", "vy", "wz")


def _resolve_ckpt(raw: str | None) -> Path:
    from mjrl.checkpoint import newest_checkpoint

    if raw is None:
        ckpt = newest_checkpoint(DEFAULT_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[export-avoid] no checkpoint under {DEFAULT_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[export-avoid] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[export-avoid] checkpoint does not exist: {path}")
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
                f"[export-avoid] actor 观测项 {name!r} 没有部署来源；"
                f"支持：{sorted(_SUPPORTED_TERMS)}"
            )
        if dim != _SUPPORTED_TERMS[name]["dim"]:
            raise SystemExit(
                f"[export-avoid] {name!r} 维数 {dim} 与契约 {_SUPPORTED_TERMS[name]['dim']} 不符"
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
        raise SystemExit(f"[export-avoid] 期望 1 个动作项，得到 {act_terms}")
    term_name = act_terms[0]
    term = env.action_manager.get_term(term_name)
    targets = list(term.target_names)
    if len(targets) != 3:
        raise SystemExit(f"[export-avoid] 期望 3 个底盘动作，得到 {targets}")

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
        "frame": "底盘 body frame（x 前、y 左、yaw 逆时针为正）；上机前在支架/空转测试中核对轴向与符号",
        "scale": dict(zip(_ACTION_NAMES, scale_vals, strict=True)),
        "clip_after_scale": clip_after_scale,
        "transform": "body_cmd[i] = clip(raw_action[i] * scale[i], clip_after_scale[i])",
        "raw_action_clip": getattr(agent_cfg, "clip_actions", None),
    }


def build_contract(env, env_cfg, agent_cfg, ckpt: Path) -> dict:
    obs_terms, obs_dim = _obs_block(env)
    action = _action_block(env, env_cfg, agent_cfg)

    step_dt = float(env.step_dt)
    control = {
        "control_hz": round(1.0 / step_dt, 6),
        "control_dt": step_dt,
        "physics_dt": float(env.physics_dt),
        "decimation": int(env_cfg.decimation),
    }

    actor_cfg = agent_cfg.actor
    return {
        "_schema": "robomaster_s1_avoid_velocity_contract/1",
        "_source": "tools/robomaster/export_onnx_avoid.py — 环境/策略配置或 checkpoint 变更后需重新导出",
        "_checkpoint": _checkpoint_ref(ckpt),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": TASK_ID,
        "model": "robomaster_s1",
        "control": control,
        "observation": {
            "dim": obs_dim,
            "normalization": "baked_into_onnx",
            "assembly": "按下方顺序拼接项 -> float32[1, dim] -> actor.onnx",
            "terms": obs_terms,
            "initial_values": {
                "actions": [0.0, 0.0, 0.0],
                "note": "actions 项是上一拍策略**原始输出**；下一拍把 ONNX 输出回填。",
            },
        },
        "action": action,
        "network": {
            "actor_hidden_dims": [int(h) for h in actor_cfg.hidden_dims],
            "activation": str(actor_cfg.activation),
            "obs_normalization": bool(actor_cfg.obs_normalization),
        },
        "deploy_notes": [
            "直接喂**原始观测**给 actor.onnx：观测归一化已烘进图里，不要再归一化一次。",
            f"观测顺序：{[t['name'] for t in obs_terms]}。",
            "ONNX 输出为裁剪到 [-1, 1] 的平均动作；再按 action.scale / action.clip_after_scale "
            "映射成 body-frame 速度。",
            "wz 训练单位为 rad/s；S1 速度接口若用 deg/s，需 ×57.2957795。",
            "轴向与符号（前 +x、左 +y、逆时针 +yaw）必须先在支架/空转测试中核对，再上地面。",
            "云台关节不由本策略控制；4a 不含相机渲染，真机视觉（4b）接口在 PC 桥接服务里预留。",
            "本契约仅用于 S1 蛇形避障速度任务；定位导航/视觉任务是后续独立契约。",
        ],
    }


def _validate(contract: dict) -> None:
    obs = contract["observation"]
    total = sum(t["dim"] for t in obs["terms"])
    if total != obs["dim"]:
        raise SystemExit(f"[export-avoid] 观测项维数和 {total} != dim {obs['dim']}")
    if not any(t["name"] == "base_ang_vel" for t in obs["terms"]):
        raise SystemExit("[export-avoid] 缺少 base_ang_vel 观测项")
    act = contract["action"]
    if act["dim"] != 3 or len(act["joint_order"]) != 3:
        raise SystemExit(f"[export-avoid] 期望 3 维动作，得到 {act}")
    print(
        f"[export-avoid] 契约 OK  obs={obs['dim']} terms="
        f"{[t['name'] for t in obs['terms']]}  act={act['dim']} "
        f"joints={act['joint_order']}  control={contract['control']['control_hz']}Hz"
    )


class _ClippedActor(nn.Module):
    """ONNX 导出包装：基础模型前向 + 输出裁剪到 [-1, 1]。"""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x).clamp(-1.0, 1.0)


def _export_onnx(policy, out: Path, obs_dim: int) -> Path:
    onnx_base = policy.as_onnx(verbose=False)
    actor = _ClippedActor(onnx_base).eval()
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    onnx_path = out / "actor.onnx"
    torch.onnx.export(
        actor,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=18,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={},  # 固定 batch=1；动态 batch 见 validate_onnx_avoid.py 说明
        dynamo=False,
    )
    return onnx_path


def _validate_onnx(onnx_path: Path, contract: dict, policy, device) -> None:
    import onnx

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    ishape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    oshape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    if ishape[-1] != contract["observation"]["dim"]:
        raise SystemExit(f"[export-avoid] ONNX 输入 {ishape} != 观测维 {contract['observation']['dim']}")
    if oshape[-1] != contract["action"]["dim"]:
        raise SystemExit(f"[export-avoid] ONNX 输出 {oshape} != 动作维 {contract['action']['dim']}")
    opset = m.opset_import[0].version
    print(f"[export-avoid] ONNX 形状  {ishape} -> {oshape}  opset={opset}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("[export-avoid] WARNING: onnxruntime 缺失，跳过数值比对")
        return

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    rng = np.random.default_rng(0)
    worst = 0.0
    out_of_range = 0
    for _ in range(16):
        # 观测取值覆盖训练大致范围：角速度 ±2，障碍/目标/走廊 ∈ [-1,1]，动作 ∈ [-1,1]。
        x = rng.uniform(-1.0, 1.0, size=(1, contract["observation"]["dim"])).astype(np.float32)
        x[:, 0:3] = rng.uniform(-2.0, 2.0, size=(1, 3))
        y_onnx = sess.run(None, {iname: x})[0]
        with torch.inference_mode():
            from tensordict import TensorDict

            td = TensorDict(
                {"actor": torch.from_numpy(x).to(device)},
                batch_size=[x.shape[0]],
                device=device,
            )
            y_torch = policy(td).detach().cpu().numpy()
        y_torch_clip = np.clip(y_torch, -1.0, 1.0)
        worst = max(worst, float(np.abs(y_onnx - y_torch_clip).max()))
        out_of_range += int((np.abs(y_onnx) > 1.0 + 1e-6).sum())
    if worst > 1e-4:
        raise SystemExit(f"[export-avoid] ONNX 与 torch 策略输出不一致，最大差 {worst:.3e}")
    if out_of_range > 0:
        raise SystemExit(f"[export-avoid] ONNX 输出 {out_of_range} 个值超出 [-1, 1]")
    print(f"[export-avoid] ONNX 数值  与 torch 策略最大差 {worst:.2e}（裁剪后），全部落在 [-1,1]")


def write_readme(path: Path, contract: dict) -> None:
    o = contract["observation"]
    a = contract["action"]
    c = contract["control"]
    lines = [
        f"# RoboMaster S1 蛇形避障部署包：{contract['task']}",
        "",
        f"来源 checkpoint：`{contract['_checkpoint']['path']}`（{contract['_checkpoint']['iteration']}）",
        "由 `tools/robomaster/export_onnx_avoid.py` 从活的仿真环境自动生成，**不要手改**。",
        "",
        "## 文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        f"| `actor.onnx` | 输入 `[1, {o['dim']}]` 原始观测 → 输出 `[1, {a['dim']}]` 裁剪后平均动作；观测归一化已烘进图里 |",
        "| `layout.json` | 机读契约（真机 PC 端部署脚本只读它，不抄数） |",
        "| `README.md` | 本文件 |",
        f"| `{Path(contract['_checkpoint']['path']).name}` | 这份策略对应的 checkpoint 副本 |",
        "",
        "## 怎么拼观测（27 维 float32，按顺序拼接）",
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
        "- ONNX 已经包含观测归一化，**直接喂原始值，不要再归一化一次**。",
        "- `actions` 项是上一拍策略的**原始输出**（3 维），第一拍填 `[0, 0, 0]`。",
        "",
        "## 怎么把动作变成真机指令",
        "",
        "```",
        "raw = actor.onnx(obs)                      # 已裁剪到 [-1, 1]",
        "body_cmd = clip(raw * scale, low, high)    # 逐轴，见 layout.json",
        "# S1 速度接口（路线 B：SBus + ESP32 桥接）：ch1 左右 / ch2 前后 / ch3 云台上下 /",
        "# ch4 云台左右 / ch5 速度 / ch6 模式 / ch7 底盘使能；wz 若用 deg/s 需 ×57.2958。",
        "```",
        "",
        f"- 控制频率：**{c['control_hz']:.0f} Hz**（每拍 {c['control_dt'] * 1000:.0f} ms）",
        f"- 缩放 scale：{json.dumps(a['scale'])}",
        f"- 裁剪 clip_after_scale：{json.dumps(a['clip_after_scale'])}",
        "- 动作单位：`vx, vy` 米/秒，`wz` 弧度/秒。",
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
    parser.add_argument("--checkpoint", default=None, help="model_*.pt（默认取最新 run）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()

    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[export-avoid] checkpoint {ckpt}")
    print(f"[export-avoid] out        {out}")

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

        onnx_path = _export_onnx(policy, out, contract["observation"]["dim"])
        _validate_onnx(onnx_path, contract, policy, res.device)
    finally:
        env.close()

    (out / "layout.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_readme(out / "README.md", contract)
    shutil.copy2(ckpt, out / ckpt.name)

    print(f"\n[export-avoid] done -> {out}")
    for f in sorted(out.iterdir()):
        print(f"    {f.name:<16}{f.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
