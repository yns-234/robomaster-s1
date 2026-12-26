#!/usr/bin/env python3
"""校验 `robomaster.avoid` 导出的 ONNX：签名 / opset / 动态 batch / CPU 数值范围。

本脚本**不启动训练、不依赖 GPU**；只做静态图检查 + CPU 前向。

检查项：
  1. `onnx.checker` 加载模型，打印 IR 版本、opset、producer、输入/输出张量名与形状；
  2. 核对输入/输出最后一维是否与 `layout.json` 记录的观测/动作维数一致；
  3. 确认图里**没有动态轴**（本批导出固定 batch=1）；若需要动态 batch，见文末说明；
  4. onnxruntime CPU 跑 N 组随机输入，检查输出有限、落在 [-1, 1]，并统计 min/max/mean/std；
  5. 可选 `--checkpoint <model_*.pt>`：重建仿真环境与 runner，把 ONNX 输出和 torch 确定性
     策略逐步比对（最大绝对差），阈值 1e-4。

用法（仓库根目录，`.venv-sim`）：
    # 仅静态 + CPU 随机输入范围检查
    python tools/robomaster/validate_onnx_avoid.py ^
        --onnx "exports/robomaster_sim2real/avoid_onnx/actor.onnx" ^
        --layout "exports/robomaster_sim2real/avoid_onnx/layout.json"

    # 附 checkpoint 做 torch 逐步比对（CPU 前向，不训练）
    python tools/robomaster/validate_onnx_avoid.py --onnx actor.onnx --layout layout.json ^
        --checkpoint logs/robomaster_s1/robomaster.avoid/2026-12-20_19-52-59/model_100.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Allow `from tools.robomaster...` when run as a script from anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

TASK_ID = "robomaster.avoid"


def _shape_str(tensor) -> list[int]:
    return [d.dim_value for d in tensor.type.tensor_type.shape.dim]


def inspect_graph(onnx_path: Path) -> dict:
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    graph = model.graph
    inputs = [
        {"name": i.name, "shape": _shape_str(i), "dtype": i.type.tensor_type.elem_type}
        for i in graph.input
    ]
    outputs = [
        {"name": o.name, "shape": _shape_str(o), "dtype": o.type.tensor_type.elem_type}
        for o in graph.output
    ]

    dynamic = []
    for t in list(graph.input) + list(graph.output):
        for d in t.type.tensor_type.shape.dim:
            if d.HasField("dim_param"):
                dynamic.append((t.name, d.dim_param))

    info = {
        "ir_version": model.ir_version,
        "opset": model.opset_import[0].version if model.opset_import else None,
        "producer": model.producer_name,
        "inputs": inputs,
        "outputs": outputs,
        "dynamic_axes": dynamic,
        "num_nodes": len(graph.node),
    }
    return info


def run_cpu_check(onnx_path: Path, obs_dim: int, act_dim: int, n: int = 32) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    onnx_in = sess.get_inputs()[0].shape
    onnx_out = sess.get_outputs()[0].shape
    if onnx_in[-1] != obs_dim:
        raise SystemExit(f"[validate] ONNX 输入维 {onnx_in[-1]} != 契约观测维 {obs_dim}")
    if onnx_out[-1] != act_dim:
        raise SystemExit(f"[validate] ONNX 输出维 {onnx_out[-1]} != 契约动作维 {act_dim}")

    rng = np.random.default_rng(0)
    outs = []
    bad = 0
    for _ in range(n):
        x = rng.uniform(-1.0, 1.0, size=(1, obs_dim)).astype(np.float32)
        x[:, 0:3] = rng.uniform(-2.0, 2.0, size=(1, 3))
        y = sess.run(None, {iname: x})[0]
        outs.append(y.reshape(-1))
        bad += int((~np.isfinite(y)).sum())
        bad += int((np.abs(y) > 1.0 + 1e-6).sum())
    arr = np.concatenate(outs)
    stats = {
        "n_runs": n,
        "finite": bool(bad == 0),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "out_of_range_count": int(bad),
    }
    if not stats["finite"]:
        raise SystemExit(f"[validate] ONNX 输出存在非有限或越界值：{stats}")
    return stats


def compare_with_checkpoint(onnx_path: Path, ckpt: Path, obs_dim: int, device: str) -> float:
    """重建 env/runner，把 ONNX 与 torch 确定性策略逐步比对（CPU 前向）。"""
    from dataclasses import asdict

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    import tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from tasks.robomaster.common.assets import S1_XML

    from tools.robomaster.export_onnx_avoid import (
        _validate_onnx,
        build_contract,
        _validate,
    )

    res = resolve(backend="auto", device=device, num_envs=1, training=False)
    use_backend(res)

    env_cfg = tasks.load_env_cfg(TASK_ID, asset=S1_XML, play=True)
    env_cfg.scene.num_envs = 1
    agent_cfg = tasks.load_agent_cfg(TASK_ID)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=res.device)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = tasks.load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=res.device)
        runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=res.device)
        policy = runner.get_inference_policy(device=res.device)
        contract = build_contract(env, env_cfg, agent_cfg, ckpt)
        _validate(contract)
        _validate_onnx(onnx_path, contract, policy, res.device)
    finally:
        env.close()
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True, help="actor.onnx 路径")
    parser.add_argument("--layout", type=Path, required=True, help="layout.json 路径")
    parser.add_argument("--checkpoint", type=Path, default=None, help="可选：model_*.pt 做 torch 比对")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--n", type=int, default=32, help="CPU 随机前向次数")
    args = parser.parse_args()

    if not args.onnx.is_file():
        raise SystemExit(f"[validate] ONNX 不存在：{args.onnx}")
    if not args.layout.is_file():
        raise SystemExit(f"[validate] layout.json 不存在：{args.layout}")

    contract = json.loads(args.layout.read_text(encoding="utf-8"))
    obs_dim = int(contract["observation"]["dim"])
    act_dim = int(contract["action"]["dim"])

    info = inspect_graph(args.onnx)
    print("=== ONNX 图信息 ===")
    print(json.dumps(info, indent=2, ensure_ascii=False))

    if info["dynamic_axes"]:
        print("[validate] WARNING: 检测到动态轴；本批契约假设固定 batch=1。")
    else:
        print("[validate] 动态轴：无（固定 batch=1）")

    print("\n=== CPU 随机前向范围检查 ===")
    stats = run_cpu_check(args.onnx, obs_dim, act_dim, n=args.n)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if args.checkpoint is not None:
        print("\n=== torch 逐步比对（CPU 前向） ===")
        compare_with_checkpoint(args.onnx, args.checkpoint, obs_dim, args.device)
        print("[validate] torch 与 ONNX 一致（最大差 <= 1e-4）")

    print("\n[validate] 全部通过")


# ── 动态 batch 说明（不随导出改动）──────────────────────────────────────────
# 本批 `torch.onnx.export` 写死 `dynamic_axes={}`，图的第一维是 1。若 PC 桥接需要
# 一次推理多条观测（批量仿真评测/并发），两种做法：
#   1. 推荐：保持 batch=1，在桥接循环里逐拍推理（真机 20 Hz 单条足够）；
#   2. 重新导出时给 `dynamic_axes` 加上：
#        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}
#      并在 `export_onnx_avoid.py` 的 `_export_onnx` 里替换 `dynamic_axes={}`。
# 改完必须重跑本脚本确认输入/输出仍为可变第一维、其余维不变。


if __name__ == "__main__":
    main()
