#!/usr/bin/env python3
"""4a 低维教师策略的 DR 对照评估（名义 / eval / robot_conservative）。

对 `robomaster.avoid` 蛇形避障策略，在同一 checkpoint 上分别跑：

* ``nominal``     —— 纯 play=True 标称环境，不叠加任何 DR 覆盖；
* ``eval``        —— v2 `eval` 档（标称坍缩值，与 nominal 应基本一致，作 sanity）；
* ``robot_conservative`` —— v2 真机保守档（收窄扰动、包络下调、延迟 0..2 步）。

每档并行跑 ``--episodes`` 个随机布局，记录 outcome / success / collision /
oob / timeout / mean_duration / max_abs_y 等，写到 exports v2 `dr_eval/`。

DR 接线说明：本脚本在评测 harness 内**复制并修改 env_cfg 副本**，不改动任何
训练文件；哪些取值真正进入环境（wired）、哪些只是张量级等效（tensor_equiv）、
哪些受结构限制仅登记（reserved），由 `sim2real_v2.apply_to_env_cfg` 返回清单。

用法（仓库根目录，`.venv-sim`）：

    # dry inspect：只打印各档 DR 取值与接线状态，不 rollout
    python tools/robomaster/eval_dr_avoid.py --dry-inspect

    # 正式对照评估（CPU；GPU 需先满足锁目录约定，见 --device cuda）
    python tools/robomaster/eval_dr_avoid.py --episodes 32 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mjrl.checkpoint import newest_checkpoint
from tasks.paths import REPO_ROOT
from tasks.robomaster.common.assets import S1_XML
from tasks.robomaster.common.sim2real_v2 import apply_to_env_cfg, get_profile_v2
from tools.robomaster.eval_avoid import (
    _load_policy,
    _rollout_first_episodes,
    _summarise,
)

TASK_ID = "robomaster.avoid"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.avoid"
DEFAULT_OUT = REPO_ROOT.parent.parent / "exports" / "robomaster_sim2real_v2" / "dr_eval"
TRAIN_EPISODE_LENGTH_S = 20.0

# GPU 锁目录约定（与另两个训练 Agent 避让 8GB 显存）。
GPU_LOCK_DIR = (Path(__file__).resolve().parents[2] / '.gpu_train.lock')
GPU_LOCK_TIMEOUT_S = 45 * 60


def _resolve_ckpt(raw: str | None) -> Path:
    if raw is None:
        ckpt = newest_checkpoint(DEFAULT_LOG_ROOT)
        if ckpt is None:
            raise SystemExit(f"[dr-eval] no checkpoint under {DEFAULT_LOG_ROOT}")
        return ckpt
    path = Path(raw)
    if path.is_dir():
        ckpt = newest_checkpoint(path)
        if ckpt is None:
            raise SystemExit(f"[dr-eval] no model_*.pt inside {path}")
        return ckpt
    if not path.is_file():
        raise SystemExit(f"[dr-eval] checkpoint does not exist: {path}")
    return path


class _GpuLock:
    """GPU 任务锁目录；CPU 路径不使用。超时视为过期可接管。"""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.acquired = False

    def __enter__(self) -> "_GpuLock":
        if not self.enabled:
            return self
        start = time.monotonic()
        while True:
            try:
                GPU_LOCK_DIR.mkdir(parents=False, exist_ok=False)
                self.acquired = True
                return self
            except FileExistsError:
                age = time.monotonic() - start
                if age > GPU_LOCK_TIMEOUT_S:
                    # 超时视为过期：清掉旧锁再建。
                    import shutil
                    shutil.rmtree(GPU_LOCK_DIR, ignore_errors=True)
                    continue
                print(f"[dr-eval] GPU 锁被占用，10s 后重试（已等 {age:.0f}s）")
                time.sleep(10)

    def __exit__(self, *_exc) -> None:
        if self.acquired:
            import shutil
            shutil.rmtree(GPU_LOCK_DIR, ignore_errors=True)


def _build_env(tasks_mod, res, num_envs: int, profile_name: str):
    """构造 env_cfg；nominal 不覆盖，其余按 v2 档接线。返回 (env, wiring)。"""
    from mjlab.envs import ManagerBasedRlEnv

    env_cfg = tasks_mod.load_env_cfg(
        TASK_ID, asset=S1_XML, play=True, task_args={"play_random": True},
    )
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = TRAIN_EPISODE_LENGTH_S

    wiring: dict = {"wired": [], "tensor_equiv": [], "reserved": []}
    if profile_name != "nominal":
        profile = get_profile_v2(profile_name)
        wiring = apply_to_env_cfg(env_cfg, profile, task="avoid")

    env = ManagerBasedRlEnv(cfg=env_cfg, device=res.device)
    return env, wiring


def run_profile(tasks_mod, agent_cfg, res, ckpt: Path, profile_name: str,
                episodes: int, seed: int) -> dict:
    torch.manual_seed(seed)
    env, wiring = _build_env(tasks_mod, res, episodes, profile_name)
    try:
        wrapped, policy = _load_policy(tasks_mod, env, agent_cfg, ckpt, res.device)
        records, _ = _rollout_first_episodes(policy, env, wrapped)
        summary = _summarise(records, "random")
    finally:
        env.close()
    return {"profile": profile_name, "summary": summary, "per_episode": records,
            "wiring": wiring}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="model_*.pt（默认最新 4a run）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录")
    ap.add_argument("--episodes", type=int, default=32, help="每档并行局数")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--profiles", nargs="+",
                    default=["nominal", "eval", "robot_conservative"],
                    choices=["nominal", "eval", "robot_conservative"])
    ap.add_argument("--dry-inspect", action="store_true",
                    help="只打印 DR 接线清单，不 rollout")
    args = ap.parse_args()

    ckpt = _resolve_ckpt(args.checkpoint).resolve()
    print(f"[dr-eval] checkpoint {ckpt}")

    from mjrl.backend.resolve import resolve
    from mjrl.backend.select import use_backend

    res = resolve(backend=args.backend, device=args.device, num_envs=1, training=False)
    use_backend(res)

    import tasks
    agent_cfg = tasks.load_agent_cfg(TASK_ID)

    if args.dry_inspect:
        for name in args.profiles:
            env_cfg = tasks.load_env_cfg(
                TASK_ID, asset=S1_XML, play=True, task_args={"play_random": True})
            wiring = {"wired": [], "tensor_equiv": [], "reserved": []}
            if name != "nominal":
                wiring = apply_to_env_cfg(env_cfg, get_profile_v2(name), task="avoid")
            print(f"\n=== dry inspect: {name} ===")
            for sec in ("wired", "tensor_equiv", "reserved"):
                print(f"  [{sec}]")
                for item in wiring[sec]:
                    print(f"    - {item['key']} @ {item['location']}: {item['value']}")
        return

    use_gpu = str(res.device).startswith("cuda")
    results: dict = {"schema": "robomaster_dr_eval_avoid/1", "created":
                     datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "checkpoint": str(ckpt), "control_hz": 20.0,
                     "episodes_per_profile": args.episodes, "device": str(res.device),
                     "profiles": {}}

    with _GpuLock(enabled=use_gpu):
        for name in args.profiles:
            t0 = time.monotonic()
            print(f"\n[dr-eval] === {name} ({args.episodes} envs) ===")
            payload = run_profile(tasks, agent_cfg, res, ckpt, name, args.episodes, args.seed)
            payload["wall_time_s"] = round(time.monotonic() - t0, 2)
            results["profiles"][name] = payload
            s = payload["summary"]
            print(f"[dr-eval] {name} success={s['success_rate']} collision={s['collision_rate']} "
                  f"oob={s['out_of_bounds_rate']} timeout={s['timeout_rate']} "
                  f"mean_dur={s['mean_duration_s']}s max|y|={s['mean_max_abs_y']}")

    args.out.mkdir(parents=True, exist_ok=True)
    # 每档一份 + 汇总一份。
    for name, payload in results["profiles"].items():
        (args.out / f"avoid_{name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "avoid_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[dr-eval] wrote {args.out}")


if __name__ == "__main__":
    main()
