#!/usr/bin/env python3
"""4b 视觉学生的图像 DR 对照评估（名义 / vision_dr）。

在 `robomaster.vision_avoid` 随机布局上跑学生策略：
  * ``nominal`` ：原始渲染 RGB，不叠加图像退化；
  * ``vision_dr``：在送入学生前，对观测张量叠加 v2 保守档视觉 DR（亮度/对比度/
    饱和度/伽马/曝光/色偏/传感器噪声），张量级等效实现。

张量级已实现 vs 受限项（如实标注）
────────────────────────────────
* 已实现（观测张量层）：brightness / contrast / saturation / gamma / exposure /
  color_cast / 高斯噪声。
* 受限/未在本评测实现：径向畸变（需重映射网格）、运动模糊（需时域帧混合）、
  低帧率丢帧（需跳帧策略）、光照方向/阴影/材质颜色/反光（需改渲染场景）。
  这些在 `sim2real_v2` 配置里登记为 reserved，上机前需在渲染器层或真机标定。

用法（仓库根目录，`.venv-sim`）：

    python tools/robomaster/eval_dr_vision.py --episodes 16 --device cpu \
        --out "exports/robomaster_sim2real_v2/dr_eval"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tasks.robomaster.common.sim2real_v2 import get_profile_v2
from tools.robomaster.train_vision_distill import _make_env, _rollout_student, _summarise, _wrap
from tools.robomaster.vision_models import load_student_checkpoint

TASK_ID = "robomaster.vision_avoid"
DEFAULT_CKPT = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_vision_4b', 'distill', 'student_best.pt'))


def _sample_range(rng: torch.Generator, lo: float, hi: float) -> float:
    if hi <= lo:
        return lo
    return float(lo + (hi - lo) * torch.rand(1, generator=rng).item())


class DriftActor:
    """在学生前向之前叠加张量级图像 DR。"""

    def __init__(self, base: torch.nn.Module, vision_cfg: dict, seed: int):
        self.base = base
        self.cfg = vision_cfg
        self.rng = torch.Generator().manual_seed(seed)

    def act(self, image: torch.Tensor) -> torch.Tensor:
        x = image.clone().float()
        c = self.cfg
        b = _sample_range(self.rng, *c["brightness_range"])
        co = _sample_range(self.rng, *c["contrast_range"])
        sat = _sample_range(self.rng, *c["saturation_range"])
        gamma = _sample_range(self.rng, *c["gamma_range"])
        expo = _sample_range(self.rng, *c["exposure_range"])
        cast = [_sample_range(self.rng, *c["color_cast"]) for _ in range(3)]
        # 亮度 + 曝光
        x = x * b * expo
        # 对比度
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * co + mean
        # 饱和度（Rec.601 luma）
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = gray + sat * (x - gray)
        # 色偏（逐通道）
        for ch in range(3):
            x[:, ch] = x[:, ch] + cast[ch]
        # 伽马
        x = torch.clamp(x, 1e-4, 1.0).pow(gamma)
        # 传感器噪声（config 噪声标准差按 0..255 标度，转 /255）
        if c["noise_std"] > 0:
            x = x + torch.randn(x.shape, generator=self.rng) * (c["noise_std"] / 255.0)
        return self.base.act(torch.clamp(x, 0.0, 1.0))


def run_profile(student, ckpt: Path, episodes: int, profile_name: str,
                device: str, seed: int) -> dict:
    image_w, image_h = student.image_width, student.image_height
    env = _make_env(episodes, play=True, play_random=True,
                    image_width=image_w, image_height=image_h, device=device)
    try:
        wrapped = _wrap(env)
        actor = student
        wiring: dict = {"tensor_equiv": [], "reserved": []}
        if profile_name == "vision_dr":
            from dataclasses import asdict
            vcfg = asdict(get_profile_v2("robot_conservative").vision)
            actor = DriftActor(student, vcfg, seed)
            wiring["tensor_equiv"] = ["brightness", "contrast", "saturation", "gamma",
                                       "exposure", "color_cast", "sensor_noise"]
            wiring["reserved"] = ["radial_distortion", "motion_blur", "low_frame_rate",
                                   "lighting_direction", "shadow", "material_color", "reflection"]
        records, _ = _rollout_student(actor, env, wrapped)
        summary = _summarise(records)
    finally:
        env.close()
    return {"profile": profile_name, "checkpoint": str(ckpt), "summary": summary,
            "per_episode": records, "wiring": wiring}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--profiles", nargs="+", default=["nominal", "vision_dr"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ckpt = args.checkpoint.resolve()
    torch.manual_seed(args.seed)
    student = load_student_checkpoint(ckpt, device=args.device)
    print(f"[eval-dr-vision] student {ckpt} image={student.image_width}x{student.image_height}")

    results = {"schema": "robomaster_dr_eval_vision/1",
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "checkpoint": str(ckpt), "device": args.device,
               "episodes_per_profile": args.episodes, "profiles": {}}

    for name in args.profiles:
        t0 = time.monotonic()
        print(f"[eval-dr-vision] === {name} ({args.episodes} envs) ===")
        payload = run_profile(student, ckpt, args.episodes, name, args.device, args.seed)
        payload["wall_time_s"] = round(time.monotonic() - t0, 2)
        results["profiles"][name] = payload
        s = payload["summary"]
        print(f"[eval-dr-vision] {name} success={s['success_rate']} collision={s['collision_rate']} "
              f"oob={s['out_of_bounds_rate']} timeout={s['timeout_rate']} "
              f"mean_dur={s['mean_duration_s']}s max|y|={s['mean_max_abs_y']}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "vision_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, payload in results["profiles"].items():
        (args.out / f"vision_{name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval-dr-vision] wrote {args.out}")


if __name__ == "__main__":
    main()
