#!/usr/bin/env python3
"""把 gimbal_track 视觉学生检查点导出为可部署 ONNX + layout 契约。

导出后真机/离线 CPU 可用 onnxruntime 直接推理（无需 torch / 无需 MuJoCo）：
  image  : float32 [1, 3*frame_stack, H, W]  (RGB, [0,1], 当前帧在前)
  proprio: float32 [1, 6]                     (见 layout.json 的归一化公式)
  action : float32 [1, 2]                     (归一化云台绝对目标 yaw, pitch)

契约与训练一致（tasks/robomaster/gimbal_track/env_cfg.py）：
  * yaw_norm   = yaw_rad / radians(250)
  * pitch_norm = (pitch_rad - pitch_mid) / pitch_half
      pitch 控制范围 [-20, +35] deg -> pitch_mid = 7.5 deg, pitch_half = 27.5 deg
  * 速度观测：vel_yaw / 2.5、vel_pitch / 2.5（rad/s）
  * last_action：上一拍归一化动作（2 维），首拍为 0
  * 输出 -> 绝对目标：yaw = yaw_norm * radians(250)；
    pitch = pitch_mid + pitch_norm * pitch_half；20 Hz 每拍最多 540 deg/s * 0.05 s = 27 deg。

用法（仓库根目录，.venv-sim）：
  python tools/robomaster/export_gimbal_onnx.py \
    --checkpoint "exports/robomaster_gimbal_track/distill_v4_vel6_round1/student_best.pt" \
    --out-dir "exports/robomaster_sim2real_v3/gimbal_track_onnx_single"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
from vision_models import VisionActor  # noqa: E402

YAW_CTRL_RAD = math.radians(250.0)
PITCH_CTRL_RAD = (math.radians(-20.0), math.radians(35.0))
PITCH_MID_RAD = 0.5 * (PITCH_CTRL_RAD[0] + PITCH_CTRL_RAD[1])
PITCH_HALF_RAD = 0.5 * (PITCH_CTRL_RAD[1] - PITCH_CTRL_RAD[0])
VEL_NORM = 2.5
CONTROL_HZ = 20.0
MAX_GIMBAL_STEP_DEG = 540.0 / CONTROL_HZ  # 27 deg per 20 Hz step


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_from_checkpoint(ckpt_path: Path) -> tuple[VisionActor, dict]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    if not cfg:
        raise ValueError(f"检查点缺少 config：{ckpt_path}")
    fs = int(cfg.get("frame_stack", 1))
    student = VisionActor(
        image_height=int(cfg["image_height"]),
        image_width=int(cfg["image_width"]),
        action_dim=int(cfg.get("action_dim", 2)),
        latent_dim=int(cfg.get("latent_dim", 256)),
        proprio_dim=int(cfg.get("proprio_dim", 6)),
        residual_proprio=bool(cfg.get("residual_proprio", True)),
        spatial_softmax=bool(cfg.get("spatial_softmax", True)),
        frame_stack=fs,
    )
    student.load_state_dict(ckpt["student_state_dict"], strict=True)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    meta = {"config": cfg, "iter": ckpt.get("iter"), "teacher_checkpoint": ckpt.get("teacher_checkpoint")}
    return student, meta


def export_one(ckpt_path: Path, out_dir: Path, opset: int = 17, name: str = "actor") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = build_from_checkpoint(ckpt_path)
    cfg = meta["config"]
    fs = int(cfg.get("frame_stack", 1))
    h, w = int(cfg["image_height"]), int(cfg["image_width"])
    p_dim = int(cfg.get("proprio_dim", 6))
    if (w, h) != (224, 126) or p_dim != 6 or int(cfg.get("action_dim", 2)) != 2:
        raise ValueError(f"不支持的学生契约：image={w}x{h} proprio={p_dim} action={cfg.get('action_dim')}")

    onnx_path = out_dir / f"{name}.onnx"
    dummy_img = torch.zeros(1, 3 * fs, h, w, dtype=torch.float32)
    dummy_pro = torch.zeros(1, p_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_img, dummy_pro),
        str(onnx_path),
        input_names=["image", "proprio"],
        output_names=["action"],
        opset_version=int(opset),
        do_constant_folding=True,
        dynamic_axes={"image": {0: "batch"}, "proprio": {0: "batch"}, "action": {0: "batch"}},
    )

    import onnx
    import onnxruntime as ort

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    if in_names != ["image", "proprio"] or out_names != ["action"]:
        raise RuntimeError(f"ONNX 输入输出名不符：{in_names} -> {out_names}")

    rng = np.random.default_rng(0)
    max_abs = 0.0
    mean_abs = 0.0
    finite = True
    for k in range(8):
        img = rng.random((1, 3 * fs, h, w), dtype=np.float32)
        # 合理 proprio 范围 + 随机动作
        pro = np.zeros((1, p_dim), dtype=np.float32)
        pro[0, 0] = rng.uniform(-0.8, 0.8)
        pro[0, 1] = rng.uniform(-0.8, 0.8)
        pro[0, 2] = rng.uniform(-1.0, 1.0)
        pro[0, 3] = rng.uniform(-0.6, 0.6)
        pro[0, 4] = rng.uniform(-1.0, 1.0)
        pro[0, 5] = rng.uniform(-1.0, 1.0)
        with torch.no_grad():
            ref = model(torch.from_numpy(img), torch.from_numpy(pro)).cpu().numpy()
        got = sess.run(["action"], {"image": img, "proprio": pro})[0]
        finite = finite and bool(np.isfinite(got).all())
        d = np.abs(ref - got)
        max_abs = max(max_abs, float(d.max()))
        mean_abs += float(d.mean()) / 8.0

    # 零位/中性输入也应有限
    neutral = sess.run(["action"], {"image": np.zeros((1, 3 * fs, h, w), np.float32),
                                    "proprio": np.zeros((1, p_dim), np.float32)})[0]
    finite = finite and bool(np.isfinite(neutral).all())

    layout = {
        "schema": "robomaster_gimbal_track_onnx_layout/1",
        "task": "robomaster.gimbal_track",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_file": onnx_path.name,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": _sha256(ckpt_path),
        "checkpoint_iter": meta.get("iter"),
        "train_config": cfg,
        "inputs": {
            "image": {
                "name": "image",
                "shape": [1, 3 * fs, h, w],
                "dtype": "float32",
                "color_order": "RGB",
                "value_range": [0.0, 1.0],
                "resize": [w, h],
                "frame_stack": fs,
                "frame_order": "current, prev, ..." if fs > 1 else "current",
            },
            "proprio": {
                "name": "proprio",
                "shape": [1, p_dim],
                "dtype": "float32",
                "order": ["pos_yaw", "pos_pitch", "vel_yaw", "vel_pitch", "act_yaw", "act_pitch"],
                "normalization": {
                    "pos_yaw": "yaw_rad / (250 deg in rad)",
                    "pos_pitch": "(pitch_rad - 7.5 deg) / (27.5 deg)",
                    "vel_yaw": "vel_yaw_rad_s / 2.5",
                    "vel_pitch": "vel_pitch_rad_s / 2.5",
                    "act_yaw": "previous normalized action[0], 0 at first step",
                    "act_pitch": "previous normalized action[1], 0 at first step",
                },
            },
        },
        "outputs": {
            "action": {
                "name": "action",
                "shape": [1, 2],
                "order": ["yaw_norm", "pitch_norm"],
                "note": "归一化绝对云台目标；真机使用前按 limits 裁剪并做每拍步长限速。",
            }
        },
        "normalization": {
            "yaw_limit_rad": YAW_CTRL_RAD,
            "pitch_range_rad": list(PITCH_CTRL_RAD),
            "pitch_mid_rad": PITCH_MID_RAD,
            "pitch_half_rad": PITCH_HALF_RAD,
            "vel_norm_rad_s": VEL_NORM,
        },
        "action_to_target_rad": {
            "yaw": "clip(yaw_norm, -1, 1) * yaw_limit_rad",
            "pitch": "clip(pitch_norm, -1, 1) * pitch_half_rad + pitch_mid_rad",
            "clip_yaw_rad": [-YAW_CTRL_RAD, YAW_CTRL_RAD],
            "clip_pitch_rad": list(PITCH_CTRL_RAD),
            "max_step_rad_per_control_step": math.radians(MAX_GIMBAL_STEP_DEG),
            "control_hz": CONTROL_HZ,
            "note": "仿真与真车云台 pitch 符号/零位需按 CALIBRATION.md 实测，配置 sign 后生效。",
        },
        "parity": {"max_abs_diff_torch_vs_ort": max_abs, "mean_abs_diff": mean_abs,
                   "samples": 8, "finite": finite},
    }
    layout_path = out_dir / "layout.json"
    layout_path.write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "schema": "robomaster_gimbal_onnx_export/1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt_path),
        "onnx": str(onnx_path),
        "layout": str(layout_path),
        "opset": opset,
        "onnx_bytes": onnx_path.stat().st_size,
        "input_shapes": {i.name: i.shape for i in sess.get_inputs()},
        "output_shapes": {o.name: o.shape for o in sess.get_outputs()},
        "parity": layout["parity"],
        "neutral_action": [float(x) for x in np.asarray(neutral).reshape(-1)],
        "checks": {"onnx_checker": True, "parity_ok": bool(finite and max_abs < 1e-4)},
    }
    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--name", default="actor")
    args = ap.parse_args()
    rep = export_one(args.checkpoint, args.out_dir, args.opset, args.name)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if not rep["checks"]["parity_ok"]:
        raise SystemExit("ONNX 导出 parity 未通过")


if __name__ == "__main__":
    main()