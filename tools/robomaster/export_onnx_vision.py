#!/usr/bin/env python3
"""4b 视觉学生策略导出 ONNX（CPU 前向，不启动训练/不连真机）。

输入：``[1, 3, 54, 96]`` float32 图像张量（NCHW，像素已归一化到 [0,1]，
对应 S1 前视相机 16:9 画面；真机取流后按同样方式 /255）。
输出：``[1, 3]`` 裁剪到 [-1, 1] 的底盘归一化动作 ``(vx, vy, wz)``；再按 4a
速度契约的 scale / clip 映射成 body-frame 物理速度（见 layout_vision.json）。

与低维 actor 不同，视觉学生没有观测归一化层；图像 [0,1] 归一化在预处理侧
完成，动作裁剪 [-1,1] 烘进 ONNX 图。

用法（仓库根目录，`.venv-sim`）：

    python tools/robomaster/export_onnx_vision.py \
        --checkpoint "exports/robomaster_vision_4b/distill/student_best.pt" \
        --out "exports/robomaster_sim2real_v2/vision_onnx"

说明：
  * 默认 CPU；不改动任何训练文件；checkpoint 只读复制。
  * ONNX 固定 batch=1；如需动态 batch 见 validate_onnx_avoid.py 末尾说明。
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import sys

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.robomaster.vision_models import load_student_checkpoint

# 4a 速度契约（与 exports/robomaster_sim2real/avoid_onnx/layout.json 对齐）。
# 视觉学生回归的是教师归一化动作，物理映射沿用同一套 scale / clip。
_ACTION_SCALE = {"vx": 0.5, "vy": 0.5, "wz": 1.5}
_ACTION_CLIP = {"vx": [-0.36, 0.5], "vy": [-0.4, 0.4], "wz": [-1.5, 1.5]}


class _ClippedVisionActor(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x).clamp(-1.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="student_best.pt")
    ap.add_argument("--out", type=Path, required=True, help="输出目录")
    ap.add_argument("--n", type=int, default=32, help="CPU 随机前向次数")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[export-vision] checkpoint {ckpt}")

    student = load_student_checkpoint(ckpt, device="cpu")
    h, w = student.image_height, student.image_width
    print(f"[export-vision] image {w}x{h} action_dim={student.action_dim}")

    # ONNX 静态导出不支持输出尺寸不可整除输入的 AdaptiveAvgPool2d（7x12 -> 4x4）。
    # 导出副本里把该池化替换为：零填充 H 7->8，再固定 AvgPool(2,3)/(2,3) -> 4x4，
    # 扁平维 512 与 fc 输入一致；不改动训练侧 vision_models.py。
    class _PoolPad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pad = nn.ZeroPad2d((0, 0, 0, 1))  # H 7 -> 8（底部补一行）
            self.pool = nn.AvgPool2d(kernel_size=(2, 3), stride=(2, 3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.pool(self.pad(x))

    pool_idx = None
    for i, mod in enumerate(student.encoder.conv):
        if isinstance(mod, nn.AdaptiveAvgPool2d):
            pool_idx = i
            break
    if pool_idx is not None:
        student.encoder.conv[pool_idx] = _PoolPad()
    with torch.no_grad():
        probe = student.encoder.conv(torch.zeros(1, 3, h, w))
        print(f"[export-vision] conv/pool 输出扁平维 {probe.reshape(1, -1).shape[1]} "
              f"(fc 输入 {student.encoder.fc.in_features})")

    actor = _ClippedVisionActor(student).eval()
    dummy = torch.zeros(1, 3, h, w, dtype=torch.float32)
    onnx_path = out / "actor_vision.onnx"
    torch.onnx.export(
        actor, dummy, str(onnx_path),
        export_params=True, opset_version=18,
        input_names=["image"], output_names=["actions"],
        dynamic_axes={}, dynamo=False,
    )

    # 静态图 + CPU 随机前向校验。
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    ishape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    oshape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    print(f"[export-vision] ONNX 形状 {ishape} -> {oshape} opset={m.opset_import[0].version}")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    rng = np.random.default_rng(0)
    outs, bad = [], 0
    for _ in range(args.n):
        x = rng.uniform(0.0, 1.0, size=(1, 3, h, w)).astype(np.float32)
        y = sess.run(None, {iname: x})[0]
        outs.append(y.reshape(-1))
        bad += int((~np.isfinite(y)).sum())
        bad += int((np.abs(y) > 1.0 + 1e-6).sum())
    arr = np.concatenate(outs)
    stats = {"n_runs": args.n, "finite": bool(bad == 0),
             "min": float(arr.min()), "max": float(arr.max()),
             "mean": float(arr.mean()), "std": float(arr.std()),
             "out_of_range_count": int(bad)}
    if bad:
        raise SystemExit(f"[export-vision] ONNX 输出非有限或越界：{stats}")
    print(f"[export-vision] CPU 前向 {stats}")

    contract = {
        "_schema": "robomaster_s1_vision_velocity_contract/1",
        "_source": "tools/robomaster/export_onnx_vision.py",
        "_checkpoint": {"path": str(ckpt), "iter": int(ckpt.parent.parent.name.split("_")[-1]) if ckpt.parent.parent.name.isdigit() else None},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "robomaster.vision_avoid",
        "control": {"control_hz": 20.0, "control_dt": 0.05, "decimation": 10},
        "observation": {
            "kind": "camera_rgb",
            "input": "image",
            "shape": [1, 3, h, w],
            "dtype": "float32",
            "normalization": "pixel/255 -> [0,1]，NCHW；真机帧先 resize 到 %dx%d 再归一化" % (w, h),
            "note": "学生无观测归一化层；不要再次标准化。",
        },
        "action": {
            "dim": 3,
            "names": ["vx", "vy", "wz"],
            "units": ["m/s", "m/s", "rad/s"],
            "frame": "底盘 body frame（x 前、y 左、yaw 逆时针为正）；上机前支架核对轴向与符号",
            "scale": _ACTION_SCALE,
            "clip_after_scale": _ACTION_CLIP,
            "transform": "body_cmd[i] = clip(raw_action[i] * scale[i], clip_after_scale[i])",
        },
        "deploy_notes": [
            "输入必须是 [0,1] 的 RGB 归一化张量；顺序 NCHW，H=%d W=%d。" % (h, w),
            "ONNX 输出已裁剪 [-1,1]；物理速度按 action.scale / clip_after_scale 映射。",
            "wz 单位 rad/s；S1 速度接口若用 deg/s 需 ×57.2957795。",
            "真机相机流能否直传到电脑为硬件待验证；备选外接 USB 摄像头（见 REAL_ROBOT_PLAN.md）。",
            "视觉学生在仿真渲染 RGB 上蒸馏；真机曝光/白平衡/畸变/噪声差异需上机标定与 DR 复测。",
        ],
    }
    (out / "layout_vision.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(ckpt, out / ckpt.name)
    (out / "validation.json").write_text(
        json.dumps({"graph": {"input_shape": ishape, "output_shape": oshape,
                              "opset": m.opset_import[0].version},
                    "cpu_forward": stats}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"[export-vision] done -> {out}")


if __name__ == "__main__":
    main()
