"""Scratch: find an ONNX export path for PhysVisionStudent (adaptive_avg_pool2d).

The legacy TorchScript exporter refuses AdaptiveAvgPool2d((3, 5)) on a 5x8 feature
map because 3 does not divide 5. Try the dynamo exporter first; if it also refuses,
fall back to an explicit slice+mean implementation of the same adaptive windows.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

REPO = Path(r"D:\robomaster project\jumper-main\jumper-main")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "robomaster" / "world_track_phys"))

import numpy as np
import onnxruntime as ort
import torch

from phys_models import PhysVisionStudent

CKPT = Path(r"D:\robomaster project\train_runs\student_v9_latency\student_best.pt")
OUT = Path(r"D:\robomaster project\train_runs\onnx_scratch")

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
cam_h, cam_w = [int(x) for x in ck["cam_hw"]]
proto_dim, proprio_dim, act_dim = int(ck["proto_dim"]), int(ck["proprio_dim"]), int(ck["act_dim"])
student = PhysVisionStudent(proto_dim, proprio_dim, act_dim).eval()
student.load_state_dict(ck["state_dict"])

d_img = torch.zeros(1, 3, cam_h, cam_w)
d_pro = torch.zeros(1, proto_dim)
d_pri = torch.zeros(1, proprio_dim)
t_img = torch.rand(1, 3, cam_h, cam_w)
t_pro = torch.randn(1, proto_dim)
t_pri = torch.randn(1, proprio_dim)
with torch.no_grad():
    ref = student(t_img, t_pro, t_pri).numpy()

print("input feature map shape:", student.cnn(d_img).shape)

for name, kwargs in (
    ("dynamo", {"dynamo": True}),
    ("dynamo_fullgraph", {"dynamo": True, "fullgraph": True}),
):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"actor_{name}.onnx"
    try:
        torch.onnx.export(
            student, (d_img, d_pro, d_pri), str(path),
            input_names=["img", "proto", "proprio"], output_names=["action"],
            opset_version=17, **kwargs,
        )
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"img": t_img.numpy(), "proto": t_pro.numpy(), "proprio": t_pri.numpy()})[0]
        print(f"{name}: OK max_abs_diff={float(np.abs(out - ref).max()):.3e} size={path.stat().st_size}")
    except Exception as exc:  # noqa: BLE001
        print(f"{name}: FAILED {type(exc).__name__}: {str(exc)[:400]}")
        traceback.print_exc(limit=3)
