"""Unified ONNX exporter for RoboMaster S1 policies (does not modify scripts/export.py).

Supports:
  - `jumper_flat`  : Jumper `robomaster.flat` checkpoint (XmlActuator, no .stiffness needed)
  - `phys_teacher` : Real-physics `PhysTeacherActorCritic` checkpoint ([1, 23] -> [1, 5])
  - `phys_student` : Real-physics `PhysVisionStudent` checkpoint
                     (img [1,3,72,128], proto [1,32], proprio [1,12] -> [1,5])

Always emits `actor.onnx`, `layout.json`, and runs an ONNX Runtime parity check
against PyTorch so silent export bugs fail loudly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
_WTP_DIR = REPO_ROOT / "tools" / "robomaster" / "world_track_phys"
if str(_WTP_DIR) not in sys.path:
    sys.path.insert(0, str(_WTP_DIR))


class _FlatActorWrapper(nn.Module):
    """Wraps rsl_rl MLPModel actor state dict (obs_norm + mlp) into [1, 9] -> [1, 3]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("std", torch.ones(obs_dim))
        layers: list[nn.Module] = []
        d = obs_dim
        for h in hidden:
            layers.extend([nn.Linear(d, h), nn.ELU()])
            d = h
        layers.append(nn.Linear(d, act_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp((obs - self.mean) / self.std.clamp(min=1e-6))


def _load_jumper_flat(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
    if sd is None:
        raise KeyError(f"Unsupported checkpoint keys: {list(ckpt.keys())}")
    # Support both rsl_rl 5.x (`actor.*`) and legacy (`mlp.*`) key prefixes.
    mlp_sd = {}
    mean = None
    var = None
    std = None
    for k, v in sd.items():
        if k.startswith("mlp."):
            mlp_sd[k] = v
        elif k.startswith("actor.mlp."):
            mlp_sd[k[len("actor."):]] = v
        elif k.endswith("obs_normalizer._mean"):
            mean = v.reshape(-1)
        elif k.endswith("obs_normalizer._var"):
            var = v.reshape(-1)
        elif k.endswith("obs_normalizer._std"):
            std = v.reshape(-1)
    if not mlp_sd:
        raise KeyError(f"No actor MLP weights found in {list(sd.keys())[:15]}")
    w_keys = sorted(
        [k for k in mlp_sd if k.endswith(".weight")],
        key=lambda x: int(x.split(".")[1]),
    )
    obs_dim = int(mlp_sd[w_keys[0]].shape[1])
    hidden = tuple(int(mlp_sd[k].shape[0]) for k in w_keys[:-1])
    act_dim = int(mlp_sd[w_keys[-1]].shape[0])
    mod = _FlatActorWrapper(obs_dim, act_dim, hidden)
    mod.load_state_dict(mlp_sd, strict=False)
    if mean is not None:
        mod.mean.copy_(mean.float())
    if std is not None:
        mod.std.copy_(std.float())
    elif var is not None:
        mod.std.copy_(torch.sqrt(var.float().clamp(min=1e-6)))
    mod.eval()
    return mod, obs_dim, act_dim


def _verify_onnx(onnx_path: Path, torch_out: np.ndarray, feed: dict[str, np.ndarray], tol: float = 1e-4) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, feed)[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_diff > tol:
        raise AssertionError(f"ONNX parity mismatch: max_abs_diff={max_diff:.3e} > tol={tol:.1e}")
    return max_diff


def export_policy(kind: str, ckpt_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "actor.onnx"

    if kind == "jumper_flat":
        mod, obs_dim, act_dim = _load_jumper_flat(ckpt_path)
        dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
        test_in = torch.randn(1, obs_dim, dtype=torch.float32)
        torch.onnx.export(
            mod, (dummy,), str(onnx_path),
            input_names=["obs"], output_names=["action"],
            opset_version=17, dynamo=False,
        )
        with torch.no_grad():
            ref = mod(test_in).numpy()
        max_diff = _verify_onnx(onnx_path, ref, {"obs": test_in.numpy()})
        layout = {
            "schema": "robomaster_s1_layout_v1",
            "kind": kind,
            "checkpoint": str(ckpt_path),
            "control_hz": 20,
            "inputs": {"obs": [1, obs_dim]},
            "obs_terms": ["base_ang_vel(3)", "command(3)", "last_action(3)"],
            "outputs": {"action": [1, act_dim]},
            "action_names": ["vx_mps", "vy_mps", "wz_rps"],
            "action_scale": {"vx_mps": 0.5, "vy_mps": 0.5, "wz_rps": 1.5},
            "rad_to_deg_wz": 57.2957795,
            "onnx_parity_max_abs_diff": max_diff,
        }
    elif kind == "phys_teacher":
        from phys_models import PhysTeacherActorCritic, PhysTeacherExportWrapper

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        obs_dim = int(ckpt["obs_dim"])
        act_dim = int(ckpt["act_dim"])
        ac = PhysTeacherActorCritic(obs_dim, act_dim)
        ac.load_state_dict(ckpt["state_dict"])
        mod = PhysTeacherExportWrapper(ac).eval()
        dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
        test_in = torch.randn(1, obs_dim, dtype=torch.float32)
        torch.onnx.export(
            mod, (dummy,), str(onnx_path),
            input_names=["obs"], output_names=["action"],
            opset_version=17, dynamo=False,
        )
        with torch.no_grad():
            ref = mod(test_in).numpy()
        max_diff = _verify_onnx(onnx_path, ref, {"obs": test_in.numpy()})
        layout = {
            "schema": "robomaster_s1_layout_v1",
            "kind": kind,
            "checkpoint": str(ckpt_path),
            "control_hz": 20,
            "inputs": {"obs": [1, obs_dim]},
            "outputs": {"action": [1, act_dim]},
            "action_names": ["vx_norm", "vy_norm", "wz_norm", "gimbal_yaw_norm", "gimbal_pitch_norm"],
            "envelope": {"vx": [-0.36, 0.50], "vy": [-0.40, 0.40], "wz": [-1.5, 1.5],
                         "gimbal_yaw_deg": [-250, 250], "gimbal_pitch_deg": [-20, 35]},
            "onnx_parity_max_abs_diff": max_diff,
        }
    elif kind == "phys_student":
        from phys_models import PhysVisionStudent

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cam_h, cam_w = [int(x) for x in ckpt["cam_hw"]]
        proto_dim = int(ckpt["proto_dim"])
        proprio_dim = int(ckpt["proprio_dim"])
        act_dim = int(ckpt["act_dim"])
        mod = PhysVisionStudent(proto_dim, proprio_dim, act_dim).eval()
        mod.load_state_dict(ckpt["state_dict"])
        d_img = torch.zeros(1, 3, cam_h, cam_w, dtype=torch.float32)
        d_pro = torch.zeros(1, proto_dim, dtype=torch.float32)
        d_pri = torch.zeros(1, proprio_dim, dtype=torch.float32)
        t_img = torch.rand(1, 3, cam_h, cam_w, dtype=torch.float32)
        t_pro = torch.randn(1, proto_dim, dtype=torch.float32)
        t_pri = torch.randn(1, proprio_dim, dtype=torch.float32)
        torch.onnx.export(
            mod, (d_img, d_pro, d_pri), str(onnx_path),
            input_names=["img", "proto", "proprio"], output_names=["action"],
            # The student ends in AdaptiveAvgPool2d((3, 5)) over a 5x8 feature map.
            # The TorchScript exporter refuses it ("output size that are not factor
            # of input size"); the dynamo exporter decomposes it instead.
            opset_version=18, dynamo=True,
        )
        with torch.no_grad():
            ref = mod(t_img, t_pro, t_pri).numpy()
        max_diff = _verify_onnx(
            onnx_path, ref,
            {"img": t_img.numpy(), "proto": t_pro.numpy(), "proprio": t_pri.numpy()},
        )
        layout = {
            "schema": "robomaster_s1_layout_v1",
            "kind": kind,
            "checkpoint": str(ckpt_path),
            "control_hz": 20,
            "inputs": {
                "img": [1, 3, cam_h, cam_w],
                "proto": [1, proto_dim],
                "proprio": [1, proprio_dim],
            },
            "outputs": {"action": [1, act_dim]},
            "action_names": ["vx_norm", "vy_norm", "wz_norm", "gimbal_yaw_norm", "gimbal_pitch_norm"],
            "envelope": {"vx": [-0.36, 0.50], "vy": [-0.40, 0.40], "wz": [-1.5, 1.5],
                         "gimbal_yaw_deg": [-250, 250], "gimbal_pitch_deg": [-20, 35]},
            "onnx_parity_max_abs_diff": max_diff,
        }
    else:
        raise ValueError(f"Unknown export kind: {kind!r}")

    layout_path = out_dir / "layout.json"
    layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
    print(f"[export_s1] OK kind={kind} -> {onnx_path} (max_abs_diff={max_diff:.3e})")
    return layout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("jumper_flat", "phys_teacher", "phys_student"), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    export_policy(args.kind, args.checkpoint, args.out)


if __name__ == "__main__":
    main()
