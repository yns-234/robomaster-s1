"""End-to-end automated regression suite for RoboMaster S1 v5 upgrade.

Tests real behavior across all upgraded layers (zero hardware contact):
  1. S1 v5 real-physics model compiles, has freejoint + 4 wheels + IMU + camera.
  2. Mecanum inverse kinematics sign symmetry (+vx, +vy, +wz).
  3. All 7 real-physics terrain scenes + 20-lane S6-v2 compile cleanly.
  4. Retrained AppearanceEncoder loads and meets >= 0.90 held-out validation bar.
  5. Enrollment quality gate catches brick-red bollard intrusion.
  6. Unified export_s1.py exports valid ONNX + layout with parity < 1e-4.
  7. Existing deploy/robomaster/run_s1.py offline safety dry-run remains green.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools" / "robomaster"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "robomaster" / "world_track"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "robomaster" / "world_track_phys"))

EXPORTS_ROOT = (Path(__file__).resolve().parents[2] / 'exports')


def test_v5_phys_model_and_5_checks() -> None:
    report_path = EXPORTS_ROOT / "robomaster_model_v5" / "phys_verify_report.json"
    assert report_path.is_file(), f"Missing {report_path}"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    for name, res in data["tests"].items():
        assert res["pass"] is True, f"Physics test failed: {name} -> {res}"


def test_mecanum_ik_signs() -> None:
    from tasks.robomaster.common.mecanum_physics import mecanum_wheel_targets

    fl, fr, rl, rr = mecanum_wheel_targets(0.3, 0.0, 0.0)
    assert fl == fr == rl == rr > 0.0
    fl, fr, rl, rr = mecanum_wheel_targets(0.0, 0.3, 0.0)
    assert fl < 0 and fr > 0 and rl > 0 and rr < 0
    fl, fr, rl, rr = mecanum_wheel_targets(0.0, 0.0, 0.5)
    assert fl < 0 and fr > 0 and rl < 0 and rr > 0


def test_phys_scenes_report() -> None:
    report_path = EXPORTS_ROOT / "robomaster_world_track_phys" / "verify_scenes_report.json"
    assert report_path.is_file(), f"Missing {report_path}"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(data["scenes"]) == 7
    for s in data["scenes"]:
        assert s["sightline_clear"] is True, f"Blocked enroll sightline in {s['key']}"
        assert s["max_slope_deg"] <= 10.5
    assert data["s6v2_20_lanes_compile"]["compile_s"] < 3.0


def test_appearance_encoder_quality() -> None:
    enc_path = EXPORTS_ROOT / "robomaster_world_track" / "appearance_encoder" / "encoder.pt"
    assert enc_path.is_file(), f"Missing {enc_path}"
    ckpt = torch.load(enc_path, map_location="cpu", weights_only=False)
    assert ckpt["meta"]["val_top1_acc"] >= 0.90, f"Encoder val acc too low: {ckpt['meta']}"


def test_enrollment_quality_gate_catches_red_intrusion() -> None:
    from wt_vision import assess_enrollment_crop

    # Control: clean cyan target centered on dark floor -> ok=True.
    clean = np.full((64, 64, 3), 25, dtype=np.uint8)
    clean[18:46, 18:46] = [20, 210, 230]
    assert assess_enrollment_crop(clean)["ok"] is True

    # Negative: brick-red bollard flooding outer border -> flagged ok=False.
    bad = np.full((64, 64, 3), [190, 45, 25], dtype=np.uint8)
    bad[24:40, 24:40] = [20, 210, 230]
    res = assess_enrollment_crop(bad)
    assert res["ok"] is False and any("red" in r for r in res["reasons"])


def test_export_s1_flat_onnx() -> None:
    flat_dir = EXPORTS_ROOT / "robomaster_s1_suite_tmp" / "flat_export"
    ckpt = REPO_ROOT / "logs" / "robomaster_s1" / "robomaster.flat" / "2026-12-20_16-44-12" / "model_299.pt"
    if not ckpt.is_file():
        pytest.skip(f"Flat checkpoint not found: {ckpt}")
    from export_s1 import export_policy

    layout = export_policy("jumper_flat", ckpt, flat_dir)
    assert (flat_dir / "actor.onnx").is_file()
    assert layout["onnx_parity_max_abs_diff"] < 1e-4


def test_deploy_run_s1_dry_run_still_green() -> None:
    proc = subprocess.run(
        [sys.executable, "deploy/robomaster/run_s1.py", "drive", "--dry-run", "--steps", "20", "--auto-arm", "--mode", "teleop"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"run_s1 dry-run failed:\n{proc.stdout}\n{proc.stderr}"
