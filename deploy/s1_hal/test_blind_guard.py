"""Unit tests for BlindGuard + ActionScaling (pure numpy, no MuJoCo, no torch).

Run:
    & .venv-sim/Scripts/python.exe -m pytest deploy/s1_hal/test_blind_guard.py -q
or:
    & .venv-sim/Scripts/python.exe deploy/s1_hal/test_blind_guard.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_DEPLOY = _HERE.parent.parent
if str(_DEPLOY) not in sys.path:
    sys.path.insert(0, str(_DEPLOY))

from s1_hal.blind_guard import ActionScaling, BlindGuard, BlindGuardConfig  # noqa: E402


def test_action_scaling_roundtrip():
    sc = ActionScaling()
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.uniform(-1.0, 1.0, size=5).astype(np.float32)
        phys = sc.to_physical(a)
        back = sc.to_normalized(*phys)
        assert np.allclose(a, back, atol=1e-5), (a, phys, back)


def test_action_scaling_matches_lane_constants():
    """The defaults must equal phys_scenes_v2._scale_action constants."""
    sc = ActionScaling()
    assert sc.vx_min == -0.36 and sc.vx_max == 0.50
    assert sc.vy_limit == 0.40 and sc.wz_limit == 1.50
    assert math.isclose(sc.gyaw_limit, math.radians(250.0))
    assert math.isclose(sc.gpitch_min, math.radians(-20.0))
    assert math.isclose(sc.gpitch_max, math.radians(35.0))
    # a[0]=1 -> +0.50 m/s, a[0]=-1 -> -0.36 m/s, a[4]=0 -> pitch midpoint
    vx, vy, wz, gyaw, gpitch = sc.to_physical([1.0, 1.0, 1.0, 1.0, 0.0])
    assert math.isclose(vx, 0.50) and math.isclose(vy, 0.40) and math.isclose(wz, 1.50)
    assert math.isclose(gpitch, 0.5 * (sc.gpitch_min + sc.gpitch_max))


def test_track_mode_passes_action_through():
    g = BlindGuard(BlindGuardConfig(score_thresh=0.5))
    a = np.array([0.8, -0.2, 0.1, 0.3, -0.4], dtype=np.float32)
    out, info = g.step(a, 0.9)
    assert info["mode"] == "track"
    assert np.allclose(out, a)


def test_enters_search_after_blind_steps():
    cfg = BlindGuardConfig(score_thresh=0.5, blind_steps=3)
    g = BlindGuard(cfg)
    a = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for _ in range(2):
        out, info = g.step(a, 0.1)
        assert info["mode"] == "track"
    out, info = g.step(a, 0.1)
    assert info["mode"] == "search"
    vx = cfg.search_vx_cap
    assert abs(info["vx_cmd"]) <= vx + 1e-9
    phys = g.scaling.to_physical(out)
    assert abs(phys[0]) <= vx + 1e-6
    assert phys[1] == 0.0 and phys[2] == 0.0


def test_search_never_increases_speed():
    cfg = BlindGuardConfig(score_thresh=0.5, blind_steps=1, search_vx_scale=2.0,
                           search_vx_cap=0.15)
    g = BlindGuard(cfg)
    a = np.array([1.0, 0.5, 0.5, 0.0, 0.0], dtype=np.float32)
    out, _ = g.step(a, 0.0)
    phys = g.scaling.to_physical(out)
    assert abs(phys[0]) <= 0.15 + 1e-6
    assert phys[1] == 0.0 and phys[2] == 0.0


def test_reacquire_returns_to_track():
    cfg = BlindGuardConfig(score_thresh=0.5, blind_steps=2, reacquire_steps=2)
    g = BlindGuard(cfg)
    a = np.zeros(5, dtype=np.float32)
    g.step(a, 0.0)
    out, info = g.step(a, 0.0)
    assert info["mode"] == "search"
    g.step(a, 0.9)
    out, info = g.step(a, 0.9)
    assert info["mode"] == "track"


def test_servo_uses_candidate_and_respects_step_limit():
    cfg = BlindGuardConfig(score_thresh=0.6, candidate_thresh=0.3, blind_steps=1,
                           max_gimbal_step_rad=math.radians(5.0))
    g = BlindGuard(cfg)
    a = np.zeros(5, dtype=np.float32)
    out, info = g.step(a, 0.4, best_uv=(120.0, 30.0), img_wh=(128, 72), fovy_deg=60.0,
                       gimbal_yaw_rad=0.0, gimbal_pitch_rad=0.0)
    assert info["mode"] == "search" and info["servo"] is True
    phys = g.scaling.to_physical(out)
    # target on the right -> yaw must go negative (CCW positive), limited to one step
    assert phys[3] <= 0.0
    assert abs(phys[3]) <= math.radians(5.0) + 1e-6
    # target above the optical axis -> pitch must decrease (pitch down positive)
    assert phys[4] < 0.0


def test_sweep_when_no_candidate():
    cfg = BlindGuardConfig(score_thresh=0.6, candidate_thresh=0.3, blind_steps=1,
                           sweep_amp_rad=math.radians(25.0), sweep_hz=0.5)
    g = BlindGuard(cfg)
    a = np.zeros(5, dtype=np.float32)
    out, info = g.step(a, 0.1, best_uv=None, gimbal_yaw_rad=0.0)
    assert info["mode"] == "search" and info["servo"] is False
    phys = g.scaling.to_physical(out)
    assert abs(phys[3]) <= math.radians(25.0) + 1e-6


def test_reset_clears_state():
    g = BlindGuard(BlindGuardConfig(score_thresh=0.9, blind_steps=1))
    g.step(np.zeros(5, dtype=np.float32), 0.0)
    assert g.mode == "search"
    g.reset()
    assert g.mode == "track" and g.blind_steps_total == 0


if __name__ == "__main__":
    import unittest

    class _T(unittest.TestCase):
        pass

    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("all blind-guard tests passed")
