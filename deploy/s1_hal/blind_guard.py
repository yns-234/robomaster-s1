"""BlindGuard: inference-side safety layer for "I lost the target".

WHY
---
Measured on the deployed student (v9, 300-step runs): once the target leaves the frame the
policy keeps commanding ~0.45 m/s and stops aiming, and 81.6% of wall contacts happen
while blind. The gimbal itself is fine (execution error 1.7-2.9 deg); the policy simply
has no "I cannot see it" state. On a real car, driving blind is the one failure mode that
ends a first drive badly.

WHAT
----
A small state machine that wraps the policy action and uses an INDEPENDENT visibility
signal (see appearance_visibility.py) instead of the policy's own belief:

    TRACK   score >= score_thresh              -> policy action passes through unchanged
    SEARCH  score <  score_thresh for N steps  -> chassis slowed to search_vx_cap,
                                                  vy/wz zeroed, and the gimbal either
                                                  servos toward the best candidate crop
                                                  (if score >= candidate_thresh) or
                                                  sweeps sinusoidally to re-acquire.

It never fires, never overrides an e-stop, and never raises the commanded speed: in SEARCH
the chassis envelope is strictly smaller than in TRACK.

This file is pure numpy so the HAL package keeps its no-torch core; the torch-based
visibility estimator is a separate module (appearance_visibility.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ActionScaling:
    """Normalized action <-> physical units. Mirrors phys_scenes_v2._scale_action.

    a[0] in [-1,1] -> vx in [vx_min, vx_max] (asymmetric), a[1] -> vy, a[2] -> wz,
    a[3] -> gimbal yaw absolute target, a[4] -> gimbal pitch absolute target in
    [gpitch_min, gpitch_max] (pitch DOWN positive).
    """

    vx_min: float = -0.36
    vx_max: float = 0.50
    vy_limit: float = 0.40
    wz_limit: float = 1.50
    gyaw_limit: float = math.radians(250.0)
    gpitch_min: float = math.radians(-20.0)
    gpitch_max: float = math.radians(35.0)

    def to_physical(self, a) -> tuple[float, float, float, float, float]:
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        vx = a[0] * self.vx_max if a[0] >= 0.0 else a[0] * abs(self.vx_min)
        vy = a[1] * self.vy_limit
        wz = a[2] * self.wz_limit
        gyaw = a[3] * self.gyaw_limit
        gpitch = self.gpitch_min + 0.5 * (a[4] + 1.0) * (self.gpitch_max - self.gpitch_min)
        return float(vx), float(vy), float(wz), float(gyaw), float(gpitch)

    def to_normalized(self, vx: float, vy: float, wz: float,
                      gyaw: float, gpitch: float) -> np.ndarray:
        a0 = vx / self.vx_max if vx >= 0.0 else vx / abs(self.vx_min)
        a1 = vy / self.vy_limit
        a2 = wz / self.wz_limit
        a3 = gyaw / self.gyaw_limit
        span = self.gpitch_max - self.gpitch_min
        a4 = 2.0 * (gpitch - self.gpitch_min) / span - 1.0
        return np.clip(np.array([a0, a1, a2, a3, a4], dtype=np.float32), -1.0, 1.0)


@dataclass
class BlindGuardConfig:
    score_thresh: float = 0.45        # cosine to own prototype that counts as "seen"
    candidate_thresh: float = 0.30    # weaker evidence: servo toward it, do not trust policy
    blind_steps: int = 3              # consecutive misses before SEARCH (0.15 s @ 20 Hz)
    reacquire_steps: int = 2          # consecutive hits before returning to TRACK
    search_vx_scale: float = 0.35     # chassis slow-down factor while blind
    search_vx_cap: float = 0.15       # absolute cap [m/s] while blind
    search_vy_scale: float = 0.0
    search_wz_scale: float = 0.0
    sweep_amp_rad: float = math.radians(25.0)
    sweep_hz: float = 0.5
    servo_gain: float = 1.0
    max_gimbal_step_rad: float = math.radians(27.0)   # 540 deg/s at 20 Hz
    yaw_sign: float = -1.0            # image-right -> clockwise -> negative yaw (CCW+)
    pitch_sign: float = -1.0          # image-up -> pitch up -> pitch decreases (down+)
    search_pitch_rad: float = 0.0
    control_dt: float = 0.05


class BlindGuard:
    """Stateful guard. Call `step()` once per control tick, `reset()` per episode."""

    def __init__(self, cfg: BlindGuardConfig | None = None,
                 scaling: ActionScaling | None = None) -> None:
        self.cfg = cfg or BlindGuardConfig()
        self.scaling = scaling or ActionScaling()
        self.reset()

    def reset(self) -> None:
        self.mode = "track"
        self.miss_count = 0
        self.hit_count = 0
        self.t_search = 0.0
        self.search_yaw0 = 0.0
        self.blind_steps_total = 0
        self.search_steps_total = 0
        self.servo_steps_total = 0

    def step(self, action_norm, score: float, *, best_uv=None,
             img_wh: tuple[int, int] = (128, 72), fovy_deg: float = 60.0,
             gimbal_yaw_rad: float = 0.0, gimbal_pitch_rad: float = 0.0):
        """Return (action_norm_out, info). `best_uv` is the pixel centre of the best crop."""
        cfg = self.cfg
        seen = float(score) >= cfg.score_thresh
        if seen:
            self.hit_count += 1
            self.miss_count = 0
        else:
            self.miss_count += 1
            self.hit_count = 0

        if self.mode == "track" and self.miss_count >= cfg.blind_steps:
            self.mode = "search"
            self.t_search = 0.0
            self.search_yaw0 = float(gimbal_yaw_rad)
        elif self.mode == "search" and self.hit_count >= cfg.reacquire_steps:
            self.mode = "track"

        info = {"mode": self.mode, "score": float(score), "seen": bool(seen), "servo": False}
        if self.mode == "track":
            return np.asarray(action_norm, dtype=np.float32).copy(), info

        self.search_steps_total += 1
        if not seen:
            self.blind_steps_total += 1

        vx, vy, wz, _gyaw, _gpitch = self.scaling.to_physical(action_norm)
        vx = max(-cfg.search_vx_cap, min(cfg.search_vx_cap, vx * cfg.search_vx_scale))
        vy *= cfg.search_vy_scale
        wz *= cfg.search_wz_scale

        if best_uv is not None and float(score) >= cfg.candidate_thresh:
            w, h = img_wh
            focal_px = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
            ang_h = math.atan2(float(best_uv[0]) - w / 2.0, focal_px)
            ang_v = math.atan2(h / 2.0 - float(best_uv[1]), focal_px)
            ty = float(gimbal_yaw_rad) + cfg.yaw_sign * cfg.servo_gain * ang_h
            tp = float(gimbal_pitch_rad) + cfg.pitch_sign * cfg.servo_gain * ang_v
            info["servo"] = True
            self.servo_steps_total += 1
        else:
            ty = self.search_yaw0 + cfg.sweep_amp_rad * math.sin(
                2.0 * math.pi * cfg.sweep_hz * self.t_search)
            tp = cfg.search_pitch_rad

        step_max = cfg.max_gimbal_step_rad
        dy = max(-step_max, min(step_max, ty - float(gimbal_yaw_rad)))
        dp = max(-step_max, min(step_max, tp - float(gimbal_pitch_rad)))
        gyaw = float(gimbal_yaw_rad) + dy
        gpitch = float(gimbal_pitch_rad) + dp

        self.t_search += cfg.control_dt
        out = self.scaling.to_normalized(vx, vy, wz, gyaw, gpitch)
        info["vx_cmd"] = vx
        info["gyaw_cmd"] = gyaw
        info["gpitch_cmd"] = gpitch
        return out, info

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "blind_steps_total": int(self.blind_steps_total),
            "search_steps_total": int(self.search_steps_total),
            "servo_steps_total": int(self.servo_steps_total),
        }


__all__ = ["ActionScaling", "BlindGuard", "BlindGuardConfig"]
