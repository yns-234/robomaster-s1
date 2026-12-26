"""Realistic onboard-camera model for the S1 v5 (WS3).

Adds lens barrel distortion, frame latency and rolling-shutter row skew on top of the
renderer output, so the vision student sees images closer to a real rolling-shutter camera.
Additive and reversible: lane.camera_model defaults to None (clean render).
Requires numpy + cv2 (present in .venv-sim).

Real-data provenance (deploy/s1_hal/params.py, DJI EP official specs as S1 base platform):
  video link 1280x720@30, direct-link latency 80-100 ms -> ~2 control steps at 20 Hz.
  KNOWN GAP: real camera FOV=120 deg but sim renders fovy=60 deg (narrower). Widening the
  sim FOV to match hardware changes the whole vision pipeline and requires retraining; left
  as a flagged sim2real gap, not silently changed here.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraConfig:
    enable: bool = False
    k1: float = -0.16            # barrel distortion (negative = barrel)
    k2: float = 0.04
    latency_steps: int = 2       # 80-100 ms video-link latency @20 Hz ~= 2 steps (official)
    rolling_shutter: float = 0.6  # max horizontal row skew (px) across the frame
    jitter: bool = True


class CameraModel:
    def __init__(self, cfg: CameraConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or CameraConfig()
        self.rng = np.random.default_rng(seed)
        self._map_cache: dict[tuple, tuple] = {}
        self._buf: list[np.ndarray] = []
        self.randomize()

    def randomize(self) -> None:
        c = self.cfg
        j = c.jitter
        self.k1 = c.k1 * (float(self.rng.uniform(0.6, 1.4)) if j else 1.0)
        self.k2 = c.k2 * (float(self.rng.uniform(0.6, 1.4)) if j else 1.0)
        self.latency = int(c.latency_steps)
        self.skew = c.rolling_shutter * (float(self.rng.uniform(0.4, 1.4)) if j else 1.0)
        self._buf = []

    def _distort_map(self, h: int, w: int):
        key = (h, w, round(self.k1, 3), round(self.k2, 3))
        if key in self._map_cache:
            return self._map_cache[key]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        xn = (xx - cx) / cx
        yn = (yy - cy) / cy
        r2 = xn * xn + yn * yn
        f = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        map_x = (cx + xn * f * cx).astype(np.float32)
        map_y = (cy + yn * f * cy).astype(np.float32)
        self._map_cache[key] = (map_x, map_y)
        return map_x, map_y

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        h, w, _ = rgb.shape
        out = rgb
        # Rolling shutter: per-row horizontal shift growing down the frame.
        if self.skew > 0.05:
            shifts = np.linspace(-self.skew, self.skew, h).astype(int)
            out = np.stack([np.roll(out[y], shifts[y], axis=0) for y in range(h)])
        # Barrel lens distortion.
        if abs(self.k1) > 1e-3 or abs(self.k2) > 1e-3:
            mx, my = self._distort_map(h, w)
            out = cv2.remap(out, mx, my, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        # Frame latency: emit an older frame.
        self._buf.append(out.copy())
        if len(self._buf) > self.latency + 1:
            self._buf.pop(0)
        return self._buf[max(0, len(self._buf) - 1 - self.latency)]


__all__ = ["CameraConfig", "CameraModel"]
