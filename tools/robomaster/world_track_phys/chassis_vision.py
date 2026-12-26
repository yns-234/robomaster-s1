"""WS5: monocular chassis vision for obstacle avoidance / auto-driving (S1 v5).

A deployable safety layer that reads the onboard RGB and estimates free space, then emits a
corrective (vx, vy, wz) to blend over any base policy command. No depth sensor needed: the
floor is segmented by colour (green field / tan path); everything else in the lower field of
view is treated as obstacle (walls, boxes, robots). Per-column occupancy gives a left/right
free-space balance and a nearest-obstacle bearing; the vertical extent of the closest blob is
a coarse distance proxy.

Additive and reversible: it only *modulates* a base command, never replaces the policy.
numpy + cv2 only.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ChassisVisionConfig:
    enable: bool = True
    lower_frac: float = 0.60      # fraction of image height (from bottom) used for obstacles
    stop_dist: float = 0.35       # normalized distance below which we brake
    slow_dist: float = 0.70       # normalized distance below which we slow
    yaw_gain: float = 1.2         # rad/s per unit left/right imbalance
    max_yaw: float = 1.5          # rad/s clamp on corrective yaw
    min_vx: float = 0.05          # floor on forward speed while avoiding
    ego_w_frac: float = 0.34      # ego-body mask width fraction (bottom center)
    ego_h_frac: float = 0.50      # ego-body mask height fraction (from bottom)
    adaptive_floor: bool = False  # opt-in self-calibrating floor model (v1 HSV stays default)
    adaptive_z: float = 3.0       # per-channel Lab z-score above which a pixel is "not floor"
    adaptive_ema: float = 0.15    # EMA rate of the floor colour model
    adaptive_band_frac: float = 0.18  # bottom band sampled as the floor reference
    adaptive_warmup: int = 3      # frames before the adaptive model is trusted
    adaptive_std_floor: float = 6.0   # minimum per-channel spread (keeps the model from over-fitting)
    adaptive_anomaly: float = 2.5     # skip the update when the band spread explodes


class AdaptiveFloor:
    """Self-calibrating floor colour model (Lab, diagonal covariance, EMA).

    The v1 HSV thresholds encode a green field / tan path. Real terrain is not that: ice,
    gravel and heightfield patches all fall outside those bands, so the whole frame reads as
    "obstacle" and the safety layer brakes forever. This model instead learns the floor from
    the band directly ahead of the chassis (ego body masked out) and keeps adapting with an
    EMA, so the same code works on any terrain colour. Obstacle = pixel whose per-channel
    Lab z-score against the floor model exceeds `adaptive_z`; because the score is
    normalised by the floor's own spread, a heterogeneous floor (gravel) automatically
    raises the bar instead of producing false obstacles.

    Guards against corrupting itself on a wall that fills the reference band: the update is
    skipped when the current band spread explodes relative to the stored model.
    """

    def __init__(self, cfg: ChassisVisionConfig) -> None:
        self.cfg = cfg
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.n = 0

    def _reference(self, lab: np.ndarray) -> np.ndarray:
        h, w = lab.shape[:2]
        y0 = int(h * (1.0 - self.cfg.adaptive_band_frac))
        band = lab[y0:, :]
        bh, bw = band.shape[:2]
        ew = int(bw * self.cfg.ego_w_frac)
        eh = int(bh * min(self.cfg.ego_h_frac, 1.0))
        keep = np.ones((bh, bw), dtype=bool)
        keep[bh - eh:, (bw - ew) // 2:(bw + ew) // 2] = False
        px = band[keep]
        return px.reshape(-1, 3)

    def update(self, rgb: np.ndarray) -> None:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        px = self._reference(lab)
        if px.shape[0] < 50:
            return
        med = np.median(px, axis=0)
        mad = np.median(np.abs(px - med), axis=0) * 1.4826
        std = np.maximum(mad, self.cfg.adaptive_std_floor)
        if self.mean is None:
            self.mean, self.std = med, std
        else:
            if np.any(std > self.cfg.adaptive_anomaly * self.std):
                self.n += 1          # frame counted, model frozen (wall in the reference band)
                return
            a = self.cfg.adaptive_ema
            self.mean = (1.0 - a) * self.mean + a * med
            self.std = (1.0 - a) * self.std + a * std
        self.n += 1

    def ready(self) -> bool:
        return self.mean is not None and self.n >= self.cfg.adaptive_warmup

    def obstacle(self, rgb: np.ndarray) -> np.ndarray | None:
        """Boolean obstacle mask, or None while the model is still warming up."""
        if not self.ready():
            return None
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        z = (lab - self.mean) / self.std
        score = np.sqrt(np.mean(z * z, axis=2))
        return score > self.cfg.adaptive_z


class ChassisVision:
    def __init__(self, cfg: ChassisVisionConfig | None = None) -> None:
        self.cfg = cfg or ChassisVisionConfig()
        self.adaptive = AdaptiveFloor(self.cfg) if self.cfg.adaptive_floor else None

    def floor_mask(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        green = (h >= 30) & (h <= 85) & (s >= 40) & (v >= 60)
        tan = (h >= 10) & (h <= 30) & (s >= 30) & (v >= 90)
        return green | tan

    def estimate(self, rgb: np.ndarray) -> dict:
        h, w = rgb.shape[:2]
        y0 = int(h * (1.0 - self.cfg.lower_frac))
        band = rgb[y0:, :]
        if self.adaptive is not None:
            self.adaptive.update(rgb)
            obs = self.adaptive.obstacle(band)
            floor = (~obs) if obs is not None else self.floor_mask(band)
        else:
            floor = self.floor_mask(band)
        occ = (~floor).astype(np.float32)          # obstacle occupancy per pixel
        # Exclude the ego-vehicle body (bottom-center blob) so it is never an "obstacle".
        bh, bw = occ.shape
        ew = int(bw * self.cfg.ego_w_frac)
        eh = int(bh * self.cfg.ego_h_frac)
        occ[bh - eh:, (bw - ew) // 2:(bw + ew) // 2] = 0.0
        col = occ.mean(axis=0)                      # per-column obstacle fraction
        half = w // 2
        left = float(col[:half].mean())
        right = float(col[half:].mean())
        # nearest obstacle AHEAD = center-forward columns only (side walls steer, not brake).
        c0, c1 = int(bw * 0.35), int(bw * 0.65)
        rows = occ[:, c0:c1].mean(axis=1)
        top = np.argmax(rows > 0.5) if (rows > 0.5).any() else len(rows)
        dist = float(np.clip(top / max(len(rows), 1), 0.0, 1.0))  # 0=very close, 1=far
        center_top = float(occ[:max(1, bh // 3), c0:c1].mean())
        center_box = (dist < self.cfg.slow_dist) and (center_top < 0.2)
        bearing = float((right - left) / max(left + right, 1e-6))  # + => obstacle right
        # Discrete side obstacle = occupied lower band but NOT the top third (corridor walls
        # span the full height; a box/robot only fills the lower part).
        top = occ[:max(1, bh // 3), :]
        left_top = float(top[:, :half].mean())
        right_top = float(top[:, half:].mean())
        left_box = (left > 0.25) and (left_top < 0.2)
        right_box = (right > 0.25) and (right_top < 0.2)
        return {"left_occ": left, "right_occ": right, "dist_norm": dist,
                "bearing": bearing, "imbalance": right - left,
                "left_box": left_box, "right_box": right_box, "center_box": center_box}

    def corrective(self, rgb: np.ndarray, base_cmd: np.ndarray) -> np.ndarray:
        """base_cmd = [vx, vy, wz, gyaw, gpitch] in [-1,1]; returns modulated copy."""
        if not self.cfg.enable:
            return base_cmd.copy()
        e = self.estimate(rgb)
        cmd = base_cmd.copy()
        d = e["dist_norm"]
        # Only intervene for a discrete obstacle (compact blob), never for full-height
        # corridor walls: center_box ahead, or a compact side blob left/right.
        if not (e["center_box"] or e["left_box"] or e["right_box"]):
            return cmd
        if e["center_box"] and d < self.cfg.stop_dist:
            cmd[0] = self.cfg.min_vx                      # brake
        elif e["center_box"] and d < self.cfg.slow_dist:
            cmd[0] *= 0.5                                 # slow
        if e["left_box"] or e["right_box"]:
            # steer away from the more occupied side (obstacle left -> turn right = +wz)
            yaw = -self.cfg.yaw_gain * e["imbalance"]
            cmd[2] = float(np.clip(cmd[2] + yaw, -self.cfg.max_yaw, self.cfg.max_yaw))
        return cmd


__all__ = ["ChassisVision", "ChassisVisionConfig"]
