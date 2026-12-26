"""Classical-CV target detector: color segmentation + contour shape features (WS2).

No learned weights, no external models. Pipeline:
  HSV saturation/value gate -> morphological cleanup -> external contours ->
  candidate scoring (enrolled color hint + area + temporal gate) ->
  shape descriptors (circularity, aspect, solidity, extent) -> rule-based class.

Shape classes: "sphere" (round silhouette), "box" (sharp rectangle), "cylinder"
(rounded rectangle / ellipse), "unknown". Box vs cylinder is genuinely ambiguous
from a single silhouette; the report quotes measured confusion, not an assumption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    found: bool = False
    cx: float = 0.0
    cy: float = 0.0
    area: float = 0.0
    bbox: tuple = (0, 0, 0, 0)
    circularity: float = 0.0
    aspect: float = 1.0
    solidity: float = 0.0
    extent: float = 0.0
    shape_class: str = "unknown"
    confidence: float = 0.0
    mean_rgb: tuple = (0.0, 0.0, 0.0)
    mean_hsv: tuple = (0.0, 0.0, 0.0)


def classify_shape(circularity: float, aspect: float, solidity: float, extent: float) -> str:
    """Rule-based silhouette classification (thresholds tuned on rendered probes)."""
    if circularity >= 0.80 and 0.72 <= aspect <= 1.38:
        return "sphere"
    if extent >= 0.86 and solidity >= 0.93:
        return "box"
    if solidity >= 0.88 and 0.50 <= circularity < 0.80:
        return "cylinder"
    return "unknown"


class ShapeDetector:
    """Segment saturated colored blobs and describe the best candidate's shape."""

    def __init__(self, min_area: float = 30.0, max_area_frac: float = 0.05,
                 s_thresh: int = 80, v_thresh: int = 45, gate_px: float = 135.0,
                 min_sim: float = 0.30, area_ref: float = 300.0,
                 border_margin: int = 2) -> None:
        self.min_area = min_area
        self.max_area_frac = max_area_frac
        self.s_thresh = s_thresh
        self.v_thresh = v_thresh
        self.gate_px = gate_px
        self.min_sim = min_sim
        self.area_ref = area_ref
        self.border_margin = border_margin
        self.hint_hsv: np.ndarray | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def set_hint(self, hint_rgb: np.ndarray | None) -> None:
        if hint_rgb is None:
            self.hint_hsv = None
            return
        px = np.asarray(hint_rgb, dtype=np.float32).reshape(1, 1, 3)
        px = np.clip(px * 255.0, 0, 255).astype(np.uint8)
        self.hint_hsv = cv2.cvtColor(px, cv2.COLOR_RGB2HSV)[0, 0].astype(np.float32)

    def _color_sim(self, mean_hsv: np.ndarray) -> float:
        if self.hint_hsv is None:
            return float(mean_hsv[1] / 255.0)
        dh = abs(float(mean_hsv[0]) - float(self.hint_hsv[0]))
        dh = min(dh, 180.0 - dh)
        ds = float(mean_hsv[1]) - float(self.hint_hsv[1])
        # Hue is the stable identity cue under photometric DR; saturation may drop
        # (fog/exposure), so penalize only large saturation *increases* tightly and
        # decreases loosely. A desaturated background blob still scores low on hue.
        s_sigma = 60.0 if ds > 0 else 110.0
        return float(math.exp(-0.5 * (dh / 18.0) ** 2) * math.exp(-0.5 * (ds / s_sigma) ** 2))

    def detect(self, rgb: np.ndarray, prev_center: tuple | None = None) -> Detection:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = ((hsv[..., 1] > self.s_thresh) & (hsv[..., 2] > self.v_thresh))
        mask = mask.astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Detection | None = None
        best_score = -1.0
        h, w = mask.shape
        max_area = self.max_area_frac * h * w
        bm = self.border_margin
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < self.min_area or area > max_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            # The target is a compact interior blob; background regions that leak
            # through the HSV gate under DR run to the image border. Reject those.
            if bx <= bm or by <= bm or bx + bw >= w - bm or by + bh >= h - bm:
                continue
            m = cv2.moments(c)
            if m["m00"] <= 1e-6:
                continue
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            cmask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(cmask, [c], -1, 255, thickness=cv2.FILLED)
            mean_hsv = cv2.mean(hsv, mask=cmask)[:3]
            mean_rgb = cv2.mean(rgb, mask=cmask)[:3]
            sim = self._color_sim(np.asarray(mean_hsv))
            if sim < self.min_sim:
                continue
            # Saturate the area reward so a large off-color region cannot outrank a
            # small well-matched target; color identity dominates the ranking.
            score = sim * math.sqrt(min(area, self.area_ref))
            if prev_center is not None:
                dist = math.hypot(cx - prev_center[0], cy - prev_center[1])
                if dist < self.gate_px:
                    score *= 1.6
            if score <= best_score:
                continue
            peri = float(cv2.arcLength(c, True))
            circ = float(min(1.0, 4.0 * math.pi * area / max(peri * peri, 1e-6)))
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            aspect = float(max(rw, rh) / max(min(rw, rh), 1e-6))
            hull = cv2.convexHull(c)
            hull_area = float(cv2.contourArea(hull))
            solidity = float(min(1.0, area / max(hull_area, 1e-6)))
            bx, by, bw, bh = cv2.boundingRect(c)
            extent = float(area / max(bw * bh, 1e-6))
            best = Detection(
                found=True, cx=float(cx), cy=float(cy), area=area,
                bbox=(int(bx), int(by), int(bw), int(bh)),
                circularity=circ, aspect=aspect, solidity=solidity, extent=extent,
                shape_class=classify_shape(circ, aspect, solidity, extent),
                confidence=float(min(1.0, sim)),
                mean_rgb=tuple(float(v) for v in mean_rgb),
                mean_hsv=tuple(float(v) for v in mean_hsv),
            )
            best_score = score
        return best if best is not None else Detection()


def enroll_hint_from_center(rgb: np.ndarray, half: int = 14) -> np.ndarray | None:
    """Median RGB of saturated pixels in a center crop (target assumed centered)."""
    h, w, _ = rgb.shape
    crop = rgb[h // 2 - half:h // 2 + half, w // 2 - half:w // 2 + half]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    sel = hsv[..., 1] > 60
    if int(sel.sum()) < 8:
        return None
    return np.median(crop[sel], axis=0).astype(np.float32) / 255.0


__all__ = ["Detection", "ShapeDetector", "classify_shape", "enroll_hint_from_center"]
