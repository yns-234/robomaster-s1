"""Visual candidate detection for the world_track perception loop (no ground-truth involved).

Onboard RGB frame (uint8 HxWx3) -> saturated/bright blob mask -> connected components -> candidate boxes.
Filters: minimum/maximum area, image border contact, aspect ratio, bottom band (robot barrel), extreme size.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage


def hsv_prepare(img_rgb: np.ndarray, v_min: float = 0.42, s_min: float = 0.40, bottom_cut: float = 0.84, hbins: int = 12):
    """One pass over the frame: saturated-bright mask + HSV quantisation bins (hue*hbins x sat(2) x val(2)) with the
    exact binning of color_signature().  Returns (mask, bins)."""
    x = img_rgb.astype(np.float32) / 255.0
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    v = mx
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    m = (v > v_min) & (s > s_min)
    H = img_rgb.shape[0]
    m[int(H * bottom_cut):, :] = False
    rr, gg, bb = x[..., 0], x[..., 1], x[..., 2]
    d = np.maximum(mx - mn, 1e-6)
    h = np.zeros_like(mx)
    isr = mx == rr
    h[isr] = ((gg - bb)[isr] / d[isr]) % 6.0
    isg = (mx == gg) & ~isr
    h[isg] = ((bb - rr)[isg] / d[isg]) + 2.0
    isb = ~isr & ~isg
    h[isb] = ((rr - gg)[isb] / d[isb]) + 4.0
    h = (h / 6.0) % 1.0
    hb = np.minimum((h * hbins).astype(np.int32), hbins - 1)
    sb = (s > 0.62).astype(np.int32)
    vb = (mx > 0.72).astype(np.int32)
    return m, (hb * 4 + sb * 2 + vb).astype(np.int32)


def hsv_mask(img_rgb: np.ndarray, v_min: float = 0.42, s_min: float = 0.40, bottom_cut: float = 0.84) -> np.ndarray:
    x = img_rgb.astype(np.float32) / 255.0
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    v = mx
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    m = (v > v_min) & (s > s_min)
    H = img_rgb.shape[0]
    m[int(H * bottom_cut):, :] = False
    return m


def detect_candidates(img_rgb: np.ndarray, max_area_frac: float = 0.06, min_area: float = 8.0,
                      aspect_max: float = 4.0, border: int = 2, pre=None):
    m = hsv_mask(img_rgb) if pre is None else pre[0]
    H, W = m.shape
    # merge stripe/checker fragments of one object (gap <= 2 px) before labelling
    m = ndimage.binary_closing(m, structure=np.ones((3, 3), dtype=bool))
    lab, n = ndimage.label(m)
    if n == 0:
        return []
    objs = ndimage.find_objects(lab)
    areas = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    out = []
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        area = float(areas[i])
        if area < min_area or area > max_area_frac * W * H:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        bw, bh = x1 - x0, y1 - y0
        # reject blobs that touch the image border (ramp / wall / bridge / marker strips extending out of frame)
        if x0 < border or y0 < border or x1 > W - border or y1 > H - border:
            continue
        if max(bw, bh) > aspect_max * max(1, min(bw, bh)):
            continue
        if bw > 0.45 * W or bh > 0.60 * H:
            continue
        sub = lab[sl] == (i + 1)
        ys, xs = np.nonzero(sub)
        out.append({
            "cx": float(x0 + xs.mean()), "cy": float(y0 + ys.mean()),
            "bbox": (int(x0), int(y0), int(x1), int(y1)), "bw": int(bw), "bh": int(bh), "area": area,
        })
    return out

def _smooth_hue(h: np.ndarray, hbins: int = 12) -> np.ndarray:
    """Circular [0.25, 0.5, 0.25] smoothing along the hue axis of a [hbins x 4] (hue x sat/val) histogram."""
    hh = np.asarray(h, dtype=np.float32).reshape(hbins, 4)
    return (0.5 * hh + 0.25 * np.roll(hh, 1, axis=0) + 0.25 * np.roll(hh, -1, axis=0)).reshape(-1).astype(np.float32)


def color_signature(img_rgb: np.ndarray, u: float, v: float, half: float, hbins: int = 12, lo: bool = False) -> np.ndarray:
    """Foreground colour signature around (u, v): L2-normalised [hue(hbins) x sat(2) x val(2)] histogram.
    lo=False (default, used for appearance scoring): strict saturated foreground mask; lo=True: low-saturation mask
    used only to build the colour-likelihood weights that segment dim targets."""
    H, W = img_rgb.shape[:2]
    r = int(max(4.0, round(half * 0.85)))
    x0, x1 = max(0, int(round(u)) - r), min(W, int(round(u)) + r + 1)
    y0, y1 = max(0, int(round(v)) - r), min(H, int(round(v)) + r + 1)
    dim = hbins * 4
    patch = img_rgb[y0:y1, x0:x1]
    if patch.size == 0:
        return np.zeros(dim, dtype=np.float32)
    x = patch.astype(np.float32) / 255.0
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    m = ((mx > 0.22) & (s > 0.10)) if lo else ((mx > 0.30) & (s > 0.26))
    if int(m.sum()) < 6:
        yy, xx = np.mgrid[0:patch.shape[0], 0:patch.shape[1]]
        m = ((xx - (u - x0)) ** 2 + (yy - (v - y0)) ** 2) <= (0.55 * r) ** 2
        if int(m.sum()) < 3:
            return np.zeros(dim, dtype=np.float32)
    rr, gg, bb = x[..., 0], x[..., 1], x[..., 2]
    d = np.maximum(mx - mn, 1e-6)
    h = np.zeros_like(mx)
    isr = mx == rr
    h[isr] = ((gg - bb)[isr] / d[isr]) % 6.0
    isg = (mx == gg) & ~isr
    h[isg] = ((bb - rr)[isg] / d[isg]) + 2.0
    isb = ~isr & ~isg
    h[isb] = ((rr - gg)[isb] / d[isb]) + 4.0
    h = (h / 6.0) % 1.0
    hb = np.minimum((h * hbins).astype(np.int64), hbins - 1)
    sb = (s > 0.62).astype(np.int64)
    vb = (mx > 0.72).astype(np.int64)
    flat = (hb * 4 + sb * 2 + vb)[m]
    hist = np.bincount(flat, minlength=dim).astype(np.float32)
    # circular [0.25, 0.5, 0.25] smoothing along the hue axis (mitigates 12-bin boundary / hue drift)
    nrm = float(np.linalg.norm(hist))
    return hist / nrm if nrm > 1e-9 else hist


def _hsv_quant(img_rgb: np.ndarray, hbins: int = 12):
    """Per-pixel HSV quantisation identical to color_signature(): returns (bins [H,W], mask [H,W])."""
    x = img_rgb.astype(np.float32) / 255.0
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    mask = (mx > 0.30) & (s > 0.26)
    rr, gg, bb = x[..., 0], x[..., 1], x[..., 2]
    d = np.maximum(mx - mn, 1e-6)
    h = np.zeros_like(mx)
    isr = mx == rr
    h[isr] = ((gg - bb)[isr] / d[isr]) % 6.0
    isg = (mx == gg) & ~isr
    h[isg] = ((bb - rr)[isg] / d[isg]) + 2.0
    isb = ~isr & ~isg
    h[isb] = ((rr - gg)[isb] / d[isb]) + 4.0
    h = (h / 6.0) % 1.0
    hb = np.minimum((h * hbins).astype(np.int64), hbins - 1)
    sb = (s > 0.62).astype(np.int64)
    vb = (mx > 0.72).astype(np.int64)
    return hb * 4 + sb * 2 + vb, mask


def colour_likelihood_candidates(img_rgb: np.ndarray, bank_lane, hbins: int = 12, peak_frac: float = 0.35,
                                 min_area: float = 3.0, max_area_frac: float = 0.06, aspect_max: float = 4.0,
                                 border: int = 2, pre=None):
    """Target-colour-likelihood segmentation learned from THIS lane's 12-frame colour-signature bank.
    Every saturated pixel votes with the bank weight of its hue(12) x sat(2) x val(2) bin; the weighted map is
    smoothed (sigma 0.8 px) and thresholded at peak_frac*peak; connected components of target-coloured pixels
    split a target that is fused with differently coloured distractors into its own component.
    Returns candidates with cx/cy = likelihood-weighted centroid, r_eq = sqrt(area/pi) (for crop sizing)."""
    H, W = img_rgb.shape[:2]
    if pre is None:
        m, bins = hsv_prepare(img_rgb, hbins=hbins)
    else:
        m, bins = pre
    if not bool(m.any()):
        return []
    # vectorised bank-weight lookup (bank weights are cached per lane by the caller as a [48] float32 array)
    w = bank_lane if isinstance(bank_lane, np.ndarray) and bank_lane.ndim == 1 else \
        np.asarray(bank_lane, dtype=np.float32).max(axis=0).reshape(-1)
    w = np.ascontiguousarray(w, dtype=np.float32)
    like = np.where(m, w[bins], 0.0).astype(np.float32)
    like = ndimage.gaussian_filter(like, sigma=0.8)
    peak = float(like.max())
    if peak <= 1e-6:
        return []
    lm = m & (like >= peak_frac * peak)
    lab, n = ndimage.label(lm)
    if n == 0:
        return []
    objs = ndimage.find_objects(lab)
    areas = ndimage.sum(lm, lab, index=np.arange(1, n + 1))
    out = []
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        area = float(areas[i])
        if area < min_area or area > max_area_frac * W * H:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        bw, bh = x1 - x0, y1 - y0
        if x0 < border or y0 < border or x1 > W - border or y1 > H - border:
            continue
        if max(bw, bh) > aspect_max * max(1, min(bw, bh)):
            continue
        if bw > 0.45 * W or bh > 0.60 * H:
            continue
        sub = lab[sl] == (i + 1)
        ys, xs = np.nonzero(sub)
        ww = like[sl][sub].astype(np.float64)
        sw = float(ww.sum()) + 1e-9
        cx = float(x0 + (xs * ww).sum() / sw)
        cy = float(y0 + (ys * ww).sum() / sw)
        out.append({"cx": cx, "cy": cy, "bbox": (int(x0), int(y0), int(x1), int(y1)), "bw": int(bw), "bh": int(bh),
                    "area": area, "r_eq": float(math.sqrt(area / math.pi))})
    return out


def assess_enrollment_crop(crop_rgb: np.ndarray, *, min_fg_frac: float = 0.08, max_border_red_frac: float = 0.30) -> dict:
    """Quality gate for enrollment target crops (catches background bollards intruding into prototype).

    Checks:
      - `fg_frac`: fraction of saturated/bright pixels inside the central 60% window.
      - `border_red_frac`: fraction of brick-red bollard-like pixels along the outer ring.
    """
    x = crop_rgb.astype(np.float32) / 255.0
    H, W = x.shape[:2]
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    fg = (mx > 0.30) & (sat > 0.25)

    cy0, cy1 = int(H * 0.20), int(H * 0.80)
    cx0, cx1 = int(W * 0.20), int(W * 0.80)
    fg_frac = float(fg[cy0:cy1, cx0:cx1].mean()) if cy1 > cy0 and cx1 > cx0 else 0.0

    # Brick-red pillar signature matching wt_terrain/phys_terrain bollard RGBA.
    is_red = (x[..., 0] > 0.45) & (x[..., 1] < 0.26) & (x[..., 2] < 0.18)
    border_mask = np.ones((H, W), dtype=bool)
    border_mask[cy0:cy1, cx0:cx1] = False
    border_red_frac = float(is_red[border_mask].mean()) if border_mask.any() else 0.0

    reasons = []
    if fg_frac < min_fg_frac:
        reasons.append(f"low_center_fg({fg_frac:.2f})")
    if border_red_frac > max_border_red_frac:
        reasons.append(f"background_red_intrusion({border_red_frac:.2f})")
    score = max(0.0, min(1.0, fg_frac - 0.8 * border_red_frac))
    return {
        "ok": len(reasons) == 0,
        "quality_score": round(score, 4),
        "fg_frac": round(fg_frac, 4),
        "border_red_frac": round(border_red_frac, 4),
        "reasons": reasons,
    }
