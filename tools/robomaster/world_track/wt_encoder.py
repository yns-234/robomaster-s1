"""Appearance encoder (small CNN, contrastively trained) + crop/projection helpers for world_track."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMG = 64


class AppearanceEncoder(nn.Module):
    """64x64 RGB crop -> L2-normalised embedding (InfoNCE contrastive training)."""

    def __init__(self, emb_dim: int = 32):
        super().__init__()
        self.emb_dim = emb_dim
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(inplace=True),
            nn.Linear(128, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.conv(x), dim=-1)


def info_nce_loss(emb: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """emb: [N, D] normalised, labels: [N] instance ids. Multi-positive InfoNCE."""
    sim = emb @ emb.T / temperature
    N = emb.shape[0]
    eye = torch.eye(N, dtype=torch.bool, device=emb.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels[:, None] == labels[None, :]) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    # for each anchor average log-prob over its positives
    pos_cnt = pos.sum(dim=1).clamp(min=1)
    loss = -(log_prob * pos).sum(dim=1) / pos_cnt
    return loss.mean()


def project_point(cam_pos, cam_mat, p_world, width: int, height: int, fovy_deg: float):
    """Project a world point into a MuJoCo camera image. Returns (u, v, depth) or None."""
    rel = np.asarray(p_world, dtype=float) - np.asarray(cam_pos, dtype=float)
    mat = np.asarray(cam_mat, dtype=float).reshape(3, 3)
    pc = mat.T @ rel
    depth = -pc[2]
    if depth <= 0.05:
        return None
    ty = math.tan(math.radians(fovy_deg) / 2.0)
    tx = ty * width / height
    u = 0.5 + 0.5 * (pc[0] / depth) / tx
    v = 0.5 - 0.5 * (pc[1] / depth) / ty
    return float(u * width), float(v * height), float(depth)


def crop_half_px(r_eff: float, depth: float, fovy_deg: float, height: int, k: float = 2.4) -> float:
    ty = math.tan(math.radians(fovy_deg) / 2.0)
    pr = (r_eff / max(depth, 1e-3)) / ty * (height / 2.0)
    return float(max(5.0, k * pr))


def crop_resize(img_u8: np.ndarray, cx: float, cy: float, half: float) -> np.ndarray:
    """Square crop around (cx, cy) with half-extent (px), bilinearly resized to IMGxIMG."""
    H, W = img_u8.shape[:2]
    half = float(min(max(half, 5.0), 0.48 * min(W, H)))
    x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
    # keep the box inside the image by shifting (no padding)
    if x0 < 0:
        x1 -= x0; x0 = 0.0
    if y0 < 0:
        y1 -= y0; y0 = 0.0
    if x1 > W:
        x0 -= (x1 - W); x1 = float(W)
    if y1 > H:
        y0 -= (y1 - H); y1 = float(H)
    x0 = max(0.0, x0); y0 = max(0.0, y0)
    im = Image.fromarray(img_u8).resize((IMG, IMG), Image.BILINEAR, box=(x0, y0, x1, y1))
    return np.asarray(im)


def to_tensor_batch(imgs) -> torch.Tensor:
    arr = np.stack(imgs).astype(np.float32) / 255.0
    return torch.from_numpy(arr.transpose(0, 3, 1, 2))


def quat_from_euler(yaw: float, pitch: float = 0.0, roll: float = 0.0):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return (cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr)