"""Stage-B vision configuration: camera sensor builder + hard domain randomization.

Two DR layers, both active in training and disabled in play/evaluation:

* **photometric** -- brightness / contrast / saturation / gamma / sensor noise /
  white-balance tint / directional gradient lighting (per-env, on the tensor);
* **geometric** -- image-space affine (scale / translate / small rotation /
  rare horizontal mirror), radial barrel/pincushion distortion, and frame hold
  (low-frame-rate / motion-blur stand-in: reuse the previous frame on a small
  per-env probability).

Scope note (same limitation as 4b): the warp render context compiles one camera
per shared model, so per-env camera mount-pose / FOV jitter and per-env obstacle
geom rgba editing are not exposed here.  Mount-pose / pitch / FOV error are
approximated in image space by the affine/rotation/drift terms; obstacle color
variety is carried by the baked multi-color palette plus image-level color DR.
This is stated honestly in the export README.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from mjlab.sensor import CameraSensorCfg

from ..common.constants import (
    CAMERA_DIAG_FOV_DEG,
    CAMERA_PARENT_BODY,
    CAMERA_PITCH_DOWN_DEG,
    CAMERA_POS_IN_HEAD,
    camera_fovy_from_diagonal_fov,
    camera_quat_pitch_down,
)


@dataclass(frozen=True)
class HardDriftCfg:
    """Parameterized vision DR switches (training only)."""

    enabled: bool = True
    # Photometric
    brightness_range: tuple[float, float] = (0.75, 1.25)
    contrast_range: tuple[float, float] = (0.75, 1.25)
    saturation_range: tuple[float, float] = (0.60, 1.40)
    gamma_range: tuple[float, float] = (0.80, 1.20)
    noise_std: float = 10.0
    tint_range: tuple[float, float] = (-0.08, 0.08)  # RGB white-balance tint
    gradient_strength: float = 0.12  # directional top/side lighting gradient
    # Geometric (image-space)
    affine: bool = True
    scale_range: tuple[float, float] = (0.92, 1.05)
    translate_px: float = 4.0
    rotate_deg: float = 3.0
    mirror_prob: float = 0.12
    radial_distortion: bool = True
    radial_k1_range: tuple[float, float] = (-0.20, 0.20)
    # Frame hold (low frame rate / motion blur stand-in)
    frame_hold: bool = True
    frame_hold_prob: float = 0.08


DEFAULT_IMAGE_WIDTH: int = 96
DEFAULT_IMAGE_HEIGHT: int = 54


def build_camera_sensor(
    camera_name: str,
    width: int,
    height: int,
    use_textures: bool = True,
    use_shadows: bool = False,
) -> CameraSensorCfg:
    """On-board forward camera rigidly mounted on ``gimbal_pitch_link``.

    The parent body is the S1 gimbal pitch link, so the camera pans/tilts with
    ``gimbal_yaw`` / ``gimbal_pitch``; +X is the forward chassis direction.  The
    120 deg diagonal FOV (official S1 spec) is converted to MuJoCo vertical fovy
    for the 16:9 render resolution.
    """
    fovy = camera_fovy_from_diagonal_fov(CAMERA_DIAG_FOV_DEG, width, height)
    return CameraSensorCfg(
        name=camera_name,
        parent_body=CAMERA_PARENT_BODY,
        pos=CAMERA_POS_IN_HEAD,
        quat=camera_quat_pitch_down(CAMERA_PITCH_DOWN_DEG),
        fovy=fovy,
        width=width,
        height=height,
        data_types=("rgb",),
        use_textures=use_textures,
        use_shadows=use_shadows,
        enabled_geom_groups=(0, 1, 2),
    )


def _per_env_scale(low: float, high: float, n: int, device: torch.device | str) -> torch.Tensor:
    return torch.rand(n, 1, 1, 1, device=device) * (high - low) + low


def _apply_photometric(img: torch.Tensor, drift: HardDriftCfg, device: torch.device | str) -> torch.Tensor:
    n = img.shape[0]
    img = img * _per_env_scale(*drift.brightness_range, n, device)
    contrast = _per_env_scale(*drift.contrast_range, n, device)
    img = (img - 127.5) * contrast + 127.5
    gray = img.mean(dim=-1, keepdim=True)
    sat = _per_env_scale(*drift.saturation_range, n, device)
    img = gray + (img - gray) * sat
    gamma = _per_env_scale(*drift.gamma_range, n, device)
    img = 255.0 * torch.pow(img.clamp(0.0, 255.0) / 255.0, gamma)
    # White-balance tint per channel, per env.
    tint = (torch.rand(n, 1, 1, 3, device=device) * 2.0 - 1.0) * drift.tint_range[1]
    img = img + tint * 255.0
    # Directional gradient lighting (brighter on one side / top).
    if drift.gradient_strength > 0.0:
        h, w = img.shape[1], img.shape[2]
        xs = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, w, 1)
        ys = torch.linspace(-1.0, 1.0, h, device=device).view(1, h, 1, 1)
        grad_dir = torch.rand(n, 1, 1, 1, device=device) * 2.0 - 1.0
        grad = (xs * grad_dir + ys * (1.0 - grad_dir.abs())) * drift.gradient_strength
        img = img * (1.0 + grad)
    if drift.noise_std > 0.0:
        img = img + torch.randn_like(img) * drift.noise_std
    return img.clamp(0.0, 255.0)


def _apply_geometric(img: torch.Tensor, drift: HardDriftCfg, device: torch.device | str) -> torch.Tensor:
    """Image-space affine + radial distortion on ``[N, H, W, 3]`` float tensor."""
    n, h, w, _ = img.shape
    x = img.permute(0, 3, 1, 2).contiguous()  # [N,3,H,W]

    # Rare horizontal mirror (valid driving symmetry augmentation).
    if drift.mirror_prob > 0.0:
        mirror_mask = torch.rand(n, device=device) < drift.mirror_prob
        if bool(mirror_mask.any()):
            x[mirror_mask] = torch.flip(x[mirror_mask], dims=[3])

    if drift.affine:
        scale = _per_env_scale(*drift.scale_range, n, device).view(n)
        tx = (torch.rand(n, device=device) * 2.0 - 1.0) * (drift.translate_px / w)
        ty = (torch.rand(n, device=device) * 2.0 - 1.0) * (drift.translate_px / h)
        theta = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(drift.rotate_deg)
        cos_t = torch.cos(theta) * scale
        sin_t = torch.sin(theta) * scale
        # Affine matrix (normalized grid coords): [[a, b, tx], [c, d, ty]]
        affine = torch.stack(
            [
                torch.stack([cos_t, -sin_t, tx], dim=1),
                torch.stack([sin_t, cos_t, ty], dim=1),
            ],
            dim=1,
        )
        grid = F.affine_grid(affine, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    if drift.radial_distortion:
        k1 = (torch.rand(n, device=device) * 2.0 - 1.0) * drift.radial_k1_range[1]
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device),
            torch.linspace(-1.0, 1.0, w, device=device),
            indexing="ij",
        )
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(n, h, w, 2).clone()
        r2 = grid[..., 0] ** 2 + grid[..., 1] ** 2
        factor = 1.0 + k1.view(n, 1, 1) * r2
        grid[..., 0] = grid[..., 0] * factor
        grid[..., 1] = grid[..., 1] * factor
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    return x.permute(0, 2, 3, 1).contiguous()


def front_camera_rgb_hard(
    env,
    camera_name: str,
    width: int,
    height: int,
    drift: HardDriftCfg | None = None,
    play: bool = False,
) -> torch.Tensor:
    """Actor observation: on-board camera RGB, channels-first ``[N, 3, H, W]``.

    DR is applied on the tensor in training only; play/eval returns the raw
    render in [0, 1].
    """
    camera = env.scene[camera_name]
    rgb = camera.data.rgb  # [N, H, W, 3] uint8
    img = rgb.to(dtype=torch.float32)
    if drift is not None and drift.enabled and not play:
        img = _apply_photometric(img, drift, env.device)
        if drift.affine or drift.radial_distortion:
            img = _apply_geometric(img, drift, env.device)
        # Frame hold: reuse the previous per-env frame on a small probability.
        if drift.frame_hold and drift.frame_hold_prob > 0.0:
            if not hasattr(env, "_hard_last_frame"):
                env._hard_last_frame = img.clone()
            hold = torch.rand(env.num_envs, device=env.device) < drift.frame_hold_prob
            img[hold] = env._hard_last_frame[hold]
            env._hard_last_frame = img.clone()
    img = img / 255.0
    img = img.permute(0, 3, 1, 2).contiguous()
    if img.shape[-2:] != (height, width):
        raise RuntimeError(
            f"[vision-avoid-hard] camera frame shape {tuple(img.shape)} does not match "
            f"configured {height}x{width}"
        )
    return img


__all__ = [
    "DEFAULT_IMAGE_HEIGHT",
    "DEFAULT_IMAGE_WIDTH",
    "HardDriftCfg",
    "build_camera_sensor",
    "front_camera_rgb_hard",
]
