"""Batch 4b vision configuration: camera sensor builder + image domain randomization.

This module owns the *vision-only* pieces of ``robomaster.vision_avoid``:

* :func:`build_camera_sensor` -- a ``CameraSensorCfg`` wrapping the S1 gimbal-head
  forward camera at the requested render resolution (reuses the Batch-3 mount
  pose / FOV conventions from ``common.constants``);
* :class:`VisionDriftCfg` -- parameterized camera domain-randomization switches;
* :func:`front_camera_rgb` -- the actor observation term that reads the on-board
  camera RGB and applies the photometric drift on the observation tensor.

Scope note (see ``exports/robomaster_vision_4b/README.md`` for the full risk
list): mjlab's warp render context compiles one camera per model, shared by all
parallel environments. Per-env camera mount-pose jitter, per-env FOV jitter and
per-env obstacle-color/lighting randomization are **reserved** parameters here
(accepted, documented, but not yet wired to a per-env warp edit); the active
randomization path is the photometric tensor DR (brightness / contrast /
saturation / gamma / sensor noise), which needs no renderer changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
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
class VisionDriftCfg:
    """Parameterized camera domain-randomization switches.

    Attributes:
        enabled: master switch for the photometric observation DR.
        brightness_range: per-env brightness multiplier ``[min, max]`` applied
            to the 0-255 image. 1.0 = no change.
        contrast_range: per-env contrast multiplier about the 127.5 mid-gray.
        saturation_range: per-env saturation multiplier (1.0 = grayscale-free).
        gamma_range: per-env gamma ``[min, max]`` applied as ``x ** gamma``.
        noise_std: Gaussian sensor-noise std on the 0-255 scale (0 = off).
        # -- reserved/deferred (see module docstring) --
        pos_jitter_m: reserved mount-position jitter per axis (meters).
        rpy_jitter_deg: reserved mount-orientation jitter per axis (degrees).
        fov_jitter_deg: reserved diagonal-FOV jitter (degrees).
        obstacle_color_jitter: reserved per-env obstacle geom rgba jitter.
        lighting_jitter: reserved per-env light/background jitter.
    """

    enabled: bool = True
    brightness_range: tuple[float, float] = (0.80, 1.20)
    contrast_range: tuple[float, float] = (0.80, 1.20)
    saturation_range: tuple[float, float] = (0.70, 1.30)
    gamma_range: tuple[float, float] = (0.85, 1.15)
    noise_std: float = 8.0
    # Reserved: not yet applied per-env (warp camera/geom edit path TBD).
    pos_jitter_m: tuple[float, float, float] = (0.01, 0.01, 0.01)
    rpy_jitter_deg: tuple[float, float, float] = (3.0, 3.0, 3.0)
    fov_jitter_deg: float = 5.0
    obstacle_color_jitter: bool = True
    lighting_jitter: bool = True


#: Default render resolution for the 4b actor image. 96x54 keeps the 16:9 S1
#: camera aspect; 64x64 is the square alternative selectable from the CLI.
DEFAULT_IMAGE_WIDTH: int = 96
DEFAULT_IMAGE_HEIGHT: int = 54


def build_camera_sensor(
    camera_name: str,
    width: int,
    height: int,
    use_textures: bool = True,
    use_shadows: bool = False,
) -> CameraSensorCfg:
    """Build the on-board forward camera sensor for the 4b vision task.

    The mount pose / pitch reuse the Batch-3 S1 placeholder constants; the
    diagonal 120 deg FOV is converted to MuJoCo's vertical fovy for the
    requested (possibly non-16:9) render resolution.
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


def _per_env_scale(
    low: float, high: float, n: int, device: torch.device | str
) -> torch.Tensor:
    """Sample one scalar per environment in ``[low, high]``, shape ``[N,1,1,1]``."""
    return (torch.rand(n, 1, 1, 1, device=device) * (high - low) + low)


def apply_photometric_drift(
    img: torch.Tensor, drift: VisionDriftCfg, device: torch.device | str
) -> torch.Tensor:
    """Apply photometric DR to an ``[N, H, W, 3]`` uint8/float image (0-255 scale).

    Order: brightness -> contrast -> saturation -> gamma -> additive Gaussian
    noise. Output is clamped back to ``[0, 255]``. The function is a pure
    tensor op and runs on whatever device the image lives on.
    """
    n = img.shape[0]
    # Brightness: per-env multiplier.
    bright = _per_env_scale(*drift.brightness_range, n=n, device=device)
    img = img * bright
    # Contrast: about the 127.5 mid-gray.
    contrast = _per_env_scale(*drift.contrast_range, n=n, device=device)
    img = (img - 127.5) * contrast + 127.5
    # Saturation: mix toward the per-pixel gray.
    gray = img.mean(dim=-1, keepdim=True)
    sat = _per_env_scale(*drift.saturation_range, n=n, device=device)
    img = gray + (img - gray) * sat
    # Gamma: operate on a 0-1 normalized copy, then rescale.
    gamma = _per_env_scale(*drift.gamma_range, n=n, device=device)
    img = 255.0 * torch.pow(img.clamp(0.0, 255.0) / 255.0, gamma)
    # Additive Gaussian sensor noise.
    if drift.noise_std > 0.0:
        img = img + torch.randn_like(img) * drift.noise_std
    return img.clamp(0.0, 255.0)


def front_camera_rgb(
    env,
    camera_name: str,
    width: int,
    height: int,
    drift: VisionDriftCfg | None = None,
    play: bool = False,
) -> torch.Tensor:
    """Actor observation term: on-board camera RGB, channels-first ``[N, 3, H, W]``.

    Args:
        env: manager-based RL environment (injected by the observation manager).
        camera_name: registered camera sensor name in ``env.scene``.
        width: render width in pixels (must match the sensor cfg).
        height: render height in pixels (must match the sensor cfg).
        drift: vision DR config; ``None`` disables photometric drift.
        play: replay/evaluation mode -- disables all observation DR.

    Returns:
        Tensor ``[N, 3, H, W]`` float32 in ``[0, 1]``, channels-first, ready for
        the CNN encoder.
    """
    camera = env.scene[camera_name]
    rgb = camera.data.rgb  # [N, H, W, 3] uint8
    img = rgb.to(dtype=torch.float32)
    if drift is not None and drift.enabled and not play:
        img = apply_photometric_drift(img, drift, env.device)
    img = img / 255.0
    # [N, H, W, 3] -> [N, 3, H, W] (channels-first for Conv2d).
    img = img.permute(0, 3, 1, 2).contiguous()
    if img.shape[-2:] != (height, width):
        raise RuntimeError(
            f"[vision_avoid] camera frame shape {tuple(img.shape)} does not match "
            f"configured {height}x{width}"
        )
    return img


__all__ = [
    "DEFAULT_IMAGE_HEIGHT",
    "DEFAULT_IMAGE_WIDTH",
    "VisionDriftCfg",
    "apply_photometric_drift",
    "build_camera_sensor",
    "front_camera_rgb",
]
