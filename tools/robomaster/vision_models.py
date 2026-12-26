"""Shared vision policy models for Batch 4b (``robomaster.vision_avoid``).

Two model sides:

* :class:`VisionActor` -- the student vision policy: a lightweight CNN encoder
  over the on-board camera RGB (channels-first ``[N, 3, H, W]`` in [0, 1]) plus
  an MLP head mapping the 256-d latent to the 3-d chassis velocity action.
  Conv + head parameter count is roughly 150-180k for the default 96x54 image
  (see :func:`VisionCNNEncoder`).
* :func:`build_teacher_mlp` / :func:`load_teacher_checkpoint` -- the Batch-4a
  privileged MLP actor, reconstructed to match a 4a checkpoint's ``actor_state_dict``
  (MLP layers + empirical observation normalizer + Gaussian std).  The teacher
  is eval-only and labels the student during distillation.

Nothing here touches the simulator; tensors follow whatever device the caller
passes.  CPU-shape/static checks can run this module without MuJoCo/warp.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tensordict import TensorDict
from rsl_rl.models import MLPModel

#: Student action dimension: chassis (vx, vy, yaw-rate), same contract as 4a.
STUDENT_ACTION_DIM: int = 3
#: CNN -> MLP latent width.
LATENT_DIM: int = 256


class VisionCNNEncoder(nn.Module):
    """Lightweight CNN encoder: 3 conv layers + global average pool -> latent.

    Architecture (kept small for an on-board S1 deployment target):

    * Conv 3->16, k5, s2, pad2, ELU
    * Conv 16->32, k3, s2, pad1, ELU
    * Conv 32->32, k3, s2, pad1, ELU
    * Adaptive average pool to 4x4, flatten -> 32*4*4 = 512
    * Linear 512 -> ``latent_dim``, ELU

    The global pool makes the encoder independent of the exact input resolution
    (96x54 or 64x64 both work); the flatten width is computed once from a dummy
    CPU tensor at construction time.
    """

    def __init__(
        self,
        image_height: int,
        image_width: int,
        latent_dim: int = LATENT_DIM,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        # Determine the flattened width from a dummy CPU tensor (no GPU/warp needed).
        with torch.no_grad():
            flat_dim = int(self.conv(torch.zeros(1, in_channels, image_height, image_width)).shape[1])
        self.fc = nn.Linear(flat_dim, latent_dim)
        self.activation = nn.ELU()
        self.flat_dim = flat_dim
        self.latent_dim = latent_dim

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.activation(self.fc(self.conv(image)))


class VisionActor(nn.Module):
    """Student vision policy: CNN encoder + MLP action head (deterministic mean).

    Output is the policy mean action in the normalized chassis velocity space,
    matching the 4a teacher action contract ``(base_x, base_y, base_yaw)``.
    Stochastic sampling for any later PPO stage can wrap this head with a
    Gaussian distribution; the distillation/eval path uses the mean directly.

    ``proprio_dim`` (default 0) appends a small proprioceptive vector (e.g. the
    gimbal joint angles, which the real S1 reports from its encoders) to the
    CNN latent before the head.  Stage-B / 4b students keep ``proprio_dim=0``
    and are bit-compatible with the original checkpoints; Stage-C tracking
    students use ``proprio_dim=2`` (normalised gimbal yaw / pitch) because the
    camera is mounted *on* the gimbal, so absolute pointing needs the joint
    angle to convert a pixel offset (relative bearing) into an absolute angle.
    """

    def __init__(
        self,
        image_height: int,
        image_width: int,
        action_dim: int = STUDENT_ACTION_DIM,
        latent_dim: int = LATENT_DIM,
        hidden_dim: int = 128,
        proprio_dim: int = 0,
        residual_proprio: bool = False,
        spatial_softmax: bool = False,
        frame_stack: int = 1,
    ) -> None:
        super().__init__()
        # frame_stack: number of consecutive RGB frames stacked on the channel
        # axis (3 * frame_stack input channels). Order is [current, prev, ...]:
        # the leading 3 channels are always the current frame, so a checkpoint
        # trained with frame_stack=1 warm-starts a frame_stack=2 model by
        # zero-filling the extra channels.
        self.frame_stack = int(frame_stack)
        self.encoder = VisionCNNEncoder(
            image_height, image_width, latent_dim, in_channels=3 * self.frame_stack
        )
        # spatial_softmax: "find the keypoint" inductive bias.  Instead of
        # pooling the 32-channel conv feature map into a 4x4 grid (which throws
        # away the sub-cell position needed for ~4 deg pointing precision), a
        # 1-channel attention map is softmax-normalised over the pixels and the
        # *expected* pixel coordinates (ex, ey) in [-1, 1]^2 are the features
        # that feed the MLP head.  Works for any input resolution.
        self.spatial_softmax = bool(spatial_softmax)
        if self.spatial_softmax:
            self.attn = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=1),
                nn.ELU(),
                nn.Conv2d(32, 1, kernel_size=1),
            )
            head_in = 2 + int(proprio_dim)
        else:
            self.attn = None
            head_in = latent_dim + int(proprio_dim)
        self.last_keypoint: torch.Tensor | None = None
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.action_dim = action_dim
        self.image_height = image_height
        self.image_width = image_width
        self.proprio_dim = int(proprio_dim)
        # residual_proprio: the gimbal_track action is an absolute joint target
        # whose normalisation matches the normalised gimbal encoder reading, so
        # action == proprio + normalised(target - gimbal bearing).  Predicting
        # the residual and adding the proprio on top gives the student a free
        # "hold current pose" prior and turns the learning problem into
        # "image -> bearing" only.
        self.residual_proprio = bool(residual_proprio)

    def forward(self, image: torch.Tensor, proprio: torch.Tensor | None = None) -> torch.Tensor:
        if self.proprio_dim > 0 and proprio is None:
            raise ValueError("VisionActor with proprio_dim>0 requires a proprio tensor")
        if self.spatial_softmax:
            feat = self.encoder.conv[:6](image)  # [N, 32, h, w] before the pool
            n, _, h, w = feat.shape
            score = self.attn(feat).reshape(n, 1, h * w)
            prob = torch.softmax(score, dim=-1)
            gx = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
            gy = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
            grid_x = gx.view(1, 1, 1, w).expand(n, 1, h, w).reshape(n, 1, h * w)
            grid_y = gy.view(1, 1, h, 1).expand(n, 1, h, w).reshape(n, 1, h * w)
            ex = (prob * grid_x).sum(-1)
            ey = (prob * grid_y).sum(-1)
            z = torch.cat([ex, ey], dim=-1)
            # Auxiliary keypoint read-out (training only): the expected pixel
            # coordinates can be supervised against the *true* projected ball
            # position so the attention map learns to localise the target
            # instead of only being shaped by the noisy action-regression
            # gradient.  Not part of the action path/computation.
            self.last_keypoint = z
            if self.proprio_dim > 0:
                z = torch.cat([z, proprio.reshape(n, -1).to(z.dtype)], dim=-1)
        else:
            z = self.encoder(image)
            if self.proprio_dim > 0:
                z = torch.cat([z, proprio.reshape(z.shape[0], -1).to(z.dtype)], dim=-1)
        out = self.head(z)
        if self.residual_proprio and proprio is not None:
            # proprio may carry extra non-position channels after the first two
            # (e.g. [pos_yaw, pos_pitch, vel_yaw, vel_pitch]); the residual is
            # added to the joint-position target only.
            out = out + proprio.reshape(out.shape[0], -1)[:, : out.shape[1]].to(out.dtype)
        return out

    @torch.no_grad()
    def act(self, image: torch.Tensor, proprio: torch.Tensor | None = None) -> torch.Tensor:
        """Deterministic inference action (eval mode semantics)."""
        self.eval()
        return self.forward(image, proprio)


def build_teacher_mlp(
    obs_dim: int = 27,
    action_dim: int = STUDENT_ACTION_DIM,
    hidden_dims: tuple[int, ...] = (256, 128, 64),
    init_std: float = 0.9,
    std_range: tuple[float, float] = (0.35, 1.5),
) -> MLPModel:
    """Reconstruct the 4a privileged MLP actor for checkpoint loading.

    The architecture mirrors ``tasks/robomaster/avoid/rl_cfg.py``: hidden
    (256, 128, 64), ELU, empirical observation normalization enabled, Gaussian
    scalar std with the 4a std range.  The synthetic observation TensorDict only
    exists to satisfy rsl_rl's model constructor; real inputs are supplied at
    forward time.
    """
    obs = TensorDict({"teacher": torch.zeros(1, obs_dim)})
    obs_groups = {"teacher": ("teacher",)}
    distribution_cfg = {
        "class_name": "GaussianDistribution",
        "init_std": init_std,
        "std_type": "scalar",
        "std_range": std_range,
    }
    return MLPModel(
        obs,
        obs_groups,
        "teacher",
        action_dim,
        hidden_dims=list(hidden_dims),
        activation="elu",
        obs_normalization=True,
        distribution_cfg=distribution_cfg,
    )


def teacher_forward(teacher: MLPModel, low_dim_obs: torch.Tensor) -> torch.Tensor:
    """Teacher deterministic mean action from a low-dim observation tensor."""
    td = TensorDict({"teacher": low_dim_obs})
    return teacher(td, stochastic_output=False)


def load_teacher_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    obs_dim: int = 27,
) -> MLPModel:
    """Load a 4a checkpoint's ``actor_state_dict`` into a fresh teacher MLP.

    Raises ``KeyError`` if the checkpoint has no actor state (e.g. a student
    checkpoint was passed by mistake).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    actor_state = checkpoint.get("actor_state_dict")
    if actor_state is None:
        raise KeyError(
            f"checkpoint {path} has no 'actor_state_dict' (keys: {list(checkpoint.keys())}); "
            "expected a Batch-4a teacher checkpoint"
        )
    teacher = build_teacher_mlp(obs_dim=obs_dim)
    teacher.load_state_dict(actor_state, strict=True)
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    return teacher


def student_checkpoint_dict(
    student: VisionActor,
    *,
    image_width: int,
    image_height: int,
    action_dim: int,
    teacher_checkpoint: str,
    iteration: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the serializable student checkpoint dict (model + config metadata)."""
    payload: dict[str, Any] = {
        "student_state_dict": student.state_dict(),
        "config": {
            "image_width": image_width,
            "image_height": image_height,
            "action_dim": action_dim,
            "latent_dim": LATENT_DIM,
            "proprio_dim": int(getattr(student, "proprio_dim", 0)),
            "residual_proprio": bool(getattr(student, "residual_proprio", False)),
            "spatial_softmax": bool(getattr(student, "spatial_softmax", False)),
            "frame_stack": int(getattr(student, "frame_stack", 1)),
            "model_class": "VisionActor",
        },
        "teacher_checkpoint": str(teacher_checkpoint),
        "iter": iteration,
    }
    if extra:
        payload["extra"] = extra
    return payload


def load_student_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> VisionActor:
    """Rebuild a :class:`VisionActor` from a saved student checkpoint dict."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint.get("config")
    if config is None or "student_state_dict" not in checkpoint:
        raise KeyError(f"checkpoint {path} is not a valid student vision checkpoint")
    student = VisionActor(
        image_height=int(config["image_height"]),
        image_width=int(config["image_width"]),
        action_dim=int(config.get("action_dim", STUDENT_ACTION_DIM)),
        latent_dim=int(config.get("latent_dim", LATENT_DIM)),
        proprio_dim=int(config.get("proprio_dim", 0)),
        residual_proprio=bool(config.get("residual_proprio", False)),
        spatial_softmax=bool(config.get("spatial_softmax", False)),
        frame_stack=int(config.get("frame_stack", 1)),
    )
    student.load_state_dict(checkpoint["student_state_dict"], strict=True)
    student.to(device)
    student.eval()
    return student


__all__ = [
    "LATENT_DIM",
    "STUDENT_ACTION_DIM",
    "VisionActor",
    "VisionCNNEncoder",
    "build_teacher_mlp",
    "load_student_checkpoint",
    "load_teacher_checkpoint",
    "student_checkpoint_dict",
    "teacher_forward",
]




