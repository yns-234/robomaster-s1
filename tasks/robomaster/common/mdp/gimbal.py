"""Shared gimbal kinematics, limits and action term for S1 gimbal tasks.

Locked forward kinematics (verified by ``tools/robomaster/probe_gimbal_kinematics.py``):

Chassis frame: +X forward, +Y left, +Z up.  ``gimbal_yaw`` hinge axis +Z,
``gimbal_pitch`` hinge axis +Y.

* Positive yaw turns the head toward +Y (left).
* Positive pitch rotates about +Y and tilts the head *downward*: the head
  forward vector after pitch ``theta`` has world Z = ``-sin(theta)``.

The head forward ray for gimbal joints ``(yaw, pitch)`` is::

    f = (cos(pitch) cos(yaw), cos(pitch) sin(yaw), -sin(pitch))

Official S1 limits (see ``common.constants``):
  * yaw control +/-250 deg (mechanical +/-270)
  * pitch control -20 .. +35 deg (mechanical -24 .. +41)
  * max speed 540 deg/s -> 0.4712 rad per 20 Hz control step.

This module owns the shared math and the position action term; task-specific
rewards / observations / resets live in each task package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.actuator.actuator import TransmissionType
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg

from ..constants import (
    GIMBAL_MAX_STEP_RAD,
    GIMBAL_PITCH_CONTROL_RAD,
    GIMBAL_YAW_CONTROL_RAD,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# ── Control limits (rad) ────────────────────────────────────────────────────
YAW_CTRL: tuple[float, float] = (
    -GIMBAL_YAW_CONTROL_RAD,
    GIMBAL_YAW_CONTROL_RAD,
)
PITCH_CTRL: tuple[float, float] = (
    float(GIMBAL_PITCH_CONTROL_RAD[0]),
    float(GIMBAL_PITCH_CONTROL_RAD[1]),
)
MAX_STEP_RAD: float = float(GIMBAL_MAX_STEP_RAD)

#: Joint order used by the action term / observations.
JOINT_ORDER: tuple[str, str] = ("gimbal_yaw", "gimbal_pitch")
ACTUATOR_ORDER: tuple[str, str] = ("act_gyaw", "act_gpitch")


# ── Kinematics ─────────────────────────────────────────────────────────────


def head_forward(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """Unit forward ray of the gimbal head, shape ``[N, 3]`` (chassis frame)."""
    cp = torch.cos(pitch)
    return torch.stack(
        (cp * torch.cos(yaw), cp * torch.sin(yaw), -torch.sin(pitch)), dim=-1
    )


def target_position(
    yaw: torch.Tensor,
    pitch: torch.Tensor,
    distance: torch.Tensor,
    base_z: float = 0.08,
) -> torch.Tensor:
    """Target point along the head ray at ``distance`` m, chassis frame.

    Returns ``[N, 3]`` ``(x, y, z)``; ``z`` is world height relative to ground.
    """
    f = head_forward(yaw, pitch)
    return torch.stack(
        (
            distance * f[:, 0],
            distance * f[:, 1],
            base_z + distance * f[:, 2],
        ),
        dim=-1,
    )


def angles_from_position(
    pos: torch.Tensor, base_z: float = 0.08
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse FK: chassis-frame target ``(x,y,z)`` -> ``(yaw, pitch)`` rad.

    ``pitch`` positive = head down (matches joint sign).
    """
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    horiz = torch.sqrt(x * x + y * y + 1e-12)
    yaw = torch.atan2(y, x)
    pitch = -torch.atan2(z - base_z, horiz)
    return yaw, pitch


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle to ``[-pi, pi]``."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def angle_error(target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Shortest signed angular error ``target - current`` wrapped to [-pi, pi]."""
    return wrap_angle(target - current)


# ── Action term ────────────────────────────────────────────────────────────


@dataclass(kw_only=True)
class GimbalPositionActionCfg(BaseActionCfg):
    """Config for the gimbal 2-axis position action with firmware speed limit.

    Policy action in ``[-1, 1]`` is mapped to absolute joint targets inside the
    official control range; each step the target may move by at most
    ``GIMBAL_MAX_STEP_RAD`` (540 deg/s at 20 Hz), mirroring the real S1
    firmware position command.
    """

    use_default_offset: bool = False

    def __post_init__(self) -> None:
        self.transmission_type = TransmissionType.JOINT

    def build(self, env: ManagerBasedRlEnv) -> "GimbalPositionAction":
        return GimbalPositionAction(self, env)


class GimbalPositionAction(BaseAction):
    """Absolute position targets for ``gimbal_yaw`` / ``gimbal_pitch``.

    Enforces:
      * action -> joint target inside control range (clip);
      * per-step angular speed limit ``MAX_STEP_RAD`` vs the previous target;
      * per-env previous-target buffer cleared on reset.
    """

    cfg: GimbalPositionActionCfg

    def __init__(self, cfg: GimbalPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        n = self.num_envs
        device = self.device
        self._lo = torch.tensor(
            [YAW_CTRL[0], PITCH_CTRL[0]], device=device, dtype=torch.float32
        )
        self._hi = torch.tensor(
            [YAW_CTRL[1], PITCH_CTRL[1]], device=device, dtype=torch.float32
        )
        self._scale = (self._hi - self._lo) * 0.5
        self._offset = (self._hi + self._lo) * 0.5
        self._prev_target = torch.zeros(n, self.action_dim, device=device)
        self._step_limit = torch.full((self.action_dim,), MAX_STEP_RAD, device=device)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        target = self._offset + actions * self._scale
        self._processed_actions = torch.clamp(target, self._lo, self._hi)

    def apply_actions(self) -> None:
        desired = self._processed_actions
        delta = desired - self._prev_target
        delta = torch.clamp(delta, -self._step_limit, self._step_limit)
        target = self._prev_target + delta
        target = torch.clamp(target, self._lo, self._hi)
        self._prev_target = target
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._prev_target[:] = 0.0
        else:
            self._prev_target[env_ids] = 0.0
