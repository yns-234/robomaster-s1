"""Chassis velocity-tracking rewards for RoboMaster S1 tasks.

Uses `chassis_lin_vel_b` / `chassis_ang_vel_b` from `observations.py` instead of
mjlab's `root_link_*` helpers, because `MjSpec.attach()` wraps a fixed-base
model inside a stationary `mocap_base` body whose `cvel` is always zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .observations import chassis_ang_vel_b, chassis_lin_vel_b

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_chassis_linear_velocity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Exponential reward for tracking commanded body-frame `(vx, vy)`."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    actual = chassis_lin_vel_b(env, asset_cfg=asset_cfg)
    err_sq = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
    return torch.exp(-err_sq / std**2)


def track_chassis_angular_velocity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Exponential reward for tracking commanded yaw rate `wz`."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    actual = chassis_ang_vel_b(env, asset_cfg=asset_cfg)
    err_sq = torch.square(command[:, 2] - actual[:, 2])
    return torch.exp(-err_sq / std**2)


__all__ = ["track_chassis_angular_velocity", "track_chassis_linear_velocity"]
