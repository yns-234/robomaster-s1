"""Velocity-command term with joint-space tracking metrics for RoboMaster S1.

Why this exists:
  `UniformVelocityCommand._update_metrics` (vendored mjlab) reads
  `robot.data.root_link_lin_vel_b` / `root_link_ang_vel_b`.  On the S1 model
  (`assets/robomaster/robomaster_s1.xml`) the base is a fixed-base articulation
  wrapped in a stationary `mocap_base`, so both quantities are always zero and
  the logged `Metrics/twist/error_vel_xy` / `error_vel_yaw` only measure how
  large the commands are -- no matter what the policy actually does.

  This subclass keeps the sampler, resampling timer and GUI untouched and only
  overrides the bookkeeping: errors are computed from the chassis joint states
  through `chassis_lin_vel_b` / `chassis_ang_vel_b` (the same helpers the
  rewards use) and accumulated as a running per-step mean, so the value logged
  at an episode reset is the true mean tracking error over that episode
  (units: m/s for xy norm, rad/s for yaw rate).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

from .mdp.observations import chassis_ang_vel_b, chassis_lin_vel_b

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


class S1UniformVelocityCommand(UniformVelocityCommand):
    """`UniformVelocityCommand` whose twist metrics read chassis joint velocities."""

    def __init__(self, cfg: S1UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._metric_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def _update_metrics(self) -> None:
        cmd = self.vel_command_b
        lin = chassis_lin_vel_b(self._env, asset_cfg=_DEFAULT_ASSET_CFG)
        ang = chassis_ang_vel_b(self._env, asset_cfg=_DEFAULT_ASSET_CFG)
        err_xy = torch.linalg.vector_norm(cmd[:, :2] - lin[:, :2], dim=-1)
        err_yaw = torch.abs(cmd[:, 2] - ang[:, 2])

        self._metric_steps += 1
        steps = self._metric_steps.to(err_xy.dtype).clamp(min=1.0)
        self.metrics["error_vel_xy"] += (
            err_xy - self.metrics["error_vel_xy"]
        ) / steps
        self.metrics["error_vel_yaw"] += (
            err_yaw - self.metrics["error_vel_yaw"]
        ) / steps

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        if env_ids is None:
            self._metric_steps[:] = 0
        else:
            self._metric_steps[env_ids] = 0
        return extras


@dataclass(kw_only=True)
class S1UniformVelocityCommandCfg(UniformVelocityCommandCfg):
    """Config that builds `S1UniformVelocityCommand`."""

    def build(self, env: ManagerBasedRlEnv) -> S1UniformVelocityCommand:
        return S1UniformVelocityCommand(self, env)


__all__ = ["S1UniformVelocityCommand", "S1UniformVelocityCommandCfg"]