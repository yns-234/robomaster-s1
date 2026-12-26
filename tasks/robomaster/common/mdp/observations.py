"""Chassis kinematics and observation helpers for RoboMaster S1 tasks.

Why not reuse `mjlab.envs.mdp.base_lin_vel` / `base_ang_vel`?
  Because `robomaster_s1.xml` uses planar slide/yaw joints without a
  `<freejoint>`, `MjSpec.attach()` wraps `base_link` inside a stationary
  `mocap_base` body (`root_body_id`). As a result, `root_link_lin_vel_b` and
  `root_link_ang_vel_b` always read zero from `cvel[mocap_base]`. Computing the
  body-frame twist directly from `(base_x, base_y, base_yaw)` joint states is
  exact on both `native:cpu` and `warp:cuda` backends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _chassis_joint_indices(asset: Entity) -> tuple[int, int, int]:
    """Return `(idx_x, idx_y, idx_yaw)` inside `asset.joint_names`."""
    names = asset.joint_names
    return (
        names.index("base_x"),
        names.index("base_y"),
        names.index("base_yaw"),
    )


def chassis_lin_vel_b(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Chassis linear velocity in body frame `[vbx, vby, 0]`, shape (N, 3)."""
    asset: Entity = env.scene[asset_cfg.name]
    ix, iy, iyaw = _chassis_joint_indices(asset)
    yaw = asset.data.joint_pos[:, iyaw]
    vwx = asset.data.joint_vel[:, ix]
    vwy = asset.data.joint_vel[:, iy]

    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)
    out = torch.zeros(env.num_envs, 3, device=env.device, dtype=vwx.dtype)
    out[:, 0] = cos_y * vwx + sin_y * vwy
    out[:, 1] = -sin_y * vwx + cos_y * vwy
    return out


def chassis_ang_vel_b(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Chassis angular velocity in body frame `[0, 0, wz]`, shape (N, 3)."""
    asset: Entity = env.scene[asset_cfg.name]
    _, _, iyaw = _chassis_joint_indices(asset)
    wz = asset.data.joint_vel[:, iyaw]

    out = torch.zeros(env.num_envs, 3, device=env.device, dtype=wz.dtype)
    out[:, 2] = wz
    return out


def base_yaw_rate(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Chassis yaw angular velocity in body frame `[wz]`, shape (N, 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    _, _, iyaw = _chassis_joint_indices(asset)
    return asset.data.joint_vel[:, iyaw : iyaw + 1]


__all__ = ["base_yaw_rate", "chassis_ang_vel_b", "chassis_lin_vel_b"]
