"""Stage A: static-target gimbal pointing reset / observations / rewards / terminations.

Kinematics and official limits live in ``common.mdp.gimbal``. This module holds
the per-task target randomisation (with an easy->hard curriculum), low-dim
observations, dense shaping and the early-stop success criterion.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ...common.constants import GIMBAL_YAW_CONTROL_RAD
from ...common.mdp.gimbal import (
    PITCH_CTRL,
    YAW_CTRL,
    angle_error,
    target_position,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

#: Target sampling envelopes (rad / m).
#: Yaw stays inside the +/-250 deg control range; pitch inside -20..+35 deg.
YAW_FULL_HALF: float = math.radians(240.0)
PITCH_FULL_LO: float = math.radians(-19.0)
PITCH_FULL_HI: float = math.radians(34.0)
DISTANCE_RANGE: tuple[float, float] = (1.2, 3.0)

#: Curriculum: per-env episode count over which the target range expands.
CURRICULUM_EPISODES: int = 80
CURRICULUM_START_SCALE: float = 0.15

#: Success criterion.
SUCCESS_ANGLE_RAD: float = math.radians(2.0)
SUCCESS_HOLD_STEPS: int = 3

#: Normalisation halves.
_YAW_HALF = GIMBAL_YAW_CONTROL_RAD
_PITCH_MID = 0.5 * (PITCH_CTRL[0] + PITCH_CTRL[1])
_PITCH_HALF = 0.5 * (PITCH_CTRL[1] - PITCH_CTRL[0])

TARGET_GEOM = "gimbal_target_sphere"
TARGET_JOINTS: tuple[str, str, str] = (
    "gimbal_target_tx",
    "gimbal_target_ty",
    "gimbal_target_tz",
)


def _gimbal_indices(asset) -> tuple[int, int]:
    names = asset.joint_names
    return names.index("gimbal_yaw"), names.index("gimbal_pitch")


def _ensure_buffers(env: "ManagerBasedRlEnv") -> None:
    if hasattr(env, "_gimbal_target_yaw"):
        return
    n = env.num_envs
    dev = env.device
    env._gimbal_target_yaw = torch.zeros(n, device=dev)
    env._gimbal_target_pitch = torch.zeros(n, device=dev)
    env._gimbal_target_dist = torch.zeros(n, device=dev)
    env._gimbal_target_pos = torch.zeros(n, 3, device=dev)
    env._gimbal_hold_steps = torch.zeros(n, dtype=torch.long, device=dev)
    env._gimbal_success = torch.zeros(n, dtype=torch.bool, device=dev)
    env._gimbal_ep_count = torch.zeros(n, dtype=torch.long, device=dev)

    # Target slide-joint qpos / qvel addresses.
    import mujoco

    qadr, vadr = [], []
    for name in TARGET_JOINTS:
        jid = mujoco.mj_name2id(
            env.sim.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if jid < 0:
            raise RuntimeError(f"[gimbal] target joint {name!r} not found in spec_fn")
        qadr.append(int(env.sim.mj_model.jnt_qposadr[jid]))
        vadr.append(int(env.sim.mj_model.jnt_dofadr[jid]))
    env._gimbal_target_qadr = torch.tensor(qadr, device=dev, dtype=torch.long)
    env._gimbal_target_vadr = torch.tensor(vadr, device=dev, dtype=torch.long)


def _curriculum_scale(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> torch.Tensor:
    """0..1 difficulty ramp from the per-env episode count."""
    frac = env._gimbal_ep_count[env_ids].float() / float(CURRICULUM_EPISODES)
    frac = frac.clamp(0.0, 1.0)
    return CURRICULUM_START_SCALE + (1.0 - CURRICULUM_START_SCALE) * frac


def reset_gimbal_targets(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    play: bool = False,
    play_random: bool = False,
) -> None:
    """Sample a static 3D target per env and write its visual prop into qpos."""
    _ensure_buffers(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    env_ids = env_ids.to(dtype=torch.long, device=env.device)
    n = env_ids.numel()
    dev = env.device

    if play and not play_random:
        yaw = torch.full((n,), 0.0, device=dev)
        pitch = torch.full((n,), 0.10, device=dev)
        dist = torch.full((n,), 2.0, device=dev)
    else:
        if getattr(env, "_gimbal_force_full_range", False):
            scale = torch.ones(n, device=dev)
        else:
            scale = _curriculum_scale(env, env_ids)
        yaw_half = YAW_FULL_HALF * scale
        pitch_mid = 0.5 * (PITCH_FULL_LO + PITCH_FULL_HI)
        pitch_half = 0.5 * (PITCH_FULL_HI - PITCH_FULL_LO) * scale
        yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * yaw_half
        pitch = pitch_mid + (torch.rand(n, device=dev) * 2.0 - 1.0) * pitch_half
        dist = (
            torch.rand(n, device=dev) * (DISTANCE_RANGE[1] - DISTANCE_RANGE[0])
            + DISTANCE_RANGE[0]
        )
        # Bump the episode counter for the curriculum ramp.
        env._gimbal_ep_count[env_ids] += 1

    env._gimbal_target_yaw[env_ids] = yaw
    env._gimbal_target_pitch[env_ids] = pitch
    env._gimbal_target_dist[env_ids] = dist
    pos = target_position(yaw, pitch, dist, base_z=0.08)
    env._gimbal_target_pos[env_ids] = pos
    env._gimbal_hold_steps[env_ids] = 0
    env._gimbal_success[env_ids] = False

    origins = env.scene.env_origins[env_ids]
    qpos = env.sim.data.qpos
    qvel = env.sim.data.qvel
    qpos[env_ids, env._gimbal_target_qadr[0]] = origins[:, 0] + pos[:, 0]
    qpos[env_ids, env._gimbal_target_qadr[1]] = origins[:, 1] + pos[:, 1]
    qpos[env_ids, env._gimbal_target_qadr[2]] = pos[:, 2]
    for k in range(3):
        qvel[env_ids, env._gimbal_target_vadr[k]] = 0.0


# ── Observations ──────────────────────────────────────────────────────────


def gimbal_joint_pos_norm(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Normalised gimbal joint positions, ``[N, 2]`` in roughly [-1, 1]."""
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    yaw = jp[:, iy] / _YAW_HALF
    pitch = (jp[:, ip] - _PITCH_MID) / _PITCH_HALF
    return torch.stack((yaw, pitch), dim=-1)


def gimbal_joint_vel(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Gimbal joint velocities (rad/s), ``[N, 2]``."""
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jv = asset.data.joint_vel
    return torch.stack((jv[:, iy], jv[:, ip]), dim=-1)


def target_angles_norm(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Normalised desired target angles, ``[N, 2]``."""
    _ensure_buffers(env)
    return torch.stack(
        (env._gimbal_target_yaw / _YAW_HALF,
         (env._gimbal_target_pitch - _PITCH_MID) / _PITCH_HALF),
        dim=-1,
    )


def target_angle_error(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Normalised signed error to the target, ``[N, 2]`` ``(e_yaw, e_pitch)``."""
    _ensure_buffers(env)
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    e_yaw = angle_error(env._gimbal_target_yaw, jp[:, iy])
    e_pitch = angle_error(env._gimbal_target_pitch, jp[:, ip])
    return torch.stack((e_yaw / _YAW_HALF, e_pitch / _PITCH_HALF), dim=-1)


# ── Reward helpers ─────────────────────────────────────────────────────────


def _errors(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    _ensure_buffers(env)
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    e_yaw = angle_error(env._gimbal_target_yaw, jp[:, iy])
    e_pitch = angle_error(env._gimbal_target_pitch, jp[:, ip])
    return e_yaw, e_pitch


def align_reward(
    env: "ManagerBasedRlEnv",
    sigma_yaw: float = 0.16,
    sigma_pitch: float = 0.12,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian alignment: closer to target -> higher. ``[N]``."""
    e_yaw, e_pitch = _errors(env, asset_cfg)
    align = torch.exp(-(e_yaw ** 2) / (2 * sigma_yaw ** 2)) + torch.exp(
        -(e_pitch ** 2) / (2 * sigma_pitch ** 2)
    )
    return align


def precision_penalty(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Squared angle error (rad^2); weighted negative in the reward config."""
    e_yaw, e_pitch = _errors(env, asset_cfg)
    return e_yaw ** 2 + e_pitch ** 2


def center_bonus(
    env: "ManagerBasedRlEnv",
    threshold_rad: float = math.radians(2.5),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """1.0 when both axes are inside the centre threshold, else 0."""
    e_yaw, e_pitch = _errors(env, asset_cfg)
    inside = (e_yaw.abs() <= threshold_rad) & (e_pitch.abs() <= threshold_rad)
    return inside.to(torch.float32)


def limit_penalty(
    env: "ManagerBasedRlEnv",
    margin: float = 0.03,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """1.0 per joint within ``margin`` rad of the control boundary."""
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    yaw_lo = (YAW_CTRL[0] + margin - jp[:, iy]).clamp(min=0.0).gt(0.0)
    yaw_hi = (jp[:, iy] - (YAW_CTRL[1] - margin)).clamp(min=0.0).gt(0.0)
    p_lo = (PITCH_CTRL[0] + margin - jp[:, ip]).clamp(min=0.0).gt(0.0)
    p_hi = (jp[:, ip] - (PITCH_CTRL[1] - margin)).clamp(min=0.0).gt(0.0)
    return (yaw_lo | yaw_hi | p_lo | p_hi).to(torch.float32)


# ── Terminations ───────────────────────────────────────────────────────────


def success_reached(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Termination: both axes inside SUCCESS_ANGLE_RAD for SUCCESS_HOLD_STEPS."""
    e_yaw, e_pitch = _errors(env, asset_cfg)
    inside = (e_yaw.abs() <= SUCCESS_ANGLE_RAD) & (e_pitch.abs() <= SUCCESS_ANGLE_RAD)
    env._gimbal_hold_steps = torch.where(
        inside, env._gimbal_hold_steps + 1, torch.zeros_like(env._gimbal_hold_steps)
    )
    env._gimbal_success = env._gimbal_hold_steps >= SUCCESS_HOLD_STEPS
    return env._gimbal_success.clone()


def success_bonus(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """One-shot 1.0 on the step the success criterion is first met."""
    _ensure_buffers(env)
    return env._gimbal_success.to(torch.float32)


def time_penalty(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Constant 1.0 per step (weighted negative -> finishing early helps)."""
    return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
