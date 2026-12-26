"""Stage C: moving-target gimbal tracking reset / trajectory / obs / rewards.

The target follows a per-env sinusoidal trajectory (yaw ±55~65°, pitch
-15~+25°) over the episode.  The gimbal must keep the head ray on the moving
target.  Low-dim terms mirror Stage A; the camera RGB observation is built in
the env config via the shared vision sensor/DR helpers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ...common.constants import (
    GIMBAL_YAW_CONTROL_RAD,
)
from ...common.mdp.gimbal import (
    PITCH_CTRL,
    YAW_CTRL,
    angle_error,
    target_position,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

#: Trajectory envelopes (deg).
YAW_AMP_DEG: tuple[float, float] = (55.0, 65.0)
YAW_FREQ_HZ: tuple[float, float] = (0.15, 0.35)
#: Target height reference: the gimbal pitch pivot (gimbal_pitch_link origin,
#: z=0.215 m in both the v2 and v3 S1 MJCF).  The ball is placed along the
#: head ray from this pivot so that a gimbal pointing at (yaw, pitch) has its
#: axis exactly through the ball centre.  NOTE: the old value 0.08 placed the
#: ball at z = 0.08 - dist*sin(pitch) -> ~ -0.08..-0.12 m (UNDER the floor),
#: so the orange ball was invisible to the on-board camera for pitch > ~1 deg.
TARGET_BASE_Z: float = 0.215
#: Pitch envelope: with the camera only 0.215 m above the floor and the ball
#: 1.5-2.2 m away, any target pitch above ~+3 deg would push the 9 cm ball
#: into the floor (z = 0.215 - 2.2*sin(3 deg) = 0.10 -> bottom touches z=0).
#: So the sweep is [-15, +3] deg around a mid of -6 deg (still covers the
#: gimbal's pitch motion; the gimbal control range is [-20, +35]).
PITCH_MID_DEG: float = -6.0
PITCH_AMP_DEG: tuple[float, float] = (9.0, 11.0)
PITCH_FREQ_HZ: tuple[float, float] = (0.10, 0.25)
PITCH_LO_DEG: float = -15.0
PITCH_HI_DEG: float = 0.0
DISTANCE_RANGE: tuple[float, float] = (1.5, 2.2)

#: Random trajectories now start with the target close to the optical axis
#: ("tracking already locked") because a camera-only / proprio student cannot
#: observe where a target that starts outside the ~56 deg camera half-FOV went.
#: The episode still sweeps the full +-amp envelope (phase advances normally).
YAW_START_DEG: float = 15.0
PITCH_START_DEG: float = 6.0

#: In-view gates (deg): target bearing inside the on-board camera FOV half-angle.
INVIEW_YAW_DEG: float = 40.0
INVIEW_PITCH_DEG: float = 25.0

#: Success / tracking thresholds.
ALIGN_YAW_RAD: float = math.radians(3.0)
ALIGN_PITCH_RAD: float = math.radians(3.0)

#: Normalisation halves.
_YAW_HALF = GIMBAL_YAW_CONTROL_RAD
_PITCH_MID = 0.5 * (PITCH_CTRL[0] + PITCH_CTRL[1])
_PITCH_HALF = 0.5 * (PITCH_CTRL[1] - PITCH_CTRL[0])

TARGET_JOINTS: tuple[str, str, str] = (
    "gimbal_target_tx",
    "gimbal_target_ty",
    "gimbal_target_tz",
)


def _gimbal_indices(asset) -> tuple[int, int]:
    names = asset.joint_names
    return names.index("gimbal_yaw"), names.index("gimbal_pitch")


def _ensure_buffers(env: "ManagerBasedRlEnv") -> None:
    if hasattr(env, "_track_target_yaw"):
        return
    n = env.num_envs
    dev = env.device
    env._track_target_yaw = torch.zeros(n, device=dev)
    env._track_target_pitch = torch.zeros(n, device=dev)
    env._track_target_dist = torch.zeros(n, device=dev)
    env._track_target_pos = torch.zeros(n, 3, device=dev)
    env._track_t = torch.zeros(n, device=dev)
    env._track_amp_yaw = torch.zeros(n, device=dev)
    env._track_amp_pitch = torch.zeros(n, device=dev)
    env._track_freq_yaw = torch.zeros(n, device=dev)
    env._track_freq_pitch = torch.zeros(n, device=dev)
    env._track_phase_yaw = torch.zeros(n, device=dev)
    env._track_phase_pitch = torch.zeros(n, device=dev)
    env._track_inview_steps = torch.zeros(n, dtype=torch.long, device=dev)
    env._track_total_steps = torch.zeros(n, dtype=torch.long, device=dev)
    env._track_success = torch.zeros(n, dtype=torch.bool, device=dev)

    qadr, vadr = [], []
    for name in TARGET_JOINTS:
        import mujoco

        jid = mujoco.mj_name2id(
            env.sim.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if jid < 0:
            raise RuntimeError(f"[gimbal_track] target joint {name!r} not found")
        qadr.append(int(env.sim.mj_model.jnt_qposadr[jid]))
        vadr.append(int(env.sim.mj_model.jnt_dofadr[jid]))
    env._track_qadr = torch.tensor(qadr, device=dev, dtype=torch.long)
    env._track_vadr = torch.tensor(vadr, device=dev, dtype=torch.long)

    # Gimbal pitch pivot in the robot frame (sum of the static body offsets up
    # the kinematic chain: world -> robot -> base_link -> gimbal_yaw_link ->
    # gimbal_pitch_link).  v2/v3: (0.02, 0, 0.215); v4 CAD: (-0.0281, 0, 0.1929).
    # The ball is placed along the head ray from this pivot so a gimbal that
    # points at (yaw, pitch) has its axis exactly through the ball centre.
    m = env.sim.mj_model
    bid = None
    for i in range(int(m.nbody)):
        if str(m.body(i).name).endswith("gimbal_pitch_link"):
            bid = int(i)
            break
    if bid is not None:
        pivot = torch.zeros(3, dtype=torch.float64)
        b = bid
        while b > 0:
            pivot = pivot + torch.as_tensor(m.body_pos[b], dtype=torch.float64)
            b = int(m.body_parentid[b])
        env._track_pivot = pivot.to(device=dev, dtype=torch.float32)
    else:  # pragma: no cover - fallback for unexpected models
        env._track_pivot = torch.tensor([0.02, 0.0, TARGET_BASE_Z], device=dev)


def _write_target_qpos(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> None:
    # NOTE (vision frame fix): the S1 v4 base is a mocap body that stays at the
    # world origin in *every* env of the batched sim (mocap_pos == 0 for all
    # envs), and the on-board camera renders from that robot pose.  The target
    # used to be written at env_origins + pos, which shifted the rendered ball
    # by the env grid offset (up to 26 deg sideways for 4 envs, 40+ deg for 32
    # envs) while the tracked target angle stayed in the robot frame -> the
    # camera image and the bearing label disagreed, so no vision student could
    # learn to point the gimbal.  Write the target in the robot frame instead
    # (target geoms are contype=0/conaffinity=0, so overlapping env copies do
    # not interact physically).
    qpos = env.sim.data.qpos
    pos = env._track_target_pos[env_ids]
    qpos[env_ids, env._track_qadr[0]] = pos[:, 0]
    qpos[env_ids, env._track_qadr[1]] = pos[:, 1]
    qpos[env_ids, env._track_qadr[2]] = pos[:, 2]
    for k in range(3):
        env.sim.data.qvel[env_ids, env._track_vadr[k]] = 0.0


def reset_track_targets(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    play: bool = False,
    play_random: bool = False,
) -> None:
    """Sample a fresh moving-target trajectory per env on reset."""
    _ensure_buffers(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    env_ids = env_ids.to(dtype=torch.long, device=env.device)
    n = env_ids.numel()
    dev = env.device

    if play and not play_random:
        env._track_target_yaw[env_ids] = math.radians(20.0)
        env._track_target_pitch[env_ids] = math.radians(PITCH_MID_DEG)
        env._track_target_dist[env_ids] = 1.8
        env._track_amp_yaw[env_ids] = math.radians(20.0)
        env._track_amp_pitch[env_ids] = math.radians(8.0)
        env._track_freq_yaw[env_ids] = 0.2
        env._track_freq_pitch[env_ids] = 0.15
        env._track_phase_yaw[env_ids] = 0.0
        env._track_phase_pitch[env_ids] = 0.0
    else:
        ay = (torch.rand(n, device=dev) * (YAW_AMP_DEG[1] - YAW_AMP_DEG[0]) + YAW_AMP_DEG[0])
        ap = (torch.rand(n, device=dev) * (PITCH_AMP_DEG[1] - PITCH_AMP_DEG[0]) + PITCH_AMP_DEG[0])
        fy = (torch.rand(n, device=dev) * (YAW_FREQ_HZ[1] - YAW_FREQ_HZ[0]) + YAW_FREQ_HZ[0])
        fp = (torch.rand(n, device=dev) * (PITCH_FREQ_HZ[1] - PITCH_FREQ_HZ[0]) + PITCH_FREQ_HZ[0])
        # Initial target bearing: within +-YAW_START_DEG / PITCH_MID+-PITCH_START_DEG
        # (inside the camera FOV at the reset gimbal pose).  The phase is then
        # advanced/retarded so the sinusoid sweeps the full amplitude range.
        start_yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.radians(YAW_START_DEG)
        start_pitch = math.radians(PITCH_MID_DEG) + (
            torch.rand(n, device=dev) * 2.0 - 1.0
        ) * math.radians(PITCH_START_DEG)
        ay_rad, ap_rad = ay.deg2rad(), ap.deg2rad()
        s_y = torch.asin((start_yaw / ay_rad).clamp(-0.95, 0.95))
        s_p = torch.asin(((start_pitch - math.radians(PITCH_MID_DEG)) / ap_rad).clamp(-0.95, 0.95))
        py = torch.where(torch.rand(n, device=dev) < 0.5, s_y, math.pi - s_y)
        pp = torch.where(torch.rand(n, device=dev) < 0.5, s_p, math.pi - s_p)
        dist = (torch.rand(n, device=dev) * (DISTANCE_RANGE[1] - DISTANCE_RANGE[0]) + DISTANCE_RANGE[0])
        env._track_amp_yaw[env_ids] = ay_rad
        env._track_amp_pitch[env_ids] = ap_rad
        env._track_freq_yaw[env_ids] = fy
        env._track_freq_pitch[env_ids] = fp
        env._track_phase_yaw[env_ids] = py
        env._track_phase_pitch[env_ids] = pp
        env._track_target_dist[env_ids] = dist

    env._track_t[env_ids] = 0.0
    env._track_inview_steps[env_ids] = 0
    env._track_total_steps[env_ids] = 0
    env._track_success[env_ids] = False
    _advance_track(env, env_ids)


def _advance_track(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> None:
    yaw = env._track_amp_yaw[env_ids] * torch.sin(
        2.0 * math.pi * env._track_freq_yaw[env_ids] * env._track_t[env_ids]
        + env._track_phase_yaw[env_ids]
    )
    pitch = math.radians(PITCH_MID_DEG) + env._track_amp_pitch[env_ids] * torch.sin(
        2.0 * math.pi * env._track_freq_pitch[env_ids] * env._track_t[env_ids]
        + env._track_phase_pitch[env_ids]
    )
    pitch = pitch.clamp(math.radians(PITCH_LO_DEG), math.radians(PITCH_HI_DEG))
    env._track_target_yaw[env_ids] = yaw
    env._track_target_pitch[env_ids] = pitch
    pos = target_position(
        yaw, pitch, env._track_target_dist[env_ids], base_z=env._track_pivot[2]
    )
    pos = pos.clone()
    pos[:, 0] = pos[:, 0] + env._track_pivot[0]
    pos[:, 1] = pos[:, 1] + env._track_pivot[1]
    env._track_target_pos[env_ids] = pos
    _write_target_qpos(env, env_ids)


def step_track_targets(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None = None) -> None:
    """Advance the moving target one control step (event mode='step')."""
    _ensure_buffers(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    env._track_t[env_ids] += float(env.step_dt)
    _advance_track(env, env_ids)


# ── Observations ──────────────────────────────────────────────────────────


def gimbal_joint_pos_norm(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    return torch.stack(
        (jp[:, iy] / _YAW_HALF, (jp[:, ip] - _PITCH_MID) / _PITCH_HALF), dim=-1
    )


def gimbal_joint_vel(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jv = asset.data.joint_vel
    return torch.stack((jv[:, iy], jv[:, ip]), dim=-1)


#: Velocity normalisation for the student proprio: peak target yaw rate is
#: ~2.4 rad/s (amplitude ~60 deg, period ~2.6 s) so 2.5 rad/s maps the sweep
#: to roughly [-1, 1].  Real S1 encoders report gimbal rate, so this stays
#: deployable (no privileged information).
_VEL_NORM = 2.5


def gimbal_joint_vel_norm(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Normalised gimbal joint velocities ``[N, 2]`` in roughly [-1, 1]."""
    return gimbal_joint_vel(env, asset_cfg) / _VEL_NORM


def target_angles_norm(env: "ManagerBasedRlEnv") -> torch.Tensor:
    _ensure_buffers(env)
    return torch.stack(
        (env._track_target_yaw / _YAW_HALF,
         (env._track_target_pitch - _PITCH_MID) / _PITCH_HALF),
        dim=-1,
    )


def target_angle_error(env: "ManagerBasedRlEnv") -> torch.Tensor:
    _ensure_buffers(env)
    asset = env.scene[_DEFAULT_ASSET_CFG.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    e_yaw = angle_error(env._track_target_yaw, jp[:, iy])
    e_pitch = angle_error(env._track_target_pitch, jp[:, ip])
    return torch.stack((e_yaw / _YAW_HALF, e_pitch / _PITCH_HALF), dim=-1)


# ── Reward helpers ─────────────────────────────────────────────────────────


def _errors(env: "ManagerBasedRlEnv") -> tuple[torch.Tensor, torch.Tensor]:
    _ensure_buffers(env)
    asset = env.scene[_DEFAULT_ASSET_CFG.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    return (
        angle_error(env._track_target_yaw, jp[:, iy]),
        angle_error(env._track_target_pitch, jp[:, ip]),
    )


def align_reward(env: "ManagerBasedRlEnv", sigma_yaw: float = 0.08, sigma_pitch: float = 0.06) -> torch.Tensor:
    e_yaw, e_pitch = _errors(env)
    return torch.exp(-(e_yaw ** 2) / (2 * sigma_yaw ** 2)) + torch.exp(
        -(e_pitch ** 2) / (2 * sigma_pitch ** 2)
    )


def center_bonus(env: "ManagerBasedRlEnv", threshold_rad: float = math.radians(3.0)) -> torch.Tensor:
    e_yaw, e_pitch = _errors(env)
    return ((e_yaw.abs() <= threshold_rad) & (e_pitch.abs() <= threshold_rad)).to(torch.float32)


def precision_penalty(env: "ManagerBasedRlEnv") -> torch.Tensor:
    e_yaw, e_pitch = _errors(env)
    return e_yaw ** 2 + e_pitch ** 2


def limit_penalty(env: "ManagerBasedRlEnv", margin: float = 0.03) -> torch.Tensor:
    asset = env.scene[_DEFAULT_ASSET_CFG.name]
    iy, ip = _gimbal_indices(asset)
    jp = asset.data.joint_pos
    y_lo = (YAW_CTRL[0] + margin - jp[:, iy]).clamp(min=0.0).gt(0.0)
    y_hi = (jp[:, iy] - (YAW_CTRL[1] - margin)).clamp(min=0.0).gt(0.0)
    p_lo = (PITCH_CTRL[0] + margin - jp[:, ip]).clamp(min=0.0).gt(0.0)
    p_hi = (jp[:, ip] - (PITCH_CTRL[1] - margin)).clamp(min=0.0).gt(0.0)
    return (y_lo | y_hi | p_lo | p_hi).to(torch.float32)


def time_penalty(env: "ManagerBasedRlEnv") -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)


# ── Metrics ────────────────────────────────────────────────────────────────


def in_view(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """1.0 when the target bearing is inside the on-board FOV half-angle gates."""
    e_yaw, e_pitch = _errors(env)
    inside = (e_yaw.abs() <= math.radians(INVIEW_YAW_DEG)) & (
        e_pitch.abs() <= math.radians(INVIEW_PITCH_DEG)
    )
    return inside.to(torch.float32)

