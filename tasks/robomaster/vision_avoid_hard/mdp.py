"""Stage-B hard obstacle-avoidance MDP terms (``robomaster.vision_avoid_hard``).

Self-contained adaptation of the Batch-4a v2.6 slalom MDP for the longer,
seven-obstacle hard course.  The common 4a/4b modules are reused read-only; this
package keeps its own buffers, layout sampler, observations, rewards and
terminations so the harder course does not mutate the shared 4a contract.

Honest ramp note
----------------
The S1 XML is a planar slide/yaw model with **no vertical or pitch DOF**, so a
real 3D climb / slope is physically impossible here.  The two ramp bands are
visual floor strips (see :mod:`scene`), and their "uphill" effect is an
equivalent longitudinal drag: a smooth x-based forward-speed attenuation factor
applied to the chassis forward command in :class:`RampDragAction`.  The task
stays planar and solvable; the export README states this plainly.

Perception
----------
Teacher low-dim actor observation (33-d): IMU yaw rate (3) + 7 obstacle
relative positions & radii in body frame (21) + goal direction & distance (3) +
corridor state (3) + previous action (3).  Critic adds body linear velocity (3)
= 36-d.  The vision student consumes the on-board camera RGB in the env config.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ..common.actions import BodyFrameVelocityAction, BodyFrameVelocityActionCfg
from ..common.mdp.observations import _chassis_joint_indices
from .constants import (
    HARD_CANONICAL_SIDE_SIGNS,
    HARD_CORRIDOR_HALF_WIDTH_M,
    HARD_COURSE_JOINT_NAMES,
    HARD_GOAL_X_M,
    HARD_OBSTACLE_COUNT,
    HARD_OBSTACLE_RADII,
    HARD_ROBOT_RADIUS_M,
    HARD_RAMP_BANDS,
    HARD_RAMP_TAPER_M,
    HARD_SIDE_OFFSET_RANGE,
    HARD_X_JITTER_M,
    HARD_X_STATIONS,
    canonical_xy,
    obstacle_joint_names,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

_K = HARD_OBSTACLE_COUNT

# Observation normalisation constants (raw -> roughly [-1, 1]).
OBSTACLE_OBS_XY_RANGE: float = 5.0
OBSTACLE_RADIUS_SCALE: float = 0.3

LANE_DEV_SCALE_M: float = 0.25
LANE_PENALTY_MAX: float = 4.0

#: Feasibility: minimum centre passage between adjacent robot-expanded discs (m).
_MIN_ADJACENT_PASSAGE_M: float = 0.18
#: Feasibility: free-lane centre must sit at least this far from the centre line.
_MIN_LANE_CLEAR_M: float = 0.12


# ── Layout sampling with feasibility check ─────────────────────────────────


def _sample_raw(
    num: int, device: torch.device | str, difficulty: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw layouts ``[num, K, 2]`` plus per-env sign flip, before feasibility."""
    stations = torch.tensor(HARD_X_STATIONS, dtype=torch.float32, device=device)
    base_signs = torch.tensor(HARD_CANONICAL_SIDE_SIGNS, dtype=torch.float32, device=device)
    flip = torch.where(
        torch.rand(num, device=device) < 0.5,
        torch.full((num,), -1.0, device=device),
        torch.full((num,), 1.0, device=device),
    )
    env_signs = base_signs[None, :] * flip[:, None]

    # Curriculum: early/easy envs see narrower jitter and a tighter offset band.
    jitter = HARD_X_JITTER_M * (0.55 + 0.45 * difficulty)
    lo = HARD_SIDE_OFFSET_RANGE[0] + (1.0 - difficulty) * 0.03
    hi = HARD_SIDE_OFFSET_RANGE[1]
    x = stations[None, :] + (torch.rand(num, _K, device=device) * 2.0 - 1.0) * jitter
    offsets = lo + torch.rand(num, _K, device=device) * (hi - lo)
    y = env_signs * offsets
    return torch.stack((x, y), dim=-1), env_signs


def _feasible(xy: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """Bool ``[num]``: layout keeps a slalom passage between adjacent obstacles."""
    n = xy.shape[0]
    x = xy[:, :, 0]
    y = xy[:, :, 1]
    r = radii[None, :].expand(n, _K)
    R = HARD_ROBOT_RADIUS_M

    ok = torch.ones(n, dtype=torch.bool, device=xy.device)
    # Adjacent obstacles: robot-expanded discs must not overlap beyond a margin.
    dx = x[:, 1:] - x[:, :-1]
    dy = y[:, 1:] - y[:, :-1]
    centre = torch.sqrt(dx * dx + dy * dy + 1e-12)
    expanded = (R + r[:, :-1]) + (R + r[:, 1:])
    ok &= ((centre - expanded) >= _MIN_ADJACENT_PASSAGE_M).all(dim=1)

    # Free lane on the opposite side must be wide enough for the robot disc.
    off = y.abs()
    free_lane = HARD_CORRIDOR_HALF_WIDTH_M - off - r
    ok &= (free_lane >= _MIN_LANE_CLEAR_M).all(dim=1)
    return ok


def sample_hard_layouts(
    num: int,
    device: torch.device | str,
    difficulty: float = 1.0,
    max_tries: int = 12,
) -> torch.Tensor:
    """Sample feasible ``num`` layouts, shape ``[num, K, 2]``.

    Rejects layouts whose expanded obstacle discs overlap or whose free lane is
    too narrow; after ``max_tries`` the survivors are filled from a narrow,
    conservative fallback layout rather than an unsolvable one.
    """
    radii = torch.tensor(HARD_OBSTACLE_RADII, device=device, dtype=torch.float32)
    xy, _ = _sample_raw(num, device, difficulty)
    keep = _feasible(xy, radii)
    if bool(keep.all()):
        return xy

    for _ in range(max_tries - 1):
        missing = (~keep).nonzero(as_tuple=False).flatten()
        if missing.numel() == 0:
            break
        fresh, _ = _sample_raw(int(missing.numel()), device, difficulty)
        fresh_ok = _feasible(fresh, radii)
        xy[missing[fresh_ok]] = fresh[fresh_ok]
        keep[missing[fresh_ok]] = True
        if bool(keep.all()):
            break

    # Fallback: narrow-offset, canonical-side layout that is geometrically safe.
    if not bool(keep.all()):
        fallback = torch.tensor(
            canonical_xy(), device=device, dtype=torch.float32
        ).unsqueeze(0).expand(num, _K, 2).clone()
        xy[~keep] = fallback[~keep]
    return xy


# ── Buffers / qpos addresses ──────────────────────────────────────────────


def _geom_id(env: ManagerBasedRlEnv, name: str) -> int:
    mj_model = env.sim.mj_model
    gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        raise RuntimeError(f"[avoid-hard] geom {name!r} not found in the compiled model")
    return int(gid)


def ensure_hard_buffers(env: ManagerBasedRlEnv) -> None:
    if hasattr(env, "_hard_obstacles"):
        return
    device = env.device
    num_envs = env.num_envs
    env._hard_obstacles = torch.zeros(
        (num_envs, _K, 2), device=device, dtype=torch.float32
    )
    env._hard_obstacle_radii = torch.tensor(
        HARD_OBSTACLE_RADII, device=device, dtype=torch.float32
    )
    env._hard_gate_passed = torch.zeros(
        (num_envs, _K), device=device, dtype=torch.bool
    )
    env._hard_episode_count = torch.zeros(num_envs, device=device, dtype=torch.long)
    env._hard_difficulty = torch.zeros(num_envs, device=device, dtype=torch.float32)

    def _joint_adrs(name: str) -> tuple[int, int]:
        jid = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise RuntimeError(f"[avoid-hard] joint {name!r} not found in the compiled model")
        return (
            int(env.sim.mj_model.jnt_qposadr[jid]),
            int(env.sim.mj_model.jnt_dofadr[jid]),
        )

    course = [_joint_adrs(n) for n in HARD_COURSE_JOINT_NAMES]
    env._hard_course_qadr = torch.tensor(
        [c[0] for c in course], device=device, dtype=torch.long
    )
    env._hard_course_vadr = torch.tensor(
        [c[1] for c in course], device=device, dtype=torch.long
    )
    obs = [
        _joint_adrs(n)
        for i in range(_K)
        for n in obstacle_joint_names(i)
    ]
    env._hard_obs_qadr = torch.tensor(
        [o[0] for o in obs], device=device, dtype=torch.long
    ).reshape(_K, 2)
    env._hard_obs_vadr = torch.tensor(
        [o[1] for o in obs], device=device, dtype=torch.long
    ).reshape(_K, 2)


# ── Reset events ───────────────────────────────────────────────────────────


def reset_hard_robot_spawn(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    yaw_range: tuple[float, float],
) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    env_ids = env_ids.to(dtype=torch.long, device=env.device)
    asset: Entity = env.scene["robot"]
    origins = env.scene.env_origins[env_ids]
    ix, iy, iyaw = _chassis_joint_indices(asset)
    jp = asset.data.joint_pos[env_ids].clone()
    jv = torch.zeros_like(jp)
    n = env_ids.numel()
    jp[:, ix] = origins[:, 0] + (
        torch.rand(n, device=env.device) * (x_range[1] - x_range[0]) + x_range[0]
    )
    jp[:, iy] = origins[:, 1] + (
        torch.rand(n, device=env.device) * (y_range[1] - y_range[0]) + y_range[0]
    )
    jp[:, iyaw] = (
        torch.rand(n, device=env.device) * (yaw_range[1] - yaw_range[0])
        + yaw_range[0]
    )
    asset.write_joint_state_to_sim(jp, jv, env_ids=env_ids)


def reset_hard_obstacles(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    play: bool = False,
    play_random: bool = False,
) -> None:
    ensure_hard_buffers(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    env_ids = env_ids.to(dtype=torch.long, device=env.device)
    n = int(env_ids.numel())

    # Per-env curriculum: difficulty rises with completed episodes (easy -> hard),
    # capped at 1.0.  Play/eval uses full difficulty.
    if play:
        difficulty = torch.ones(n, device=env.device)
    else:
        env._hard_episode_count[env_ids] += 1
        difficulty = (env._hard_episode_count[env_ids].float() / 150.0).clamp(0.15, 1.0)
    env._hard_difficulty[env_ids] = difficulty

    if play and not play_random:
        canonical = torch.tensor(
            canonical_xy(), device=env.device, dtype=torch.float32
        )
        xy = canonical.unsqueeze(0).expand(n, _K, 2).clone()
    else:
        # Sample per-env with that env's own difficulty.  Group by difficulty is
        # overkill; draw a batch at mean difficulty then keep feasibility.
        mean_d = float(difficulty.mean().item())
        xy = sample_hard_layouts(n, env.device, difficulty=mean_d)

    env._hard_obstacles[env_ids] = xy
    env._hard_gate_passed[env_ids] = False

    origins = env.scene.env_origins[env_ids]
    qpos = env.sim.data.qpos
    qvel = env.sim.data.qvel
    for j in range(2):
        qpos[env_ids, int(env._hard_course_qadr[j])] = origins[:, j]
        qvel[env_ids, int(env._hard_course_vadr[j])] = 0.0
    for k in range(_K):
        qpos[env_ids, int(env._hard_obs_qadr[k, 0])] = origins[:, 0] + xy[:, k, 0]
        qpos[env_ids, int(env._hard_obs_qadr[k, 1])] = origins[:, 1] + xy[:, k, 1]
        qvel[env_ids, int(env._hard_obs_vadr[k, 0])] = 0.0
        qvel[env_ids, int(env._hard_obs_vadr[k, 1])] = 0.0


# ── State helpers ───────────────────────────────────────────────────────


def _robot_state(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    asset: Entity = env.scene[asset_cfg.name]
    ix, iy, iyaw = _chassis_joint_indices(asset)
    jp = asset.data.joint_pos
    origins = env.scene.env_origins
    return (
        jp[:, ix] - origins[:, 0],
        jp[:, iy] - origins[:, 1],
        jp[:, iyaw],
    )


def _obstacle_buffers(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    ensure_hard_buffers(env)
    return env._hard_obstacles, env._hard_obstacle_radii


def obstacle_clearances(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    robot_radius: float = HARD_ROBOT_RADIUS_M,
) -> torch.Tensor:
    x, y, _ = _robot_state(env, asset_cfg)
    obs_xy, radii = _obstacle_buffers(env)
    dx = obs_xy[:, :, 0] - x[:, None]
    dy = obs_xy[:, :, 1] - y[:, None]
    centre_dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
    return centre_dist - robot_radius - radii[None, :]


def min_obstacle_clearance(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    robot_radius: float = HARD_ROBOT_RADIUS_M,
) -> torch.Tensor:
    return obstacle_clearances(env, asset_cfg, robot_radius).min(dim=1).values


# ── Observations ──────────────────────────────────────────────────────────


def hard_obstacle_rel_b(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Obstacle perception in the body frame, shape ``[N, 3K]``."""
    x, y, yaw = _robot_state(env, asset_cfg)
    obs_xy, radii = _obstacle_buffers(env)
    dx = obs_xy[:, :, 0] - x[:, None]
    dy = obs_xy[:, :, 1] - y[:, None]
    cos_y = torch.cos(yaw)[:, None]
    sin_y = torch.sin(yaw)[:, None]
    bx = cos_y * dx + sin_y * dy
    by = -sin_y * dx + cos_y * dy
    bx = (bx / OBSTACLE_OBS_XY_RANGE).clamp(-1.0, 1.0)
    by = (by / OBSTACLE_OBS_XY_RANGE).clamp(-1.0, 1.0)
    r = (radii[None, :] / OBSTACLE_RADIUS_SCALE).clamp(0.0, 1.0).expand(
        env.num_envs, _K
    )
    return torch.stack((bx, by, r), dim=-1).reshape(env.num_envs, 3 * _K)


def hard_goal_rel_b(
    env: ManagerBasedRlEnv,
    goal_x: float = HARD_GOAL_X_M,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    x, y, yaw = _robot_state(env, asset_cfg)
    gx = goal_x - x
    gy = -y
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)
    gbx = cos_y * gx + sin_y * gy
    gby = -sin_y * gx + cos_y * gy
    dist = torch.sqrt(gx * gx + gy * gy + 1e-12)
    return torch.stack((gbx / dist, gby / dist, dist / goal_x), dim=-1)


def hard_corridor_rel(
    env: ManagerBasedRlEnv,
    half_width: float = HARD_CORRIDOR_HALF_WIDTH_M,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    _, y, yaw = _robot_state(env, asset_cfg)
    y_norm = (y / half_width).clamp(-1.5, 1.5)
    return torch.stack((y_norm, torch.sin(yaw), torch.cos(yaw)), dim=-1)


# ── Rewards / terminations ────────────────────────────────────────────────


def hard_progress_reward(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    ix, _, _ = _chassis_joint_indices(asset)
    return asset.data.joint_vel[:, ix]


def hard_time_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)


def hard_clearance_penalty(
    env: ManagerBasedRlEnv,
    margin: float = 0.12,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    robot_radius: float = HARD_ROBOT_RADIUS_M,
) -> torch.Tensor:
    clear = obstacle_clearances(env, asset_cfg, robot_radius)
    excess = (margin - clear).clamp(min=0.0, max=margin) / margin
    return (excess * excess).sum(dim=1)


def hard_lane_guidance_penalty(
    env: ManagerBasedRlEnv,
    half_width: float = HARD_CORRIDOR_HALF_WIDTH_M,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    robot_radius: float = HARD_ROBOT_RADIUS_M,
    dev_scale: float = LANE_DEV_SCALE_M,
    max_penalty: float = LANE_PENALTY_MAX,
) -> torch.Tensor:
    x, y, _ = _robot_state(env, asset_cfg)
    obs_xy, radii = _obstacle_buffers(env)
    obs_x = obs_xy[:, :, 0]
    obs_y = obs_xy[:, :, 1]
    off = obs_y.abs()
    u_min = (radii[None, :] + robot_radius - off).clamp(min=0.0)
    u_lane = 0.5 * (u_min + half_width)
    side = torch.where(obs_y >= 0.0, torch.ones_like(obs_y), -torch.ones_like(obs_y))
    y_lanes = -side * u_lane

    rows = torch.arange(env.num_envs, device=env.device)
    cnt = (obs_x <= x[:, None]).sum(dim=1)
    has_next = cnt < _K
    idx_r = cnt.clamp(max=_K - 1)
    idx_l = (cnt - 1).clamp(min=0)
    xl = obs_x[rows, idx_l]
    yl = y_lanes[rows, idx_l]
    xr = obs_x[rows, idx_r]
    yr = y_lanes[rows, idx_r]
    frac = ((x - xl) / (xr - xl).clamp(min=1e-3)).clamp(0.0, 1.0)
    y_interp = yl + frac * (yr - yl)
    y_last = y_lanes[rows, _K - 1]
    y_ref = torch.where(has_next, y_interp, y_last)
    dev = (y - y_ref) / dev_scale
    return (dev * dev).clamp(max=max_penalty)


def hard_gate_bonus(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    robot_radius: float = HARD_ROBOT_RADIUS_M,
) -> torch.Tensor:
    ensure_hard_buffers(env)
    x, _, _ = _robot_state(env, asset_cfg)
    obs_xy, radii = _obstacle_buffers(env)
    passed_now = x[:, None] > (
        obs_xy[:, :, 0] + radii[None, :] + robot_radius
    )
    newly = passed_now & ~env._hard_gate_passed
    env._hard_gate_passed |= passed_now
    return newly.to(torch.float32).sum(dim=1)


def hard_collision(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    robot_radius: float = HARD_ROBOT_RADIUS_M,
) -> torch.Tensor:
    return min_obstacle_clearance(env, asset_cfg, robot_radius) <= 0.0


def hard_collision_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    robot_radius: float = HARD_ROBOT_RADIUS_M,
) -> torch.Tensor:
    return hard_collision(env, asset_cfg, robot_radius).to(torch.float32)


def hard_out_of_bounds(
    env: ManagerBasedRlEnv,
    half_width: float = HARD_CORRIDOR_HALF_WIDTH_M,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    _, y, _ = _robot_state(env, asset_cfg)
    return y.abs() > half_width


def hard_out_of_bounds_penalty(
    env: ManagerBasedRlEnv,
    half_width: float = HARD_CORRIDOR_HALF_WIDTH_M,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    return hard_out_of_bounds(env, half_width, asset_cfg).to(torch.float32)


def hard_goal_reached(
    env: ManagerBasedRlEnv,
    goal_x: float = HARD_GOAL_X_M,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    x, _, _ = _robot_state(env, asset_cfg)
    return x >= goal_x


def hard_goal_bonus(
    env: ManagerBasedRlEnv,
    goal_x: float = HARD_GOAL_X_M,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    return hard_goal_reached(env, goal_x, asset_cfg).to(torch.float32)


# ── Equivalent ramp drag action ────────────────────────────────────────────


def ramp_drag_factor(x: torch.Tensor) -> torch.Tensor:
    """Smooth x-based forward-speed attenuation factor in the ramp bands.

    Outside the bands factor = 1.0; inside a band it tapers cosine-style to the
    band's minimum drag factor at the centre.  This is the planar-model stand-in
    for uphill longitudinal resistance (no z / pitch DOF exists in this XML).
    """
    factor = torch.ones_like(x)
    for xa, xb, min_drag in HARD_RAMP_BANDS:
        tc = HARD_RAMP_TAPER_M
        # Weight 0 outside [xa-tc, xb+tc], ramp up to 1 inside [xa+tc, xb-tc].
        left = (x - (xa - tc)) / (2 * tc)
        right = ((xb + tc) - x) / (2 * tc)
        w = torch.clamp(torch.minimum(left, right), 0.0, 1.0)
        w = 0.5 - 0.5 * torch.cos(math.pi * w)  # cosine taper
        factor = factor - (1.0 - min_drag) * w
    return factor.clamp(min=0.6, max=1.0)


class RampDragActionCfg(BodyFrameVelocityActionCfg):
    """Action cfg: body-frame velocity command + equivalent ramp uphill drag."""

    def build(self, env: "ManagerBasedRlEnv") -> "RampDragAction":
        return RampDragAction(self, env)


class RampDragAction(BodyFrameVelocityAction):
    """Body-frame velocity action with x-based ramp longitudinal attenuation.

    The forward body command ``vbx`` is multiplied by :func:`ramp_drag_factor`
    evaluated at the chassis' current corridor-local x.  Lateral / yaw channels
    are untouched.  This emulates uphill drag on the planar model honestly: no
    vertical motion is faked.
    """

    cfg: RampDragActionCfg

    def apply_actions(self) -> None:
        if self._max_lag > 0:
            read_idx = (self._write_idx - self._env_lags) % self._buf_len
            env_idx = torch.arange(self.num_envs, device=self.device)
            cmd_b = self._cmd_buffer[env_idx, read_idx, :]
        else:
            cmd_b = self._lag_state

        cmd_b = self._apply_deadzone(cmd_b)

        # Equivalent ramp uphill drag on the forward command.
        asset = self._entity
        ix, _, _ = _chassis_joint_indices(asset)
        origins = self._env.scene.env_origins
        x_local = asset.data.joint_pos[:, ix] - origins[:, 0]
        drag = ramp_drag_factor(x_local)
        cmd_b = cmd_b.clone()
        cmd_b[:, 0] = cmd_b[:, 0] * drag

        yaw = asset.data.joint_pos[:, self._yaw_joint_id]
        cos_y = torch.cos(yaw)
        sin_y = torch.sin(yaw)

        vbx = cmd_b[:, 0]
        vby = cmd_b[:, 1]
        wz = cmd_b[:, 2]

        target_w = torch.empty_like(cmd_b)
        target_w[:, 0] = cos_y * vbx - sin_y * vby
        target_w[:, 1] = sin_y * vbx + cos_y * vby
        target_w[:, 2] = wz

        self._entity.set_joint_velocity_target(target_w, joint_ids=self._target_ids)


__all__ = [
    "HARD_OBSTACLE_COUNT",
    "RampDragAction",
    "RampDragActionCfg",
    "hard_clearance_penalty",
    "hard_collision",
    "hard_collision_penalty",
    "hard_corridor_rel",
    "hard_gate_bonus",
    "hard_goal_bonus",
    "hard_goal_reached",
    "hard_goal_rel_b",
    "hard_lane_guidance_penalty",
    "hard_obstacle_rel_b",
    "hard_out_of_bounds",
    "hard_out_of_bounds_penalty",
    "hard_progress_reward",
    "hard_time_penalty",
    "ensure_hard_buffers",
    "min_obstacle_clearance",
    "obstacle_clearances",
    "ramp_drag_factor",
    "reset_hard_obstacles",
    "reset_hard_robot_spawn",
    "sample_hard_layouts",
]
