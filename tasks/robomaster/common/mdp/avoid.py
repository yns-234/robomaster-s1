"""Obstacle-avoidance MDP terms for ``robomaster.avoid`` (Batch 4a-v2).

v2 turns the open scatter field into a **fenced slalom corridor** so the robot
cannot cheat by driving around the outside of all obstacles:

* corridor: robot centre must stay inside ``|y| <= AVOID_CORRIDOR_HALF_WIDTH_M``
  (0.62 m); visual rails sit at ``y = +/- 0.84 m`` (inner face = centre limit +
  robot radius), so leaving the corridor is an out-of-bounds termination;
* five obstacles on x stations ``0.95, 1.65, 2.35, 3.05, 3.65 m`` alternate
  between the left (+Y) and right (-Y) halves at ``|y| = 0.28 m``.  For every
  obstacle the gap between its outer edge and the rail is narrower than the
  robot diameter, so the only way forward is a zig-zag through the free half
  of the corridor;
* training resamples each obstacle's x jitter (+/-0.05 m), side offset
  (0.28-0.31 m) and the starting left/right pattern every episode;
* goal line at ``x >= 4.10 m``; episode limit 18 s in training;
* v2.6 shaping: ``avoid_lane_guidance_penalty`` measures the lateral deviation
  from a continuous piecewise-linear zig-zag racing line through every
  obstacle's free lane centre (no lane-switch cliff), so exploration does not
  collapse or stall at the first obstacle.

Perception is still *low-dimensional* (privileged obstacle relative positions +
radii, goal direction, corridor state) -- this is the 4a teacher, not camera
pixels and not yet deployable on a real S1.  Obstacles/rails are visual-only
geoms (``contype=0``); collision / clearance / boundary are analytic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ..scene_obstacles import (
    AVOID_CANONICAL_SIDE_SIGNS,
    AVOID_CORRIDOR_HALF_WIDTH_M,
    AVOID_COURSE_JOINT_NAMES,
    AVOID_GOAL_X_M,
    AVOID_OBSTACLE_COUNT,
    AVOID_OBSTACLE_RADII,
    AVOID_ROBOT_RADIUS_M,
    AVOID_SIDE_OFFSET_M,
    AVOID_X_STATIONS,
    avoid_canonical_xy,
    avoid_obstacle_joint_names,
)
from .observations import _chassis_joint_indices

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Per-episode slalom randomisation ranges (environment-local frame).
# v2.5: narrower jitter and a slightly wider side offset keep the minimum
# passage between adjacent robot-expanded obstacle discs >= ~0.22 m in every
# sampled layout (old 0.70 m stations + 0.28 m offset gave 0.000-0.014 m,
# with 1.4% of layouts overlapping -> physically unsolvable).
OBSTACLE_X_JITTER_M: float = 0.04
SIDE_OFFSET_RANGE: tuple[float, float] = (AVOID_SIDE_OFFSET_M, 0.33)

# Observation normalisation constants (raw -> roughly [-1, 1]).
OBSTACLE_OBS_XY_RANGE: float = 4.0
OBSTACLE_RADIUS_SCALE: float = 0.3

# Lane-guidance shaping: lateral deviation (m) that counts as 1.0 in the
# squared cost, and the cap on that cost (so a far-away robot still gets a
# bounded gradient instead of a huge penalty).
LANE_DEV_SCALE_M: float = 0.25
LANE_PENALTY_MAX: float = 4.0

_K = AVOID_OBSTACLE_COUNT


def _station_and_sign_tensors(
  device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
  stations = torch.tensor(AVOID_X_STATIONS, dtype=torch.float32, device=device)
  signs = torch.tensor(AVOID_CANONICAL_SIDE_SIGNS, dtype=torch.float32, device=device)
  return stations, signs


def sample_avoid_layouts(
  num: int, device: torch.device | str
) -> torch.Tensor:
  """Sample ``num`` randomised slalom layouts, shape ``[num, K, 2]``.

  Each obstacle stays on its own x station (jitter +/-0.05 m) and alternates
  left/right of the corridor centre at |y| in 0.28-0.31 m.  Half of the
  episodes start with the left-side pattern, half with the right-side pattern.
  """
  stations, base_signs = _station_and_sign_tensors(device)
  flip = torch.where(
    torch.rand(num, device=device) < 0.5,
    torch.full((num,), -1.0, device=device),
    torch.full((num,), 1.0, device=device),
  )
  env_signs = base_signs[None, :] * flip[:, None]  # [num, K]
  x = stations[None, :] + (
    torch.rand(num, _K, device=device) * 2.0 - 1.0
  ) * OBSTACLE_X_JITTER_M
  offsets = SIDE_OFFSET_RANGE[0] + torch.rand(
    num, _K, device=device
  ) * (SIDE_OFFSET_RANGE[1] - SIDE_OFFSET_RANGE[0])
  y = env_signs * offsets
  return torch.stack((x, y), dim=-1)


def _geom_id(env: ManagerBasedRlEnv, name: str) -> int:
  mj_model = env.sim.mj_model
  gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
  if gid < 0:
    raise RuntimeError(
      f"[avoid] geom {name!r} not found in the compiled model; was "
      "SceneCfg.spec_fn=make_avoid_spec_fn() applied?"
    )
  return int(gid)


def ensure_avoid_buffers(env: ManagerBasedRlEnv) -> None:
  """Lazily allocate per-env obstacle state on ``env`` (idempotent)."""
  if hasattr(env, "_avoid_obstacles"):
    return
  device = env.device
  num_envs = env.num_envs
  env._avoid_obstacles = torch.zeros(
    (num_envs, _K, 2), device=device, dtype=torch.float32
  )
  env._avoid_obstacle_radii = torch.tensor(
    AVOID_OBSTACLE_RADII, device=device, dtype=torch.float32
  )
  # Per-episode one-shot gate-pass flags (cleared in reset_avoid_obstacles).
  env._avoid_gate_passed = torch.zeros(
    (num_envs, _K), device=device, dtype=torch.bool
  )
  def _joint_adrs(name: str) -> tuple[int, int]:
    jid = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
      raise RuntimeError(
        f"[avoid] joint {name!r} not found in the compiled model; was "
        "SceneCfg.spec_fn=make_avoid_spec_fn() applied?"
      )
    return (
      int(env.sim.mj_model.jnt_qposadr[jid]),
      int(env.sim.mj_model.jnt_dofadr[jid]),
    )

  course = [_joint_adrs(n) for n in AVOID_COURSE_JOINT_NAMES]
  env._avoid_course_qadr = torch.tensor(
    [c[0] for c in course], device=device, dtype=torch.long
  )
  env._avoid_course_vadr = torch.tensor(
    [c[1] for c in course], device=device, dtype=torch.long
  )
  obs = [
    _joint_adrs(n)
    for i in range(_K)
    for n in avoid_obstacle_joint_names(i)
  ]
  env._avoid_obs_qadr = torch.tensor(
    [o[0] for o in obs], device=device, dtype=torch.long
  ).reshape(_K, 2)
  env._avoid_obs_vadr = torch.tensor(
    [o[1] for o in obs], device=device, dtype=torch.long
  ).reshape(_K, 2)


def reset_avoid_robot_spawn(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  x_range: tuple[float, float],
  y_range: tuple[float, float],
  yaw_range: tuple[float, float],
) -> None:
  """Reset event: chassis pose in the corridor-local frame, placed at the
  environment origin in world frame.

  The robot joints ``base_x`` / ``base_y`` are world-frame slides.  Warp keeps
  each parallel world local, but the live viewer spreads environments by
  ``env_origins``; storing ``origin + local`` keeps the robot, corridor rails,
  obstacles and goal line in one piece for every drawn environment.  All task
  observations/rewards convert back to local coordinates in ``_robot_state``.
  """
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


def reset_avoid_obstacles(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  play: bool = False,
  play_random: bool = False,
) -> None:
  """Reset event: sample slalom layouts and write per-world ``geom_pos``.

  * ``play=True, play_random=False`` -> canonical slalom (deterministic demo).
  * ``play=True, play_random=True``  -> random slalom layouts (evaluation).
  * ``play=False``                   -> random slalom layouts (training).
  """
  ensure_avoid_buffers(env)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
  env_ids = env_ids.to(dtype=torch.long, device=env.device)
  n = int(env_ids.numel())

  if play and not play_random:
    canonical = torch.tensor(
      avoid_canonical_xy(), device=env.device, dtype=torch.float32
    )  # [K, 2]
    xy = canonical.unsqueeze(0).expand(n, _K, 2).clone()
  else:
    xy = sample_avoid_layouts(n, env.device)

  env._avoid_obstacles[env_ids] = xy
  env._avoid_gate_passed[env_ids] = False

  # Props ride on passive slide joints, so their poses live in qpos and the
  # live viewer draws every environment's own randomised course.
  origins = env.scene.env_origins[env_ids]  # [n, 3]
  qpos = env.sim.data.qpos
  qvel = env.sim.data.qvel
  for j in range(2):
    qpos[env_ids, int(env._avoid_course_qadr[j])] = origins[:, j]
    qvel[env_ids, int(env._avoid_course_vadr[j])] = 0.0
  for k in range(_K):
    qpos[env_ids, int(env._avoid_obs_qadr[k, 0])] = origins[:, 0] + xy[:, k, 0]
    qpos[env_ids, int(env._avoid_obs_qadr[k, 1])] = origins[:, 1] + xy[:, k, 1]
    qvel[env_ids, int(env._avoid_obs_vadr[k, 0])] = 0.0
    qvel[env_ids, int(env._avoid_obs_vadr[k, 1])] = 0.0


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------


def _robot_state(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Chassis ``(x, y, yaw)`` in the environment-local (corridor) frame."""
  asset: Entity = env.scene[asset_cfg.name]
  ix, iy, iyaw = _chassis_joint_indices(asset)
  jp = asset.data.joint_pos
  origins = env.scene.env_origins
  return (
    jp[:, ix] - origins[:, 0],
    jp[:, iy] - origins[:, 1],
    jp[:, iyaw],
  )


def _obstacle_buffers(
  env: ManagerBasedRlEnv,
) -> tuple[torch.Tensor, torch.Tensor]:
  ensure_avoid_buffers(env)
  return env._avoid_obstacles, env._avoid_obstacle_radii


def obstacle_clearances(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  robot_radius: float = AVOID_ROBOT_RADIUS_M,
) -> torch.Tensor:
  """Per-obstacle surface clearance ``[N, K]`` (m); negative = overlap."""
  x, y, _ = _robot_state(env, asset_cfg)
  obs_xy, radii = _obstacle_buffers(env)
  dx = obs_xy[:, :, 0] - x[:, None]
  dy = obs_xy[:, :, 1] - y[:, None]
  centre_dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
  return centre_dist - robot_radius - radii[None, :]


def min_obstacle_clearance(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  robot_radius: float = AVOID_ROBOT_RADIUS_M,
) -> torch.Tensor:
  """Smallest surface clearance to any obstacle ``[N]`` (m)."""
  return obstacle_clearances(env, asset_cfg, robot_radius).min(dim=1).values


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def avoid_obstacle_rel_b(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Obstacle perception in the body frame, shape ``[N, 3K]``.

  Per obstacle ``(dx/4, dy/4, r/0.3)`` clipped to ``[-1, 1]``: relative
  centre position rotated into the chassis frame, plus the obstacle's
  collision radius (so the policy can infer clearance).
  """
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


def avoid_goal_rel_b(
  env: ManagerBasedRlEnv,
  goal_x: float = AVOID_GOAL_X_M,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Goal direction + distance in the body frame, shape ``[N, 3]``.

  ``(unit_x, unit_y, dist / goal_x)``: the unit vector points at the goal
  ``(goal_x, 0)`` from the chassis.
  """
  x, y, yaw = _robot_state(env, asset_cfg)
  gx = goal_x - x
  gy = -y
  cos_y = torch.cos(yaw)
  sin_y = torch.sin(yaw)
  gbx = cos_y * gx + sin_y * gy
  gby = -sin_y * gx + cos_y * gy
  dist = torch.sqrt(gx * gx + gy * gy + 1e-12)
  return torch.stack((gbx / dist, gby / dist, dist / goal_x), dim=-1)


def avoid_corridor_rel(
  env: ManagerBasedRlEnv,
  half_width: float = AVOID_CORRIDOR_HALF_WIDTH_M,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Corridor state in the world frame, shape ``[N, 3]``.

  ``(y / half_width clipped to [-1.5, 1.5], sin(yaw), cos(yaw))`` -- tells the
  policy where it sits across the fenced corridor and which way it points
  relative to the corridor axis.
  """
  _, y, yaw = _robot_state(env, asset_cfg)
  y_norm = (y / half_width).clamp(-1.5, 1.5)
  return torch.stack((y_norm, torch.sin(yaw), torch.cos(yaw)), dim=-1)


# ---------------------------------------------------------------------------
# Rewards / terminations
# ---------------------------------------------------------------------------


def avoid_progress_reward(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """World +X speed (m/s) of the chassis: the goal progress rate."""
  asset: Entity = env.scene[asset_cfg.name]
  ix, _, _ = _chassis_joint_indices(asset)
  return asset.data.joint_vel[:, ix]


def avoid_time_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Constant 1 per step (weighted negative -> encourages finishing fast)."""
  return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)


def avoid_clearance_penalty(
  env: ManagerBasedRlEnv,
  margin: float = 0.12,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  robot_radius: float = AVOID_ROBOT_RADIUS_M,
) -> torch.Tensor:
  """Squared proximity cost summed over obstacles, shape ``[N]``.

  Zero when every obstacle is farther than ``margin`` (default 0.12 m, narrow
  enough that threading the slalom gaps is not itself penalised); 1.0 per
  touching obstacle (clearance <= 0).
  """
  clear = obstacle_clearances(env, asset_cfg, robot_radius)
  excess = (margin - clear).clamp(min=0.0, max=margin) / margin
  return (excess * excess).sum(dim=1)


def avoid_lane_guidance_penalty(
  env: ManagerBasedRlEnv,
  half_width: float = AVOID_CORRIDOR_HALF_WIDTH_M,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  robot_radius: float = AVOID_ROBOT_RADIUS_M,
  dev_scale: float = LANE_DEV_SCALE_M,
  max_penalty: float = LANE_PENALTY_MAX,
) -> torch.Tensor:
  """Squared deviation from the continuous zig-zag racing line, shape ``[N]``.

  For every obstacle ``k`` (at side ``s = sign(y_k)``, |y offset| ``off`` and
  collision radius ``r``) the robot can only pass on the opposite side, where
  the free-lane interval in |y| coordinates is
  ``[max(0, r + R_robot - off), half_width]``; its centre is the lane centre
  ``y_lane_k = -s * u_lane_k``.

  The reference line is piecewise linear in ``x``: constant at
  ``y_lane_0`` before the first obstacle, then connecting ``(x_k, y_lane_k)``
  to ``(x_{k+1}, y_lane_{k+1})`` between consecutive obstacles, and constant
  at the last lane centre after the last obstacle.  Unlike a "jump to the
  next obstacle at a threshold" target, this line has **no discontinuity**:
  moving forward while following the slalom is never suddenly penalised, so
  the policy has no incentive to stall at a lane-switch cliff.

  ``((y - y_ref(x)) / dev_scale)^2`` is capped at ``max_penalty`` and weighted
  negatively in ``env_cfg.py``.
  """
  x, y, _ = _robot_state(env, asset_cfg)
  obs_xy, radii = _obstacle_buffers(env)
  obs_x = obs_xy[:, :, 0]  # [N, K], ascending in x
  obs_y = obs_xy[:, :, 1]
  off = obs_y.abs()
  u_min = (radii[None, :] + robot_radius - off).clamp(min=0.0)
  u_lane = 0.5 * (u_min + half_width)
  side = torch.where(obs_y >= 0.0, torch.ones_like(obs_y), -torch.ones_like(obs_y))
  y_lanes = -side * u_lane  # [N, K] free-lane centre per obstacle

  rows = torch.arange(env.num_envs, device=env.device)
  cnt = (obs_x <= x[:, None]).sum(dim=1)  # 0..K obstacles already behind x
  has_next = cnt < _K
  idx_r = cnt.clamp(max=_K - 1)  # next obstacle (or last)
  idx_l = (cnt - 1).clamp(min=0)  # last passed obstacle (or first)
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


def avoid_gate_bonus(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  robot_radius: float = AVOID_ROBOT_RADIUS_M,
) -> torch.Tensor:
  """1.0 for each obstacle just fully cleared (one-shot per obstacle).

  An obstacle counts as cleared once the robot centre passes
  ``x_obs + r_obs + robot_radius`` on the far side (fully past its disc).
  Weighted by ``W_GATE`` in ``env_cfg.py`` (x dt -> +2 per gate), this gives
  a clear staircase of intermediate rewards through the slalom so passing
  the first obstacle cannot be the end of the story.
  """
  ensure_avoid_buffers(env)
  x, _, _ = _robot_state(env, asset_cfg)
  obs_xy, radii = _obstacle_buffers(env)
  passed_now = x[:, None] > (
    obs_xy[:, :, 0] + radii[None, :] + robot_radius
  )
  newly = passed_now & ~env._avoid_gate_passed
  env._avoid_gate_passed |= passed_now
  return newly.to(torch.float32).sum(dim=1)


def avoid_collision(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  robot_radius: float = AVOID_ROBOT_RADIUS_M,
) -> torch.Tensor:
  """Termination: chassis disc overlaps any obstacle disc, shape ``[N]`` bool."""
  return min_obstacle_clearance(env, asset_cfg, robot_radius) <= 0.0


def avoid_collision_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  robot_radius: float = AVOID_ROBOT_RADIUS_M,
) -> torch.Tensor:
  """1.0 on the collision step (multiplied by dt -> weight = effective / dt)."""
  return avoid_collision(env, asset_cfg, robot_radius).to(torch.float32)


def avoid_out_of_bounds(
  env: ManagerBasedRlEnv,
  half_width: float = AVOID_CORRIDOR_HALF_WIDTH_M,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Termination: robot centre left the fenced corridor, bool ``[N]``."""
  _, y, _ = _robot_state(env, asset_cfg)
  return y.abs() > half_width


def avoid_out_of_bounds_penalty(
  env: ManagerBasedRlEnv,
  half_width: float = AVOID_CORRIDOR_HALF_WIDTH_M,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """1.0 on the out-of-bounds step (multiplied by dt -> weight / dt)."""
  return avoid_out_of_bounds(env, half_width, asset_cfg).to(torch.float32)


def avoid_goal_reached(
  env: ManagerBasedRlEnv,
  goal_x: float = AVOID_GOAL_X_M,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Termination: chassis reached the goal line ``x >= goal_x``, bool ``[N]``."""
  x, _, _ = _robot_state(env, asset_cfg)
  return x >= goal_x


def avoid_goal_bonus(
  env: ManagerBasedRlEnv,
  goal_x: float = AVOID_GOAL_X_M,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """1.0 on the success step (multiplied by dt -> weight = effective / dt)."""
  return avoid_goal_reached(env, goal_x, asset_cfg).to(torch.float32)


__all__ = [
  "OBSTACLE_OBS_XY_RANGE",
  "OBSTACLE_RADIUS_SCALE",
  "OBSTACLE_X_JITTER_M",
  "SIDE_OFFSET_RANGE",
  "avoid_clearance_penalty",
  "avoid_collision",
  "avoid_collision_penalty",
  "avoid_corridor_rel",
  "avoid_gate_bonus",
  "avoid_goal_bonus",
  "avoid_goal_reached",
  "avoid_goal_rel_b",
  "avoid_lane_guidance_penalty",
  "avoid_obstacle_rel_b",
  "avoid_out_of_bounds",
  "avoid_out_of_bounds_penalty",
  "avoid_progress_reward",
  "avoid_time_penalty",
  "ensure_avoid_buffers",
  "min_obstacle_clearance",
  "obstacle_clearances",
  "reset_avoid_obstacles",
  "reset_avoid_robot_spawn",
  "sample_avoid_layouts",
]