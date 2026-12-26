"""Environment config for ``robomaster.avoid`` (Batch 4a-v2 "slalom corridor").

v2 keeps the Batch-1/2 chassis contract but tightens the task into a mandatory
zig-zag through the obstacle field:

* **Scene**: fenced corridor (visual rails at y = +/- 0.84 m), five obstacles on
  x stations 0.90 / 1.85 / 2.80 / 3.75 / 4.70 m (v2.5: 0.95 m spacing so every
  randomised layout keeps a >= ~0.22 m centre passage) alternating left/right
  of the centre line, green goal line at ``x = AVOID_GOAL_X_M`` (5.15 m).
* **Reset** (``reset_avoid_obstacles``): every episode samples a fresh slalom
  layout (x jitter +/-0.05 m, |y| 0.28-0.31 m, random starting side).
  ``play=True`` uses the deterministic canonical slalom unless
  ``play_random=True`` (evaluation); ``play=True`` also fixes the robot spawn.
  Robot centre leaving ``|y| > 0.62 m`` (would touch the rail) terminates as
  out-of-bounds, so driving around the outside is impossible.
* **Actions**: same 20 Hz body-frame chassis velocity term as ``robomaster.flat``
  with the Batch-2 mecanum realism ranges (traction / lateral efficiency /
  motor lag / 0-3 step latency in training, nominal in play).
* **Observations**: actor (27-d) = IMU yaw rate (3) + 5 obstacle relative
  positions & radii in the body frame (15) + goal unit direction & normalised
  distance (3) + corridor state ``(y / 0.62, sin yaw, cos yaw)`` (3) +
  previous action (3).  Critic (30-d) additionally gets the privileged body
  linear velocity.  No camera rendering in 4a.
* **Rewards** (scaled by dt=0.05 s):
    - progress: +8.0 x world-forward speed (m/s)
    - time:     -0.25 / s constant
    - clearance:-2.0 x squared proximity cost inside 0.12 m margin
    - lane_guidance: -4.0 x squared deviation from the continuous zig-zag racing
      line through every obstacle's free lane centre (units of 0.25 m, cap 4)
    - gate_bonus: +40.0 x dt = +2.0 one-shot per obstacle fully cleared
    - action_rate_l2: -0.05
    - collision: -120 x dt  = -6 one-shot
    - out_of_bounds: -120 x dt = -6 one-shot
    - goal:      +600 x dt  = +30 one-shot
* **Terminations**: timeout (20 s train), collision (disc overlap), out of
  bounds (|y| > 0.62 m), goal.
"""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from ..common.actions import BodyFrameVelocityActionCfg
from ..common.constants import (
    CHASSIS_JOINTS,
    DEFAULT_DEADZONE_ANG_RPS,
    DEFAULT_DEADZONE_LIN_MPS,
    GIMBAL_JOINTS,
    IMU_ANG_VEL_NOISE,
    LATERAL_EFFICIENCY_NOMINAL,
    LATERAL_EFFICIENCY_RANGE,
    MAX_ANG_VEL_RPS,
    MAX_LIN_VEL_BWD_MPS,
    MAX_LIN_VEL_LAT_MPS,
    MAX_LIN_VEL_MPS,
    MOTOR_TAU_NOMINAL_S,
    MOTOR_TAU_RANGE_S,
    SIM_DECIMATION,
    SIM_TIMESTEP_S,
    TRACTION_NOMINAL,
    TRACTION_RANGE,
    get_s1_robot_cfg,
)
from ..common.mdp.avoid import (
    avoid_clearance_penalty,
    avoid_collision,
    avoid_collision_penalty,
    avoid_corridor_rel,
    avoid_gate_bonus,
    avoid_goal_bonus,
    avoid_goal_reached,
    avoid_goal_rel_b,
    avoid_lane_guidance_penalty,
    avoid_obstacle_rel_b,
    avoid_out_of_bounds,
    avoid_out_of_bounds_penalty,
    avoid_progress_reward,
    avoid_time_penalty,
    reset_avoid_obstacles,
    reset_avoid_robot_spawn,
)
from ..common.mdp.observations import chassis_ang_vel_b, chassis_lin_vel_b
from ..common.scene_obstacles import (
    AVOID_CORRIDOR_HALF_WIDTH_M,
    AVOID_GOAL_X_M,
    make_avoid_spec_fn,
)

ACTION_DELAY_MIN_STEPS: int = 0
ACTION_DELAY_MAX_STEPS: int = 3

# Reward scales (see module docstring; rewards are multiplied by dt=0.05 s).
# v2.2 anti-standing-still shaping: standing 18 s costs only -3.6, while driving
# forward earns more than a first-obstacle collision costs; goal +30 dominates.
W_PROGRESS: float = 8.0
W_TIME: float = -0.25
W_CLEARANCE: float = -2.0
W_ACTION_RATE: float = -0.05
W_COLLISION: float = -120.0  # x dt -> -6 per collision
W_OUT_OF_BOUNDS: float = -120.0  # x dt -> -6 per boundary violation
W_GOAL: float = 600.0  # x dt -> +30 per success
W_GATE: float = 40.0  # x dt -> +2 per obstacle cleared (one-shot)
CLEARANCE_MARGIN_M: float = 0.07
W_LANE_GUIDANCE: float = -4.0  # dense zig-zag free-lane shaping (v2.4)


def env_cfg(
    asset: Path | None = None,
    play: bool = False,
    play_random: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Build the ``robomaster.avoid`` environment config (v2 slalom corridor)."""
  # Actor sees only low-dimensional teacher quantities: IMU yaw rate + relative
  # obstacle/goal geometry + corridor state + last action.
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=chassis_ang_vel_b,
      noise=Unoise(n_min=-IMU_ANG_VEL_NOISE, n_max=IMU_ANG_VEL_NOISE),
    ),
    "obstacles": ObservationTermCfg(func=avoid_obstacle_rel_b),
    "goal": ObservationTermCfg(
      func=avoid_goal_rel_b,
      params={"goal_x": AVOID_GOAL_X_M},
    ),
    "corridor": ObservationTermCfg(
      func=avoid_corridor_rel,
      params={"half_width": AVOID_CORRIDOR_HALF_WIDTH_M},
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  # Critic additionally gets privileged ground-truth body linear velocity.
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(func=chassis_lin_vel_b),
    "base_ang_vel": ObservationTermCfg(func=chassis_ang_vel_b),
    "obstacles": ObservationTermCfg(func=avoid_obstacle_rel_b),
    "goal": ObservationTermCfg(
      func=avoid_goal_rel_b,
      params={"goal_x": AVOID_GOAL_X_M},
    ),
    "corridor": ObservationTermCfg(
      func=avoid_corridor_rel,
      params={"half_width": AVOID_CORRIDOR_HALF_WIDTH_M},
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=not play,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  # Batch-2 mecanum realism (same contract as robomaster.flat, realism=True).
  action_clip = {
    "base_x": (-MAX_LIN_VEL_BWD_MPS, MAX_LIN_VEL_MPS),
    "base_y": (-MAX_LIN_VEL_LAT_MPS, MAX_LIN_VEL_LAT_MPS),
    "base_yaw": (-MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS),
  }
  if play:
    lateral_eff_range = (LATERAL_EFFICIENCY_NOMINAL, LATERAL_EFFICIENCY_NOMINAL)
    traction_range = (TRACTION_NOMINAL, TRACTION_NOMINAL)
    tau_range = (MOTOR_TAU_NOMINAL_S, MOTOR_TAU_NOMINAL_S)
    delay_max = 0
  else:
    lateral_eff_range = LATERAL_EFFICIENCY_RANGE
    traction_range = TRACTION_RANGE
    tau_range = MOTOR_TAU_RANGE_S
    delay_max = ACTION_DELAY_MAX_STEPS

  actions: dict[str, ActionTermCfg] = {
    "chassis_vel": BodyFrameVelocityActionCfg(
      entity_name="robot",
      actuator_names=CHASSIS_JOINTS,
      scale={
        "base_x": MAX_LIN_VEL_MPS,
        "base_y": MAX_LIN_VEL_MPS,
        "base_yaw": MAX_ANG_VEL_RPS,
      },
      clip=action_clip,
      delay_min_lag=0 if play else ACTION_DELAY_MIN_STEPS,
      delay_max_lag=delay_max,
      deadzone_lin=DEFAULT_DEADZONE_LIN_MPS,
      deadzone_ang=DEFAULT_DEADZONE_ANG_RPS,
      preserve_order=True,
      lateral_efficiency_range=lateral_eff_range,
      traction_range=traction_range,
      tau_range_s=tau_range,
    )
  }

  if play:
    spawn_x = (0.0, 0.0)
    spawn_y = (0.0, 0.0)
    spawn_yaw = (0.0, 0.0)
  else:
    spawn_x = (-0.15, 0.0)
    spawn_y = (-0.08, 0.08)
    spawn_yaw = (-0.15, 0.15)

  events = {
    # Per-world slalom layout (random in training / play_random, canonical in
    # deterministic play).  Runs on reset before observations.
    "reset_avoid_obstacles": EventTermCfg(
      func=reset_avoid_obstacles,
      mode="reset",
      params={"play": play, "play_random": play_random},
    ),
    # Chassis spawn in the corridor-local frame, shifted onto this
    # environment's grid origin (keeps robot/course aligned for the live viewer).
    "reset_avoid_robot_spawn": EventTermCfg(
      func=reset_avoid_robot_spawn,
      mode="reset",
      params={"x_range": spawn_x, "y_range": spawn_y, "yaw_range": spawn_yaw},
    ),
    "reset_gimbal": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=GIMBAL_JOINTS),
      },
    ),
  }

  if not play:
    events["dr_mass_inertia"] = EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "alpha_range": (-0.07, 0.07),
      },
    )
    events["dr_damping"] = EventTermCfg(
      mode="startup",
      func=dr.joint_damping,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=CHASSIS_JOINTS),
        "ranges": (0.5, 2.0),
        "operation": "scale",
      },
    )

  rewards = {
    "progress": RewardTermCfg(func=avoid_progress_reward, weight=W_PROGRESS),
    "time_penalty": RewardTermCfg(func=avoid_time_penalty, weight=W_TIME),
    "clearance_penalty": RewardTermCfg(
      func=avoid_clearance_penalty,
      weight=W_CLEARANCE,
      params={"margin": CLEARANCE_MARGIN_M},
    ),
    "lane_guidance": RewardTermCfg(
      func=avoid_lane_guidance_penalty,
      weight=W_LANE_GUIDANCE,
      params={"half_width": AVOID_CORRIDOR_HALF_WIDTH_M},
    ),
    "gate_bonus": RewardTermCfg(func=avoid_gate_bonus, weight=W_GATE),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=W_ACTION_RATE),
    "collision_penalty": RewardTermCfg(
      func=avoid_collision_penalty, weight=W_COLLISION
    ),
    "out_of_bounds_penalty": RewardTermCfg(
      func=avoid_out_of_bounds_penalty, weight=W_OUT_OF_BOUNDS
    ),
    "goal_bonus": RewardTermCfg(
      func=avoid_goal_bonus,
      weight=W_GOAL,
      params={"goal_x": AVOID_GOAL_X_M},
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "collision": TerminationTermCfg(func=avoid_collision, time_out=False),
    "out_of_bounds": TerminationTermCfg(
      func=avoid_out_of_bounds, time_out=False
    ),
    "goal": TerminationTermCfg(
      func=avoid_goal_reached,
      params={"goal_x": AVOID_GOAL_X_M},
      time_out=False,
    ),
  }

  # env_spacing 5.0 m keeps the ~4.6 m corridors of neighbouring envs from
  # overlapping when the live viewer draws many robots side by side.
  scene = SceneCfg(
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={"robot": get_s1_robot_cfg(asset)},
    num_envs=1,
    env_spacing=5.0,
    # Default camera distance for the live viewer is max(extent * 3, 6 m).
    # 3.0 -> 9 m: several neighbouring slalom tracks stay in frame while the
    # obstacles remain readable (auto extent including all props gave ~20 m).
    extent=3.0,
    spec_fn=make_avoid_spec_fn(),
  )

  return ManagerBasedRlEnvCfg(
    scene=scene,
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=4.8,
      elevation=-38.0,
      azimuth=135.0,
    ),
    sim=SimulationCfg(
      nconmax=8,
      njmax=128,
      mujoco=MujocoCfg(
        timestep=SIM_TIMESTEP_S,
        iterations=4,
        ls_iterations=8,
      ),
    ),
    decimation=SIM_DECIMATION,
    episode_length_s=60.0 if play else 20.0,
  )