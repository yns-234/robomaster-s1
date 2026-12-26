"""Environment config for ``robomaster.vision_avoid`` (Batch 4b vision obstacle avoidance).

Built on the Batch-4a v2.6 slalom corridor (five alternating obstacles on
x = 0.90 / 1.85 / 2.80 / 3.75 / 4.70 m, corridor |y| <= 0.62 m, goal
x = 5.15 m).  The physics, rewards, terminations and reset events are reused
verbatim from ``common.mdp.avoid`` / ``common.scene_obstacles`` -- this package
only swaps the actor perception from the 27-d privileged low-dim vector to the
S1 on-board forward camera RGB, and keeps the critic on the privileged low-dim
observation.

Observation groups
------------------
* ``actor`` -- single camera RGB term, ``[N, 3, H, W]`` float in [0, 1]
  (default 96x54; 64x64 selectable).  Photometric domain randomization is
  controlled by :class:`~vision_cfg.VisionDriftCfg`.
* ``teacher`` -- the Batch-4a actor low-dim vector (27-d): IMU yaw rate (3) +
  5 obstacle relative positions & radii (15) + goal direction & distance (3) +
  corridor state (3) + previous action (3).  Used only to label the student
  during teacher-student distillation; never deployed on the real robot.
* ``critic`` -- privileged value-function observation: teacher 27-d plus the
  ground-truth body linear velocity (3) = 30-d, identical to 4a's critic.

Rewards / terminations / reset are untouched copies of the 4a v2.6 wiring in
``tasks/robomaster/avoid/env_cfg.py``; the underlying MDP functions live in
``common/mdp/avoid.py`` and are not modified by this package.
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
from .vision_cfg import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    VisionDriftCfg,
    build_camera_sensor,
    front_camera_rgb,
)

ACTION_DELAY_MIN_STEPS: int = 0
ACTION_DELAY_MAX_STEPS: int = 3

# Reward scales -- identical to Batch 4a v2.6 (see common/mdp/avoid.py docstring).
W_PROGRESS: float = 8.0
W_TIME: float = -0.25
W_CLEARANCE: float = -2.0
W_ACTION_RATE: float = -0.05
W_COLLISION: float = -120.0
W_OUT_OF_BOUNDS: float = -120.0
W_GOAL: float = 600.0
W_GATE: float = 40.0
CLEARANCE_MARGIN_M: float = 0.07
W_LANE_GUIDANCE: float = -4.0

#: Registered camera sensor name (matches the Batch-3 preview tooling).
VISION_CAMERA_NAME: str = "front_camera"


def env_cfg(
    asset: Path | None = None,
    play: bool = False,
    play_random: bool = False,
    image_width: int = DEFAULT_IMAGE_WIDTH,
    image_height: int = DEFAULT_IMAGE_HEIGHT,
    drift: VisionDriftCfg | None = None,
) -> ManagerBasedRlEnvCfg:
    """Build the ``robomaster.vision_avoid`` environment config.

    Args:
        asset: robot XML path.
        play: replay/evaluation mode -- observation noise and DR off, longer
            episodes, deterministic nominal chassis realism.
        play_random: evaluation random slalom layouts (only meaningful with
            ``play=True``).
        image_width: actor camera render width in pixels.
        image_height: actor camera render height in pixels.
        drift: vision domain-randomization config; ``None`` disables the
            photometric observation DR.
    """
    if drift is None:
        drift = VisionDriftCfg(enabled=not play)

    # Actor: on-board camera RGB only (CNN encoder consumes this group).
    actor_terms = {
        "front_camera_rgb": ObservationTermCfg(
            func=front_camera_rgb,
            params={
                "camera_name": VISION_CAMERA_NAME,
                "width": image_width,
                "height": image_height,
                "drift": drift,
                "play": play,
            },
        ),
    }

    # Teacher: the 4a low-dim privileged actor vector (27-d), used to label the
    # vision student during distillation.  Noise matches the 4a actor channel.
    teacher_terms = {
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

    # Critic: privileged value observation = teacher 27-d + body linear vel (3).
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
        "teacher": ObservationGroupCfg(
            terms=teacher_terms,
            concatenate_terms=True,
            enable_corruption=not play,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    # Batch-2 mecanum realism (same contract as robomaster.flat / robomaster.avoid).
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
        "reset_avoid_obstacles": EventTermCfg(
            func=reset_avoid_obstacles,
            mode="reset",
            params={"play": play, "play_random": play_random},
        ),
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

    scene = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_s1_robot_cfg(asset)},
        num_envs=1,
        env_spacing=5.0,
        extent=3.0,
        spec_fn=make_avoid_spec_fn(),
        sensors=(
            build_camera_sensor(
                VISION_CAMERA_NAME,
                width=image_width,
                height=image_height,
            ),
        ),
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
