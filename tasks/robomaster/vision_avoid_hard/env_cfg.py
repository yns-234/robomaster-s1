"""Environment config for ``robomaster.vision_avoid_hard`` (Stage B hard course).

Harder successor to Batch 4a/4b: seven staggered obstacles over an ~8.1 m fenced
corridor, mixed cylinder / post / crate / plate geometry and a baked multi-color
palette, two visual ramp bands with equivalent longitudinal uphill drag, and a
wider train-time DR envelope (photometric + geometric + radial distortion +
frame hold).

Observation groups
------------------
* ``actor`` -- either the on-board camera RGB (``vision_actor=True``, vision
  student) or the privileged low-dim teacher vector (``vision_actor=False``,
  low-dim PPO teacher training).
* ``teacher`` -- low-dim privileged vector (33-d): IMU yaw rate (3) + 7 obstacle
  relative positions/radii (21) + goal direction/distance (3) + corridor state
  (3) + previous action (3).  Used to label the vision student during
  distillation; never deployed on the real robot.
* ``critic`` -- privileged value observation: teacher 33-d + body linear
  velocity (3) = 36-d.

The planar S1 model has no z / pitch DOF: the ramp bands are visual plus an
x-based forward-speed attenuation in :class:`~mdp.RampDragAction`; no 3D climb
is faked.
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

from ..common.actions import BodyFrameVelocityActionCfg  # noqa: F401  (kept for parity)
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
from ..common.mdp.observations import chassis_ang_vel_b, chassis_lin_vel_b
from .constants import (
    HARD_CORRIDOR_HALF_WIDTH_M,
    HARD_GOAL_X_M,
)
from .mdp import (
    RampDragActionCfg,
    hard_clearance_penalty,
    hard_collision,
    hard_collision_penalty,
    hard_corridor_rel,
    hard_gate_bonus,
    hard_goal_bonus,
    hard_goal_reached,
    hard_goal_rel_b,
    hard_lane_guidance_penalty,
    hard_obstacle_rel_b,
    hard_out_of_bounds,
    hard_out_of_bounds_penalty,
    hard_progress_reward,
    hard_time_penalty,
    reset_hard_obstacles,
    reset_hard_robot_spawn,
)
from .scene import make_hard_spec_fn
from .vision_cfg import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    HardDriftCfg,
    build_camera_sensor,
    front_camera_rgb_hard,
)

ACTION_DELAY_MIN_STEPS: int = 0
ACTION_DELAY_MAX_STEPS: int = 3

# Reward scales (same v2.6 contract as 4a/4b; rewards multiplied by dt=0.05 s).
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

VISION_CAMERA_NAME: str = "front_camera"


def env_cfg(
    asset: Path | None = None,
    play: bool = False,
    play_random: bool = False,
    image_width: int = DEFAULT_IMAGE_WIDTH,
    image_height: int = DEFAULT_IMAGE_HEIGHT,
    drift: HardDriftCfg | None = None,
    vision_actor: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build the hard-course environment config.

    Args:
        vision_actor: ``False`` -> actor consumes the low-dim teacher vector
            (PPO teacher training); ``True`` -> actor consumes camera RGB
            (vision student distillation / evaluation).
    """
    if drift is None:
        drift = HardDriftCfg(enabled=not play)

    teacher_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=chassis_ang_vel_b,
            noise=Unoise(n_min=-IMU_ANG_VEL_NOISE, n_max=IMU_ANG_VEL_NOISE),
        ),
        "obstacles": ObservationTermCfg(func=hard_obstacle_rel_b),
        "goal": ObservationTermCfg(
            func=hard_goal_rel_b, params={"goal_x": HARD_GOAL_X_M}
        ),
        "corridor": ObservationTermCfg(
            func=hard_corridor_rel,
            params={"half_width": HARD_CORRIDOR_HALF_WIDTH_M},
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    critic_terms = {
        "base_lin_vel": ObservationTermCfg(func=chassis_lin_vel_b),
        "base_ang_vel": ObservationTermCfg(func=chassis_ang_vel_b),
        "obstacles": ObservationTermCfg(func=hard_obstacle_rel_b),
        "goal": ObservationTermCfg(
            func=hard_goal_rel_b, params={"goal_x": HARD_GOAL_X_M}
        ),
        "corridor": ObservationTermCfg(
            func=hard_corridor_rel,
            params={"half_width": HARD_CORRIDOR_HALF_WIDTH_M},
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    if vision_actor:
        actor_terms = {
            "front_camera_rgb": ObservationTermCfg(
                func=front_camera_rgb_hard,
                params={
                    "camera_name": VISION_CAMERA_NAME,
                    "width": image_width,
                    "height": image_height,
                    "drift": drift,
                    "play": play,
                },
            )
        }
    else:
        actor_terms = dict(teacher_terms)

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
        "chassis_vel": RampDragActionCfg(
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
        "reset_hard_obstacles": EventTermCfg(
            func=reset_hard_obstacles,
            mode="reset",
            params={"play": play, "play_random": play_random},
        ),
        "reset_hard_robot_spawn": EventTermCfg(
            func=reset_hard_robot_spawn,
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
        "progress": RewardTermCfg(func=hard_progress_reward, weight=W_PROGRESS),
        "time_penalty": RewardTermCfg(func=hard_time_penalty, weight=W_TIME),
        "clearance_penalty": RewardTermCfg(
            func=hard_clearance_penalty,
            weight=W_CLEARANCE,
            params={"margin": CLEARANCE_MARGIN_M},
        ),
        "lane_guidance": RewardTermCfg(
            func=hard_lane_guidance_penalty,
            weight=W_LANE_GUIDANCE,
            params={"half_width": HARD_CORRIDOR_HALF_WIDTH_M},
        ),
        "gate_bonus": RewardTermCfg(func=hard_gate_bonus, weight=W_GATE),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=W_ACTION_RATE),
        "collision_penalty": RewardTermCfg(
            func=hard_collision_penalty, weight=W_COLLISION
        ),
        "out_of_bounds_penalty": RewardTermCfg(
            func=hard_out_of_bounds_penalty, weight=W_OUT_OF_BOUNDS
        ),
        "goal_bonus": RewardTermCfg(
            func=hard_goal_bonus, weight=W_GOAL, params={"goal_x": HARD_GOAL_X_M}
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "collision": TerminationTermCfg(func=hard_collision, time_out=False),
        "out_of_bounds": TerminationTermCfg(
            func=hard_out_of_bounds, time_out=False
        ),
        "goal": TerminationTermCfg(
            func=hard_goal_reached,
            params={"goal_x": HARD_GOAL_X_M},
            time_out=False,
        ),
    }

    sensors = ()
    if vision_actor:
        sensors = (
            build_camera_sensor(
                VISION_CAMERA_NAME,
                width=image_width,
                height=image_height,
            ),
        )

    scene = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_s1_robot_cfg(asset)},
        num_envs=1,
        env_spacing=6.0,
        extent=4.0,
        spec_fn=make_hard_spec_fn(),
        sensors=sensors,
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
            distance=5.6,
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
        episode_length_s=60.0 if play else 30.0,
    )
