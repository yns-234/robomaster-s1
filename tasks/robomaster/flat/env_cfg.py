"""Environment config for robomaster.flat (S1 chassis velocity tracking).

Design choices that guard against silent sim-to-real bugs:
  1. Uses `BodyFrameVelocityAction` so policy outputs are always in the robot
     body frame `(vbx, vby, wz)` even though MuJoCo slide joints are world-frame.
  2. Excludes `base_lin_vel` from actor observations (privileged, critic-only)
     so native `scripts/export.py` accepts the exported policy without edits
     and real-robot deployment does not depend on noisy linear odometry.
  3. Randomizes initial `base_yaw` across `[-pi, pi]` on reset so heading
     frame mistakes immediately show up in training and regression probes.
  4. Runs at 20 Hz (`timestep=0.005`, `decimation=10`) to match the planned
     Stage-6 PC deployment loop.
  5. Batch-2 realism (`realism=True`, the default): asymmetric drive ceilings
     from DJI S1 specs (backward / lateral weaker than forward), mecanum
     lateral efficiency, ground traction slip and first-order motor lag
     (randomised per env per episode while training; deterministic nominal
     values when `play=True`).  `realism=False` rebuilds the pre-Batch-2
     idealised env for A/B comparison only.
  6. Batch-3 vision sandbox (`camera=True`, `obstacles=True`): both opt-in and
     off by default, so training / evaluation / export stay byte-identical to
     Batch 2.  Adds the simulated on-board RGB camera on the gimbal head and a
     visual-only obstacle field near the origin (environment 0, num_envs=1),
     used by `tools/robomaster/camera_preview.py` to verify rendering before
     any visual obstacle-avoidance task is designed.
"""

from __future__ import annotations

import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import CameraSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from ..common.actions import BodyFrameVelocityActionCfg
from ..common.commands import S1UniformVelocityCommandCfg
from ..common.constants import (
    CAMERA_DIAG_FOV_DEG,
    CAMERA_HEIGHT,
    CAMERA_NAME,
    CAMERA_PARENT_BODY,
    CAMERA_PITCH_DOWN_DEG,
    CAMERA_POS_IN_HEAD,
    CAMERA_WIDTH,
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
    camera_fovy_from_diagonal_fov,
    camera_quat_pitch_down,
    get_s1_robot_cfg,
)
from ..common.mdp.observations import chassis_ang_vel_b, chassis_lin_vel_b
from ..common.mdp.rewards import (
    track_chassis_angular_velocity,
    track_chassis_linear_velocity,
)
from ..common.scene_obstacles import make_obstacle_spec_fn

# Task-owned command range (conservative for first sim-to-real smoke test).
CMD_LIN_RANGE: tuple[float, float] = (-0.3, 0.3)
CMD_ANG_RANGE: tuple[float, float] = (-1.0, 1.0)

# Task-owned Wi-Fi latency randomization in 20 Hz policy steps.
# Batch 2: widened from 2 to 3 steps (0-150 ms) to cover the S1 link latency
# (80-120 ms measured by DJI).  The legacy idealised env keeps 0-2.
ACTION_DELAY_MIN_STEPS: int = 0
ACTION_DELAY_MAX_STEPS: int = 3


def env_cfg(
    asset: Path | None = None,
    play: bool = False,
    realism: bool = True,
    camera: bool = False,
    obstacles: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build the robomaster.flat environment config.

    Args:
        asset: robot XML path.
        play: replay mode (no noise / no randomisation, longer episodes).
        realism: enable Batch-2 mecanum / drive-train realism (default True).
            False rebuilds the pre-Batch-2 idealised env for A/B comparison.
        camera: Batch-3 opt-in. Attach the simulated on-board camera
            (``CameraSensorCfg``, RGB only) to the gimbal head for preview /
            replay / future vision tasks.  Off by default so training is
            untouched: mjlab renders cameras per env per step, which is far
            too expensive at 16k training envs.
        obstacles: Batch-3 opt-in. Add the visual-only obstacle field
            (``scene_obstacles.OBSTACLE_FIELD``) to the scene.  Defined near
            the origin, i.e. for environment 0 with ``num_envs == 1``.
    """
    # Actor sees only quantities deployable on S1 (no `base_lin_vel`).
    # Term names stay within mjlab's export vocabulary; functions read the
    # moving `base_link` joints directly rather than stationary `mocap_base`.
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=chassis_ang_vel_b,
            noise=Unoise(n_min=-IMU_ANG_VEL_NOISE, n_max=IMU_ANG_VEL_NOISE),
        ),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    # Critic gets privileged ground-truth body linear velocity.
    critic_terms = {
        "base_lin_vel": ObservationTermCfg(func=chassis_lin_vel_b),
        "base_ang_vel": ObservationTermCfg(func=chassis_ang_vel_b),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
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

    if realism:
        # Batch-2 realism: asymmetric S1 ceilings (see constants.py).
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
    else:
        # Pre-Batch-2 idealised env (A/B comparison only).
        action_clip = {
            "base_x": (-MAX_LIN_VEL_MPS, MAX_LIN_VEL_MPS),
            "base_y": (-MAX_LIN_VEL_MPS, MAX_LIN_VEL_MPS),
            "base_yaw": (-MAX_ANG_VEL_RPS, MAX_ANG_VEL_RPS),
        }
        lateral_eff_range = (1.0, 1.0)
        traction_range = (1.0, 1.0)
        tau_range = (0.0, 0.0)
        delay_max = 0 if play else 2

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

    commands: dict[str, CommandTermCfg] = {
        # S1 subclass: same sampler/lifecycle, but `error_vel_xy/yaw` are
        # measured from chassis joint velocities instead of the (always zero)
        # root-link velocity of the fixed-base model. See common/commands.py.
        "twist": S1UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(3.0, 6.0),
            rel_standing_envs=0.15,
            rel_heading_envs=0.0,
            rel_forward_envs=0.2,
            heading_command=False,
            # Fixed-base model cannot write root velocity directly.
            init_velocity_prob=0.0,
            debug_vis=True,
            ranges=S1UniformVelocityCommandCfg.Ranges(
                lin_vel_x=CMD_LIN_RANGE,
                lin_vel_y=CMD_LIN_RANGE,
                ang_vel_z=CMD_ANG_RANGE,
            ),
        )
    }

    events = {
        "reset_chassis_pos": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.5, 0.5),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=("base_x", "base_y")),
            },
        ),
        "reset_chassis_yaw": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-math.pi, math.pi),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=("base_yaw",)),
            },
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
        # Placeholder domain randomization until Stage-D sysid narrows these.
        events["dr_mass_inertia"] = EventTermCfg(
            mode="startup",
            func=dr.pseudo_inertia,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
                "alpha_range": (-0.07, 0.07),  # ~ +/-15% mass & inertia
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
        "track_linear_velocity": RewardTermCfg(
            func=track_chassis_linear_velocity,
            weight=2.0,
            params={"command_name": "twist", "std": 0.15},
        ),
        "track_angular_velocity": RewardTermCfg(
            func=track_chassis_angular_velocity,
            weight=2.0,
            params={"command_name": "twist", "std": 0.4},
        ),
        "action_rate_l2": RewardTermCfg(
            func=mdp.action_rate_l2,
            weight=-0.05,
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    }

    # Batch-3 vision sandbox (opt-in; defaults keep Batch-1/2 behaviour).
    scene = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_s1_robot_cfg(asset)},
        num_envs=1,
        env_spacing=2.0,
    )
    if camera:
        scene.sensors = (
            CameraSensorCfg(
                name=CAMERA_NAME,
                parent_body=CAMERA_PARENT_BODY,
                pos=CAMERA_POS_IN_HEAD,
                quat=camera_quat_pitch_down(CAMERA_PITCH_DOWN_DEG),
                fovy=camera_fovy_from_diagonal_fov(
                    CAMERA_DIAG_FOV_DEG, CAMERA_WIDTH, CAMERA_HEIGHT
                ),
                width=CAMERA_WIDTH,
                height=CAMERA_HEIGHT,
                data_types=("rgb",),
                use_textures=True,
                use_shadows=False,
            ),
        )
    if obstacles:
        scene.spec_fn = make_obstacle_spec_fn()

    return ManagerBasedRlEnvCfg(
        scene=scene,
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base_link",
            distance=1.6,
            elevation=-25.0,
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
        episode_length_s=60.0 if play else 15.0,
    )
