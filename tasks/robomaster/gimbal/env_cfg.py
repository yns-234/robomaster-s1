"""Environment config for ``robomaster.gimbal`` (Stage A: static pointing).

Task: the S1 chassis stays parked; the 2-axis gimbal must point at a randomly
sampled static 3D target.  Only ``gimbal_yaw`` / ``gimbal_pitch`` are actuated.

* Targets: distance 1.2-3.0 m; yaw up to +/-240 deg (inside the +/-250 deg
  control range), pitch inside -20..+35 deg control range.  A curriculum ramps
  the target range from a small cone to the full envelope over the first
  episodes.
* Observations (actor = critic, 10-d): normalised joint pos (2), joint vel (2),
  desired target angles (2), normalised target angle error (2), last action (2).
* Rewards: Gaussian alignment, precision penalty, centre bonus, action
  smoothness, boundary penalty, small time penalty, one-shot success bonus.
* Success: both axes within 2 deg for 3 consecutive steps -> early stop.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from ..common.constants import (
    GIMBAL_JOINTS,
    SIM_DECIMATION,
    SIM_TIMESTEP_S,
    get_s1_robot_cfg,
)
from ..common.mdp.gimbal import GimbalPositionActionCfg
from .mdp.gimbal import (
    align_reward,
    center_bonus,
    gimbal_joint_pos_norm,
    gimbal_joint_vel,
    limit_penalty,
    precision_penalty,
    reset_gimbal_targets,
    success_bonus,
    success_reached,
    target_angle_error,
    target_angles_norm,
    time_penalty,
)

# Reward weights (framework scales dense terms by control dt = 0.05 s).
W_ALIGN: float = 5.0
W_CENTER: float = 3.0
W_PRECISION: float = -16.0
W_ACTION_RATE: float = -0.05
W_LIMIT: float = -0.5
W_TIME: float = -0.015
W_SUCCESS: float = 600.0

#: Alignment Gaussian widths (rad); tightened so the dense reward rewards
#: finishing inside the 2 deg success cone, not just roughly facing the target.
SIGMA_YAW: float = 0.06
SIGMA_PITCH: float = 0.05


def _target_spec_fn(spec: mujoco.MjSpec) -> None:
    """Add the visual-only target body (3 slide joints + bright sphere)."""
    body = spec.worldbody.add_body(name="gimbal_target_body")
    for axis, name in zip(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ("gimbal_target_tx", "gimbal_target_ty", "gimbal_target_tz"),
    ):
        joint = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE)
        joint.axis = np.asarray(axis, dtype=float).reshape(3, 1)
        joint.limited = False
    body.add_geom(
        name="gimbal_target_sphere",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(0.09, 0.09, 0.09),
        pos=(0.0, 0.0, 0.0),
        rgba=(1.0, 0.32, 0.08, 1.0),
        contype=0,
        conaffinity=0,
        condim=1,
        group=2,
    )
    # Ground-projection marker so the target is visible even when elevated.
    body.add_geom(
        name="gimbal_target_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=(0.05, 0.005, 0.005),
        pos=(0.0, 0.0, -0.075),
        rgba=(1.0, 0.32, 0.08, 0.6),
        contype=0,
        conaffinity=0,
        condim=1,
        group=2,
    )


def env_cfg(
    asset: Path | None = None,
    play: bool = False,
    play_random: bool = False,
) -> ManagerBasedRlEnvCfg:
    actor_terms = {
        "joint_pos": ObservationTermCfg(func=gimbal_joint_pos_norm),
        "joint_vel": ObservationTermCfg(func=gimbal_joint_vel),
        "target_angles": ObservationTermCfg(func=target_angles_norm),
        "target_error": ObservationTermCfg(func=target_angle_error),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }
    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms, concatenate_terms=True, enable_corruption=not play
        ),
        "critic": ObservationGroupCfg(
            terms=actor_terms, concatenate_terms=True, enable_corruption=False
        ),
    }

    actions: dict[str, ActionTermCfg] = {
        "gimbal_pos": GimbalPositionActionCfg(
            entity_name="robot",
            actuator_names=GIMBAL_JOINTS,
            preserve_order=True,
        )
    }

    events = {
        "reset_targets": EventTermCfg(
            func=reset_gimbal_targets,
            mode="reset",
            params={"play": play, "play_random": play_random},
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

    rewards = {
        "align": RewardTermCfg(
            func=align_reward,
            weight=W_ALIGN,
            params={"sigma_yaw": SIGMA_YAW, "sigma_pitch": SIGMA_PITCH},
        ),
        "center_bonus": RewardTermCfg(func=center_bonus, weight=W_CENTER),
        "precision_penalty": RewardTermCfg(func=precision_penalty, weight=W_PRECISION),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=W_ACTION_RATE),
        "limit_penalty": RewardTermCfg(func=limit_penalty, weight=W_LIMIT),
        "time_penalty": RewardTermCfg(func=time_penalty, weight=W_TIME),
        "success_bonus": RewardTermCfg(func=success_bonus, weight=W_SUCCESS),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "success": TerminationTermCfg(func=success_reached, time_out=False),
    }

    scene = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_s1_robot_cfg(asset)},
        num_envs=1,
        env_spacing=4.0,
        extent=3.0,
        spec_fn=_target_spec_fn,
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
            distance=3.6,
            elevation=-32.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            nconmax=8,
            njmax=128,
            mujoco=MujocoCfg(
                timestep=SIM_TIMESTEP_S, iterations=4, ls_iterations=8
            ),
        ),
        decimation=SIM_DECIMATION,
        episode_length_s=20.0 if play else 8.0,
    )
