"""Environment config for ``robomaster.gimbal_track`` (Stage C moving target).

Chassis parked; the 2-axis gimbal tracks a sinusoidally moving 3D target.
Observation groups:

* ``actor`` -- camera RGB when ``vision_actor=True`` (vision student), otherwise
  the privileged low-dim vector (low-dim PPO teacher).
* ``teacher`` -- privileged low-dim vector (joint pos/vel, target angle/error,
  last action). Labels the vision student during distillation.
* ``critic`` -- teacher vector + body velocity (reserved for value learning).

Camera and photometric/geometric DR are reused from the shared vision helpers.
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
from ..vision_avoid_hard.vision_cfg import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    HardDriftCfg,
    build_camera_sensor,
    front_camera_rgb_hard,
)
from .mdp.gimbal_track import (
    align_reward,
    center_bonus,
    gimbal_joint_pos_norm,
    gimbal_joint_vel,
    gimbal_joint_vel_norm,
    limit_penalty,
    precision_penalty,
    reset_track_targets,
    step_track_targets,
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
W_TIME: float = -0.01
VISION_CAMERA_NAME: str = "front_camera"


def _target_spec_fn(spec: mujoco.MjSpec) -> None:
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
        size=(0.14, 0.14, 0.14),
        pos=(0.0, 0.0, 0.0),
        rgba=(1.0, 0.32, 0.08, 1.0),
        contype=0,
        conaffinity=0,
        condim=1,
        group=2,
    )
    body.add_geom(
        name="gimbal_target_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=(0.08, 0.005, 0.005),
        pos=(0.0, 0.0, -0.13),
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
    image_width: int = DEFAULT_IMAGE_WIDTH,
    image_height: int = DEFAULT_IMAGE_HEIGHT,
    drift: HardDriftCfg | None = None,
    vision_actor: bool = False,
) -> ManagerBasedRlEnvCfg:
    if drift is None:
        # Training DR for gimbal_track: photometric robustness stays, but the
        # horizontal mirror is disabled (mirroring the image would flip the
        # ball's side while the absolute yaw label is unchanged -> 12% wrong
        # sign samples) and the geometric jitter is moderated because the task
        # needs ~4 deg absolute pointing precision (translate/rotate/radial
        # noise translate directly into bearing-label noise).
        drift = HardDriftCfg(
            enabled=not play,
            mirror_prob=0.0,
            translate_px=2.0,
            rotate_deg=1.5,
            radial_k1_range=(-0.10, 0.10),
            noise_std=6.0,
        )

    teacher_terms = {
        "joint_pos": ObservationTermCfg(func=gimbal_joint_pos_norm),
        "joint_vel": ObservationTermCfg(func=gimbal_joint_vel),
        "target_angles": ObservationTermCfg(func=target_angles_norm),
        "target_error": ObservationTermCfg(func=target_angle_error),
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
            terms=actor_terms, concatenate_terms=True, enable_corruption=not play
        ),
        "teacher": ObservationGroupCfg(
            terms=teacher_terms, concatenate_terms=True, enable_corruption=not play
        ),
        "critic": ObservationGroupCfg(
            terms=teacher_terms, concatenate_terms=True, enable_corruption=False
        ),
        # Proprioception available on the real S1: the gimbal yaw/pitch joint
        # angles reported by the motor encoders.  The camera is mounted *on* the
        # gimbal, so the image only gives the target's *relative* bearing; a
        # vision student needs these two encoder values to turn a pixel offset
        # into an absolute pointing angle.  Never corrupted (encoder feedback is
        # exact); the vision student stacks it after the CNN latent.
        # v4-vel: the student also gets the gimbal joint-rate reading (real S1
        # encoder feedback is position+velocity).  Without it the memoryless
        # policy can only implement a P law with one control step of delay
        # (~A*omega*dt = 6.6 deg tracking lag); the teacher (which sees
        # joint_vel) leads the target at 2.1 deg.
        # v6-act: also expose the previous commanded gimbal action, which the
        # real S1 controller already knows.  The teacher's privileged vector
        # includes this term; without it the student cannot reproduce the
        # teacher's lead/rate command and BC plateaus near 5.4 deg.
        # Order: [pos_yaw, pos_pitch, vel_yaw, vel_pitch, act_yaw, act_pitch];
        # old proprio_dim=2/4 checkpoints slice the leading dims they expect.
        "proprio": ObservationGroupCfg(
            terms={
                "gimbal_joint_pos": ObservationTermCfg(func=gimbal_joint_pos_norm),
                "gimbal_joint_vel": ObservationTermCfg(func=gimbal_joint_vel_norm),
                "last_action": ObservationTermCfg(func=mdp.last_action),
            },
            concatenate_terms=True,
            enable_corruption=False,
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
            func=reset_track_targets,
            mode="reset",
            params={"play": play, "play_random": play_random},
        ),
        "step_targets": EventTermCfg(func=step_track_targets, mode="step"),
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
        "align": RewardTermCfg(func=align_reward, weight=W_ALIGN),
        "center_bonus": RewardTermCfg(func=center_bonus, weight=W_CENTER),
        "precision_penalty": RewardTermCfg(func=precision_penalty, weight=W_PRECISION),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=W_ACTION_RATE),
        "limit_penalty": RewardTermCfg(func=limit_penalty, weight=W_LIMIT),
        "time_penalty": RewardTermCfg(func=time_penalty, weight=W_TIME),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    }

    sensors = ()
    if vision_actor:
        sensors = (
            build_camera_sensor(
                VISION_CAMERA_NAME, width=image_width, height=image_height
            ),
        )

    scene = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_s1_robot_cfg(asset)},
        num_envs=1,
        env_spacing=4.0,
        extent=3.0,
        spec_fn=_target_spec_fn,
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
        episode_length_s=20.0 if play else 12.0,
    )

