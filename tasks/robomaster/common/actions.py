"""Body-frame planar velocity action for RoboMaster S1.

Why this exists:
  In `robomaster_s1.xml`, `base_x` and `base_y` are world-frame slide joints so
  that rotating `base_yaw` pivots the chassis in place instead of orbiting the
  world origin. Driving those actuators directly with policy outputs would make
  "forward" stay pinned to world +X whenever the robot turns.

  This ActionTerm takes policy commands in the **chassis body frame**
  `(vbx, vby, wz)`, applies optional action delay (Wi-Fi latency), mecanum /
  drive-train realism (Batch 2: ground traction, lateral efficiency, first-order
  motor lag) and deadzone (motor stiction), and rotates `(vbx, vby)` by `R(yaw)`
  into world frame before calling `set_joint_velocity_target`.

Realism terms (all default to off / 1.0 so the legacy idealised env can be
reproduced by passing trivial ranges):
  traction_scale     multiplies vx and vy (ground slip placeholder; the planar
                     model has no wheel-floor contact, so "friction" is
                     expressed as an achieved-speed efficiency).
  lateral_efficiency multiplies vy only (mecanum roller slip: lateral motion is
                     weaker than forward motion).
  tau_s              first-order response time constant applied to the body
                     velocity command (motor + drive-train lag), per env.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class BodyFrameVelocityActionCfg(BaseActionCfg):
    """Configuration for body-frame planar velocity control with optional lag."""

    yaw_joint_name: str = "base_yaw"
    delay_min_lag: int = 0
    delay_max_lag: int = 0
    deadzone_lin: float = 0.0
    deadzone_ang: float = 0.0
    preserve_order: bool = True
    # Batch-2 realism ranges (sampled per env per episode).
    lateral_efficiency_range: tuple[float, float] = (1.0, 1.0)
    traction_range: tuple[float, float] = (1.0, 1.0)
    tau_range_s: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.delay_min_lag < 0 or self.delay_max_lag < self.delay_min_lag:
            raise ValueError(
                f"Invalid delay lag range [{self.delay_min_lag}, {self.delay_max_lag}]."
            )
        if self.deadzone_lin < 0.0 or self.deadzone_ang < 0.0:
            raise ValueError("Deadzone thresholds must be non-negative.")
        for name, (lo, hi) in (
            ("lateral_efficiency_range", self.lateral_efficiency_range),
            ("traction_range", self.traction_range),
            ("tau_range_s", self.tau_range_s),
        ):
            if hi < lo:
                raise ValueError(f"Invalid {name}: ({lo}, {hi}).")
        if not 0.0 < self.lateral_efficiency_range[0]:
            raise ValueError("lateral_efficiency_range must be positive.")
        if not 0.0 < self.traction_range[0]:
            raise ValueError("traction_range must be positive.")
        if self.tau_range_s[0] < 0.0:
            raise ValueError("tau_range_s must be non-negative.")

    def build(self, env: ManagerBasedRlEnv) -> BodyFrameVelocityAction:
        return BodyFrameVelocityAction(self, env)


class BodyFrameVelocityAction(BaseAction):
    """Rotate body-frame `(vbx, vby, wz)` commands into world-frame slide/yaw targets."""

    cfg: BodyFrameVelocityActionCfg

    def __init__(self, cfg: BodyFrameVelocityActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)

        expected = ["base_x", "base_y", "base_yaw"]
        if list(self._target_names) != expected:
            raise ValueError(
                f"BodyFrameVelocityAction requires targets ordered {expected}, "
                f"got {list(self._target_names)}."
            )

        yaw_ids, _ = self._entity.find_joints((cfg.yaw_joint_name,))
        if len(yaw_ids) != 1:
            raise ValueError(
                f"Expected exactly 1 yaw joint matching {cfg.yaw_joint_name!r}, got {yaw_ids}."
            )
        self._yaw_joint_id = int(yaw_ids[0])

        # Delay buffer operates in policy control steps (`step_dt`).
        self._max_lag = int(cfg.delay_max_lag)
        self._buf_len = self._max_lag + 1
        self._cmd_buffer = torch.zeros(
            self.num_envs, self._buf_len, self.action_dim, device=self.device
        )
        self._write_idx = 0
        self._env_lags = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._sample_lags(slice(None))

        # Realism state, sampled per env (constant within an episode).
        self._step_dt = float(env.step_dt)
        self._lateral_eff = torch.ones(self.num_envs, device=self.device)
        self._traction = torch.ones(self.num_envs, device=self.device)
        self._tau = torch.zeros(self.num_envs, device=self.device)
        self._lag_state = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._sample_dynamics(slice(None))

    def _sample_lags(self, env_ids: torch.Tensor | slice) -> None:
        if self._max_lag == 0:
            self._env_lags[env_ids] = 0
            return
        n = self.num_envs if isinstance(env_ids, slice) else int(env_ids.shape[0])
        self._env_lags[env_ids] = torch.randint(
            self.cfg.delay_min_lag,
            self._max_lag + 1,
            (n,),
            device=self.device,
            dtype=torch.long,
        )

    def _sample_dynamics(self, env_ids: torch.Tensor | slice) -> None:
        n = self.num_envs if isinstance(env_ids, slice) else int(env_ids.shape[0])

        def sample(bounds: tuple[float, float]) -> torch.Tensor:
            lo, hi = float(bounds[0]), float(bounds[1])
            if hi <= lo:
                return torch.full((n,), lo, device=self.device)
            return torch.rand(n, device=self.device) * (hi - lo) + lo

        self._lateral_eff[env_ids] = sample(self.cfg.lateral_efficiency_range)
        self._traction[env_ids] = sample(self.cfg.traction_range)
        self._tau[env_ids] = sample(self.cfg.tau_range_s)

    def _apply_deadzone(self, cmd_b: torch.Tensor) -> torch.Tensor:
        if self.cfg.deadzone_lin <= 0.0 and self.cfg.deadzone_ang <= 0.0:
            return cmd_b
        out = cmd_b.clone()
        if self.cfg.deadzone_lin > 0.0:
            out[:, :2] = torch.where(
                out[:, :2].abs() < self.cfg.deadzone_lin,
                torch.zeros_like(out[:, :2]),
                out[:, :2],
            )
        if self.cfg.deadzone_ang > 0.0:
            out[:, 2] = torch.where(
                out[:, 2].abs() < self.cfg.deadzone_ang,
                torch.zeros_like(out[:, 2]),
                out[:, 2],
            )
        return out

    def process_actions(self, actions: torch.Tensor) -> None:
        # Scale, offset and clip in the body frame first.
        super().process_actions(actions)

        # Batch-2 realism: ground traction (both linear axes), mecanum lateral
        # efficiency (vy only), then first-order drive-train lag.
        target = self._processed_actions
        body_cmd = torch.empty_like(target)
        body_cmd[:, 0] = target[:, 0] * self._traction
        body_cmd[:, 1] = target[:, 1] * self._traction * self._lateral_eff
        body_cmd[:, 2] = target[:, 2]
        alpha = (self._step_dt / (self._tau + self._step_dt)).unsqueeze(-1)
        self._lag_state = self._lag_state + alpha * (body_cmd - self._lag_state)

        self._write_idx = (self._write_idx + 1) % self._buf_len
        self._cmd_buffer[:, self._write_idx, :] = self._lag_state

    def apply_actions(self) -> None:
        if self._max_lag > 0:
            read_idx = (self._write_idx - self._env_lags) % self._buf_len
            env_idx = torch.arange(self.num_envs, device=self.device)
            cmd_b = self._cmd_buffer[env_idx, read_idx, :]
        else:
            cmd_b = self._lag_state

        cmd_b = self._apply_deadzone(cmd_b)

        yaw = self._entity.data.joint_pos[:, self._yaw_joint_id]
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

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        idx = slice(None) if env_ids is None else env_ids
        self._cmd_buffer[idx] = 0.0
        self._lag_state[idx] = 0.0
        self._sample_lags(idx)
        self._sample_dynamics(idx)


__all__ = ["BodyFrameVelocityAction", "BodyFrameVelocityActionCfg"]