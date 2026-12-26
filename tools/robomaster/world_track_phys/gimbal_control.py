"""Gimbal velocity trackers: PD baseline, learned DAgger student, privileged expert.

All controllers share the same contract: pixel detection + measurable proprio ->
2-dim joint-velocity command [yaw, pitch] rad/s, clamped to +/-OMEGA_MAX. The
privileged expert (ground-truth target pos/vel) is only used to generate DAgger
labels; it never runs at evaluation time.

Observation layout (OBS_DIM=15, all runtime-measurable):
  [0:2]   normalized pixel error ex, ey (image center origin, +/-1 at edges)
  [2:4]   EMA derivative of the normalized error (1/s)
  [4]     sqrt(area_px)/W  (scale/distance proxy)
  [5:8]   circularity, aspect/3, solidity (shape features)
  [8]     lost flag
  [9:13]  yaw/YAW_LIM, pitch/0.7, yaw_v/OMEGA_MAX, pitch_v/OMEGA_MAX
  [13:15] previous command / OMEGA_MAX
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from gimbal_model import CAM_H, CAM_W, FOVY_DEG, OMEGA_MAX, YAW_LIM
from phys_models import RunningNorm

OBS_DIM = 15
ACT_DIM = 2
TAN_V = math.tan(math.radians(FOVY_DEG) / 2)          # normalized ey -> rad
TAN_H = TAN_V * CAM_W / CAM_H                          # normalized ex -> rad
DERIV_ALPHA = 0.4                                      # EMA on error derivative


class TrackerState:
    """Per-episode filter state shared by PD and learned trackers."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev_err: np.ndarray | None = None
        self.deriv = np.zeros(2, dtype=np.float64)
        self.prev_act = np.zeros(2, dtype=np.float64)
        self.lost_steps = 0

    def update_err(self, det, dt: float) -> np.ndarray:
        if det.found:
            err = np.array([(det.cx - CAM_W / 2) / (CAM_W / 2),
                            (det.cy - CAM_H / 2) / (CAM_H / 2)], dtype=np.float64)
            self.lost_steps = 0
        else:
            err = np.zeros(2, dtype=np.float64)
            self.lost_steps += 1
        if self.prev_err is not None and det.found:
            raw = (err - self.prev_err) / dt
            self.deriv = DERIV_ALPHA * raw + (1 - DERIV_ALPHA) * self.deriv
        elif not det.found:
            self.deriv *= 0.5
        self.prev_err = err if det.found else self.prev_err
        return err


def build_obs(det, err: np.ndarray, state: TrackerState, proprio: np.ndarray) -> np.ndarray:
    area_scale = math.sqrt(det.area) / CAM_W if det.found else 0.0
    return np.array([
        err[0], err[1],
        float(state.deriv[0]), float(state.deriv[1]),
        area_scale,
        det.circularity, det.aspect / 3.0, det.solidity,
        0.0 if det.found else 1.0,
        proprio[0] / YAW_LIM,
        proprio[1] / 0.7,
        proprio[2] / OMEGA_MAX,
        proprio[3] / OMEGA_MAX,
        state.prev_act[0] / OMEGA_MAX,
        state.prev_act[1] / OMEGA_MAX,
    ], dtype=np.float32)


class PDTracker:
    """Vision PD baseline: pixel error -> joint velocity, no feedforward.

    Gains tuned on training-seed rollouts (see gimbal_report.json / probe notes):
    kp=10 1/s, kd=0.12 s on angle-equivalent error.
    """

    def __init__(self, kp: float = 10.0, kd: float = 0.12, dt: float = 0.02) -> None:
        self.kp = kp
        self.kd = kd
        self.dt = dt
        self.state = TrackerState()

    def reset(self) -> None:
        self.state.reset()

    def act(self, det, proprio: np.ndarray) -> np.ndarray:
        err = self.state.update_err(det, self.dt)
        if not det.found:
            cmd = np.zeros(2, dtype=np.float64)
        else:
            ang = np.array([err[0] * TAN_H, err[1] * TAN_V])
            dang = self.state.deriv * np.array([TAN_H, TAN_V])
            yaw = -(self.kp * ang[0] + self.kd * dang[0])
            pitch = self.kp * ang[1] + self.kd * dang[1]
            cmd = np.array([yaw, pitch], dtype=np.float64)
        cmd = np.clip(cmd, -OMEGA_MAX, OMEGA_MAX)
        self.state.prev_act = cmd
        return cmd


class GimbalTrackerNet(nn.Module):
    """Small MLP velocity policy distilled from the privileged expert via DAgger."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden: tuple = (128, 128),
                 omega_max: float = OMEGA_MAX) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.omega_max = omega_max
        layers: list[nn.Module] = []
        d = obs_dim
        for h in hidden:
            layers.extend([nn.Linear(d, h), nn.ELU()])
            d = h
        layers.append(nn.Linear(d, ACT_DIM))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.omega_max * torch.tanh(self.net(self.obs_norm(obs)))

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs)


class LearnedTracker:
    """Runtime wrapper: detection + proprio -> observation -> MLP velocity command."""

    def __init__(self, net: GimbalTrackerNet, device: str = "cpu", dt: float = 0.02) -> None:
        self.net = net.eval().to(device)
        self.device = torch.device(device)
        self.dt = dt
        self.state = TrackerState()

    def reset(self) -> None:
        self.state.reset()

    def act(self, det, proprio: np.ndarray) -> np.ndarray:
        err = self.state.update_err(det, self.dt)
        obs = build_obs(det, err, self.state, proprio)
        with torch.no_grad():
            cmd = self.net.act_deterministic(
                torch.from_numpy(obs).unsqueeze(0).to(self.device))[0].cpu().numpy()
        cmd = np.clip(cmd.astype(np.float64), -OMEGA_MAX, OMEGA_MAX)
        self.state.prev_act = cmd
        return cmd


def expert_action(env, kp: float = 8.0) -> np.ndarray:
    """Privileged oracle: world-frame bearing PD + analytic target-velocity feedforward.

    Used only as the DAgger label source. The chassis is static, so yaw bearing is
    measured about world Z and pitch about the horizontal line of sight.
    """
    pos, vel = env.target_state()
    cam_pos, _ = env.cam_pose()
    rel = pos - cam_pos
    horiz = max(1e-6, math.hypot(rel[0], rel[1]))
    yaw_b = math.atan2(rel[1], rel[0])
    pitch_b = -math.atan2(rel[2], horiz)
    dyaw = (rel[0] * vel[1] - rel[1] * vel[0]) / (horiz * horiz)
    dhoriz = (rel[0] * vel[0] + rel[1] * vel[1]) / horiz
    dpitch = -(vel[2] * horiz - rel[2] * dhoriz) / (horiz * horiz + rel[2] * rel[2])
    yaw_q = float(env.data.qpos[env._yaw_qadr])
    pitch_q = float(env.data.qpos[env._pitch_qadr])
    dyaw_err = (yaw_b - yaw_q + math.pi) % (2 * math.pi) - math.pi
    cmd = np.array([kp * dyaw_err + dyaw, kp * (pitch_b - pitch_q) + dpitch])
    return np.clip(cmd, -OMEGA_MAX, OMEGA_MAX)


__all__ = [
    "ACT_DIM", "GimbalTrackerNet", "LearnedTracker", "OBS_DIM", "PDTracker",
    "TrackerState", "build_obs", "expert_action",
]
