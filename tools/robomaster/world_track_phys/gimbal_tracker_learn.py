"""WS2 additive module: learned gimbal tracker with feature observation, motion
prediction, re-acquisition and online residual adaptation.

This file is purely additive: ``gimbal_model`` / ``gimbal_vision`` /
``gimbal_control`` are imported only for constants and interface compatibility,
and are never modified.

Pipeline per control step (50 Hz, dt = CONTROL_DT):

  1. Feature observation from a ``gimbal_vision.Detection``-compatible object:
     pixel error, scale proxy, silhouette descriptors (circularity, aspect,
     solidity, extent), color (mean RGB) and shape class code.
  2. Two-axis constant-velocity Kalman filter over camera-frame bearing angles
     (yaw, pitch) and their rates; produces an angular-velocity feedforward.
  3. Bearing PD feedback (same gains / sign convention as ``gimbal_control.PDTracker``)
     plus the filter feedforward.
  4. Online residual adaptation: a per-axis linear correction learned by
     recursive least squares (RLS) on the feedforward residual, with explicit
     weight clipping, command limiting and update gating for stability.
  5. Re-acquisition state machine: on detection loss the filter keeps
     propagating, the association gate relaxes, and after a short grace period
     a rosette scan searches the field of view; appearance (color) consistency
     gates every candidate.

Implementation constraints:
  * Pure NumPy. No torch, no mujoco, no cv2 import.
  * Runtime-measurable inputs only (detection + proprioception); privileged
    ground truth is never required.
  * The public contract matches ``PDTracker`` / ``LearnedTracker``:
    ``reset()`` and ``act(det, proprio) -> np.ndarray([yaw, pitch], rad/s)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Camera / joint constants mirror gimbal_model. Imports are optional so this
# module can be unit-tested in a stripped-down environment; the fallbacks below
# keep the exact physical values used in the simulator.
try:  # pragma: no cover - exercised together with the real model package
    from gimbal_model import (  # type: ignore
        CAM_H, CAM_W, FOVY_DEG, OMEGA_MAX, PITCH_MAX, PITCH_MIN, YAW_LIM,
    )
except Exception:  # pragma: no cover
    CAM_W, CAM_H, FOVY_DEG = 480, 360, 58.0
    OMEGA_MAX = 6.0
    PITCH_MIN, PITCH_MAX = -0.62, 0.78
    YAW_LIM = 2.79

TAN_V = math.tan(math.radians(FOVY_DEG) / 2.0)
TAN_H = TAN_V * CAM_W / CAM_H

# Number of feature channels reported in FeatureObservation.
FEATURE_DIM = 12

# Shape-class encoding used in the feature vector.
_SHAPE_CODE = {"sphere": 0.0, "box": 1.0, "cylinder": 2.0, "unknown": 0.5}


# --------------------------------------------------------------------------- #
# Feature observation
# --------------------------------------------------------------------------- #
@dataclass
class FeatureObservation:
    """Normalized target features extracted from one detection.

    Attributes:
        found: whether a detection was present this step.
        pixel: normalized pixel error (ex, ey), image-center origin, +/-1.
        scale: sqrt(area)/W, a distance/size proxy.
        silhouette: (circularity, aspect/3, solidity, extent).
        color: mean RGB in 0..1.
        shape_class: raw rule-based class string from the detector.
        confidence: detector confidence in 0..1.
        appearance_sim: cosine similarity to the enrolled appearance template.
        vector: flat feature vector of length FEATURE_DIM.
    """

    found: bool = False
    pixel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scale: float = 0.0
    silhouette: np.ndarray = field(default_factory=lambda: np.zeros(4))
    color: np.ndarray = field(default_factory=lambda: np.zeros(3))
    shape_class: str = "unknown"
    confidence: float = 0.0
    appearance_sim: float = 1.0
    vector: np.ndarray = field(default_factory=lambda: np.zeros(FEATURE_DIM))


def detector_to_observation(det) -> FeatureObservation:
    """Convert a ``Detection``-like object into a ``FeatureObservation``.

    The detector contract (see ``gimbal_vision.Detection``) requires:
    ``found, cx, cy, area, circularity, aspect, solidity, extent,
    shape_class, confidence, mean_rgb``. Any object exposing those attributes
    works; missing optional fields fall back to neutral values.
    """
    obs = FeatureObservation()
    if not getattr(det, "found", False):
        return obs

    cx = float(getattr(det, "cx", CAM_W / 2))
    cy = float(getattr(det, "cy", CAM_H / 2))
    area = float(getattr(det, "area", 0.0))

    obs.found = True
    obs.pixel = np.array(
        [(cx - CAM_W / 2) / (CAM_W / 2), (cy - CAM_H / 2) / (CAM_H / 2)],
        dtype=np.float64,
    )
    obs.scale = math.sqrt(max(area, 0.0)) / CAM_W
    obs.silhouette = np.array([
        float(getattr(det, "circularity", 0.0)),
        float(getattr(det, "aspect", 1.0)) / 3.0,
        float(getattr(det, "solidity", 0.0)),
        float(getattr(det, "extent", 0.0)),
    ], dtype=np.float64)
    rgb = getattr(det, "mean_rgb", (0.0, 0.0, 0.0))
    obs.color = np.clip(np.asarray(rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    obs.shape_class = str(getattr(det, "shape_class", "unknown"))
    obs.confidence = float(getattr(det, "confidence", 0.0))

    code = _SHAPE_CODE.get(obs.shape_class, 0.5)
    obs.vector = np.array([
        obs.pixel[0], obs.pixel[1],
        obs.scale,
        obs.silhouette[0], obs.silhouette[1], obs.silhouette[2], obs.silhouette[3],
        obs.color[0], obs.color[1], obs.color[2],
        obs.confidence, code,
    ], dtype=np.float64)
    return obs


# --------------------------------------------------------------------------- #
# Two-axis constant-velocity Kalman filter (camera-frame bearing)
# --------------------------------------------------------------------------- #
class BearingKalman:
    """Constant-velocity filter over [yaw, pitch, yaw_rate, pitch_rate].

    State in camera-frame bearing angles (rad) and bearing rates (rad/s).
    Measurements are bearing angles derived from the pixel detection.
    """

    def __init__(self, dt: float, q_pos: float = 1.0e-4, q_vel: float = 1.0e-3,
                 r_meas: float = 6.0e-4) -> None:
        self.dt = dt
        self.x = np.zeros(4)
        self.P = np.diag([0.5, 0.5, 1.0, 1.0])
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.r_meas = r_meas
        self.last_meas: np.ndarray | None = None

    def reset(self, bearing: np.ndarray | None = None) -> None:
        self.x = np.zeros(4) if bearing is None else np.array(
            [bearing[0], bearing[1], 0.0, 0.0])
        self.P = np.diag([0.5, 0.5, 1.0, 1.0])
        self.last_meas = None

    def _F(self) -> np.ndarray:
        dt = self.dt
        return np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

    def predict(self) -> None:
        F = self._F()
        self.x = F @ self.x
        Q = np.diag([self.q_pos, self.q_pos, self.q_vel, self.q_vel])
        self.P = F @ self.P @ F.T + Q

    def gate_distance(self, z: np.ndarray) -> float:
        """Mahalanobis distance of measurement z vs predicted bearing."""
        dz = z - self.x[:2]
        S = self.P[:2, :2] + self.r_meas * np.eye(2)
        return float(dz @ np.linalg.solve(S, dz))

    def update(self, z: np.ndarray) -> None:
        H = np.array([[1.0, 0.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0, 0.0]])
        S = H @ self.P @ H.T + self.r_meas * np.eye(2)
        K = self.P @ H.T @ np.linalg.inv(S)
        dz = z - H @ self.x
        self.x = self.x + K @ dz
        self.P = (np.eye(4) - K @ H) @ self.P
        self.last_meas = z.copy()

    @property
    def bearing(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def rate(self) -> np.ndarray:
        return self.x[2:4].copy()


# --------------------------------------------------------------------------- #
# Online residual adaptation (RLS)
# --------------------------------------------------------------------------- #
class ResidualAdapter:
    """Per-axis linear feedforward correction learned by RLS.

    Model: ``delta_u = W @ phi`` for each axis, where the regressor ``phi``
    carries bearing error, filter rate, scale and appearance consistency.
    The target is the feedforward residual observed from the tracker.

    Stability safeguards:
      * weights row-norm clipped to ``w_max``;
      * correction clipped to +/- ``delta_clip``;
      * updates gated on detection confidence, non-lost state and a bounded
        residual;
      * forgetting factor in (0, 1), covariance floor to avoid divergence.
    """

    def __init__(self, regressor_dim: int, dt: float,
                 forgetting: float = 0.97, w_max: float = 1.0,
                 delta_clip: float = 0.6, conf_min: float = 0.30,
                 resid_max: float = 2.0) -> None:
        self.dim = regressor_dim
        self.lam = float(np.clip(forgetting, 0.90, 1.0))
        self.w_max = w_max
        self.delta_clip = delta_clip
        self.conf_min = conf_min
        self.resid_max = resid_max
        self.W = np.zeros((2, regressor_dim))
        self.P = np.eye(regressor_dim) * 10.0
        self.updates = 0
        self.clipped_steps = 0

    def reset(self) -> None:
        self.W = np.zeros((2, self.dim))
        self.P = np.eye(self.dim) * 10.0
        self.updates = 0
        self.clipped_steps = 0

    def _phi(self, obs: FeatureObservation, bearing_err: np.ndarray,
             rate: np.ndarray) -> np.ndarray:
        return np.array([
            bearing_err[0], bearing_err[1],
            rate[0], rate[1],
            obs.scale, obs.appearance_sim,
        ], dtype=np.float64)

    def correct(self, obs: FeatureObservation, bearing_err: np.ndarray,
                rate: np.ndarray, resid_target: np.ndarray) -> np.ndarray:
        """Return the per-axis correction delta_u (rad/s).

        ``resid_target`` is the observed feedforward residual per axis; the RLS
        learns to reproduce it from the regressor.
        """
        phi = self._phi(obs, bearing_err, rate)
        delta = self.W @ phi

        allow = (obs.found and obs.confidence >= self.conf_min
                 and np.all(np.abs(resid_target) <= self.resid_max))
        if allow:
            lam = self.lam
            Pphi = self.P @ phi
            denom = lam + float(phi @ Pphi)
            K = Pphi / denom
            err = resid_target - self.W @ phi
            self.W = self.W + np.outer(err, K)
            # Row-norm clipping (stability limit on weight magnitude).
            for i in range(2):
                n = float(np.linalg.norm(self.W[i]))
                if n > self.w_max:
                    self.W[i] *= self.w_max / n
            self.P = (self.P - np.outer(K, Pphi)) / lam
            # Covariance floor: keep diagonal away from zero so adaptation can
            # resume after a calm stretch.
            self.P = 0.5 * (self.P + self.P.T)
            diag = np.clip(np.diag(self.P), 1e-3, 1e3)
            np.fill_diagonal(self.P, diag)
            self.updates += 1

        delta = np.clip(delta, -self.delta_clip, self.delta_clip)
        if np.any(np.abs(delta) >= self.delta_clip - 1e-6):
            self.clipped_steps += 1
        return delta

    def diagnostics(self) -> dict:
        return {
            "rls_updates": self.updates,
            "rls_clipped_steps": self.clipped_steps,
            "weight_row_norm": [float(np.linalg.norm(self.W[i])) for i in range(2)],
            "weight_bound": self.w_max,
        }


# --------------------------------------------------------------------------- #
# Re-acquisition state machine
# --------------------------------------------------------------------------- #
class ReacquireState:
    """Tracks association state and drives a rosette scan after loss.

    States:
      * ``track``: a consistent detection is being followed.
      * ``lost``: detection missing; filter prediction and relaxed gate in use.
      * ``scan``: grace period elapsed; gimbal follows a search rosette.
    """

    TRACK, LOST, SCAN = "track", "lost", "scan"

    def __init__(self, grace_steps: int = 12, gate0_px: float = 135.0,
                 gate_max_px: float = 260.0, scan_amp_yaw: float = 0.55,
                 scan_amp_pitch: float = 0.28, scan_hz: float = 0.9) -> None:
        self.state = self.TRACK
        self.lost_steps = 0
        self.grace_steps = grace_steps
        self.gate0 = gate0_px
        self.gate_max = gate_max_px
        self.scan_amp_yaw = scan_amp_yaw
        self.scan_amp_pitch = scan_amp_pitch
        self.scan_hz = scan_hz
        self.scan_t = 0.0

    def reset(self) -> None:
        self.state = self.TRACK
        self.lost_steps = 0
        self.scan_t = 0.0

    def register_found(self) -> None:
        self.state = self.TRACK
        self.lost_steps = 0

    def register_lost(self) -> None:
        self.lost_steps += 1
        self.state = self.SCAN if self.lost_steps > self.grace_steps else self.LOST

    @property
    def gate_px(self) -> float:
        if self.state == self.TRACK:
            return self.gate0
        relax = 1.0 + 0.22 * self.lost_steps
        return min(self.gate_max, self.gate0 * relax)

    def scan_command(self, dt: float) -> np.ndarray:
        """Rosette search velocity command [yaw, pitch] during scan state."""
        self.scan_t += dt
        w = 2.0 * math.pi * self.scan_hz
        yaw = self.scan_amp_yaw * math.sin(w * self.scan_t)
        pitch = self.scan_amp_pitch * math.sin(2.0 * w * self.scan_t)
        return np.array([yaw, pitch], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Main tracker
# --------------------------------------------------------------------------- #
class LearnedGimbalTracker:
    """Vision tracker with Kalman feedforward, RLS residual adaptation and
    re-acquisition. Interface-compatible with ``gimbal_control.PDTracker``.

    Args:
        kp: bearing proportional gain (1/s), mirroring the PD baseline.
        kd: bearing derivative gain (s), mirroring the PD baseline.
        dt: control period (s), normally CONTROL_DT.
        ff_gain: base feedforward gain on the filter-estimated target rate.
        appearance_learn: whether the enrolled color template adapts slowly.
    """

    def __init__(self, kp: float = 10.0, kd: float = 0.12, dt: float = 0.02,
                 ff_gain: float = 1.0, appearance_learn: bool = True) -> None:
        self.kp = kp
        self.kd = kd
        self.dt = dt
        self.ff_gain = ff_gain
        self.appearance_learn = appearance_learn

        self.kf = BearingKalman(dt)
        # Regressor: [bearing_err_y, bearing_err_p, rate_y, rate_p, scale, appearance].
        self.adapter = ResidualAdapter(regressor_dim=6, dt=dt)
        self.reacq = ReacquireState()

        self.template_rgb: np.ndarray | None = None
        self._prev_meas: np.ndarray | None = None
        self._deriv = np.zeros(2)
        self.prev_cmd = np.zeros(2)
        self.step_count = 0
        self._last_obs = FeatureObservation()
        self._warm = False

    # -- lifecycle ---------------------------------------------------------- #
    def reset(self) -> None:
        self.kf.reset()
        self.adapter.reset()
        self.reacq.reset()
        self.template_rgb = None
        self._prev_meas = None
        self._deriv = np.zeros(2)
        self.prev_cmd = np.zeros(2)
        self.step_count = 0
        self._last_obs = FeatureObservation()
        self._warm = False

    # -- helpers ------------------------------------------------------------ #
    @staticmethod
    def _pixel_to_bearing(obs: FeatureObservation) -> np.ndarray:
        """Camera-frame bearing angles [yaw, pitch] from normalized pixel error.

        Convention matches gimbal_model.gt_pixel / gimbal_control:
        pixel right (ex>0) corresponds to a negative yaw bearing; pixel down
        (ey>0) to a positive pitch bearing.
        """
        return np.array([-obs.pixel[0] * TAN_H, obs.pixel[1] * TAN_V],
                        dtype=np.float64)

    def _appearance_sim(self, obs: FeatureObservation) -> float:
        if self.template_rgb is None:
            if obs.found:
                self.template_rgb = obs.color.copy()
            return 1.0
        a = self.template_rgb
        b = obs.color
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))

    def _association_ok(self, obs: FeatureObservation, bearing: np.ndarray) -> bool:
        """Gate detection by Mahalanobis distance and appearance consistency."""
        if not obs.found:
            return False
        md = self.kf.gate_distance(bearing)
        # Relaxed chi-square threshold when lost; tighter while tracking.
        thr = 12.0 if self.reacq.state != ReacquireState.TRACK else 6.0
        if md > thr:
            return False
        if obs.appearance_sim < 0.35:
            return False
        return True

    # -- main contract ------------------------------------------------------- #
    def act(self, det, proprio: np.ndarray) -> np.ndarray:
        """One control step.

        Args:
            det: ``Detection``-like object (found flag, pixel center, features).
            proprio: measurable gimbal state [yaw, pitch, yaw_v, pitch_v].

        Returns:
            2-dim joint-velocity command [yaw, pitch] in rad/s, clipped to
            +/- OMEGA_MAX.
        """
        obs = detector_to_observation(det)
        obs.appearance_sim = self._appearance_sim(obs)
        self._last_obs = obs

        q = np.asarray(proprio[:2], dtype=np.float64)
        qv = np.asarray(proprio[2:4], dtype=np.float64)

        # Kalman prediction always runs (also during loss, to propagate motion).
        self.kf.predict()

        # Camera-frame bearing from the pixel detection; convert to world frame
        # (world bearing = joint angle + camera bearing).
        cam_bearing = self._pixel_to_bearing(obs)
        world_meas = q + cam_bearing
        associated = self._association_ok(obs, world_meas) if obs.found else False

        if associated:
            if not self._warm:
                # Warm start: seed filter bearing from the first detection so the
                # initial velocity estimate does not spike.
                self.kf.reset(world_meas)
                self._warm = True
            else:
                self.kf.update(world_meas)
            self.reacq.register_found()
            # Appearance template: slow follow of the enrolled target color.
            if self.appearance_learn and self.template_rgb is not None:
                self.template_rgb = 0.985 * self.template_rgb + 0.015 * obs.color
            # Error derivative (EMA), mirroring TrackerState.update_err.
            if self._prev_meas is not None:
                raw = (world_meas - self._prev_meas) / self.dt
                self._deriv = 0.4 * raw + 0.6 * self._deriv
            self._prev_meas = world_meas.copy()
        else:
            self.reacq.register_lost()
            self._deriv *= 0.5

        rate = self.kf.rate
        # Clamp the estimated rate used for feedback / feedforward to avoid a
        # filter transient saturating the gimbal.
        rate_ctrl = np.clip(rate, -2.0, 2.0)
        bearing_w = self.kf.bearing
        err = bearing_w - q

        # --- PD feedback in world bearing (negative feedback) --- #
        # cmd = kp * bearing_error + kd * (target_rate - gimbal_rate)
        feedback = self.kp * err + self.kd * (rate_ctrl - qv)

        # --- Kalman feedforward (target bearing rate) --- #
        ff = self.ff_gain * rate_ctrl

        # --- RLS residual adaptation --- #
        # The adapter compensates the residual between the rate the target
        # actually needs and the nominal feedforward already applied.
        resid_target = rate_ctrl - ff
        delta = self.adapter.correct(obs, err, rate_ctrl, resid_target)

        if self.reacq.state == ReacquireState.SCAN:
            # Rosette search overrides tracking; keep a weak center bias so the
            # scan does not drift to the joint limits.
            scan = self.reacq.scan_command(self.dt)
            cmd = scan + 0.25 * feedback
        else:
            cmd = feedback + ff + delta

        # Joint-limit soft brake: damp velocity when near yaw/pitch bounds.
        if q[0] >= YAW_LIM - 0.10 and cmd[0] > 0.0:
            cmd[0] *= 0.3
        if q[0] <= -YAW_LIM + 0.10 and cmd[0] < 0.0:
            cmd[0] *= 0.3
        if q[1] >= PITCH_MAX - 0.08 and cmd[1] > 0.0:
            cmd[1] *= 0.3
        if q[1] <= PITCH_MIN + 0.08 and cmd[1] < 0.0:
            cmd[1] *= 0.3

        cmd = np.clip(cmd, -OMEGA_MAX, OMEGA_MAX)
        self.prev_cmd = cmd
        self.step_count += 1
        return cmd

    # -- introspection -------------------------------------------------------- #
    def diagnostics(self) -> dict:
        d = self.adapter.diagnostics()
        d.update({
            "state": self.reacq.state,
            "lost_steps": self.reacq.lost_steps,
            "gate_px": self.reacq.gate_px,
            "filter_bearing": self.kf.bearing.tolist(),
            "filter_rate": self.kf.rate.tolist(),
            "step_count": self.step_count,
        })
        return d

    def observation(self) -> FeatureObservation:
        """Latest feature observation (for logging / MCP inspection)."""
        return self._last_obs if hasattr(self, "_last_obs") else FeatureObservation()


__all__ = [
    "FEATURE_DIM", "BearingKalman", "FeatureObservation", "LearnedGimbalTracker",
    "ReacquireState", "ResidualAdapter", "detector_to_observation",
]
