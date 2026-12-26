"""Realistic wheel-motor dynamics for the S1 v5 drive (WS1).

The clean pipeline commands ideal wheel speeds directly (ctrl = target). Real motors have
electromechanical lag, torque/accel limits, stiction and back-EMF speed droop. This module
models those as a per-wheel first-order lag + accel clamp + deadzone + droop, with per-episode
parameter randomization so a learned policy can compensate (self-learning drive).

Additive and reversible: MecanumMuJoCoDriver.motor_model defaults to None (ideal direct drive).
When set, both the wheel visual ctrl AND the roller traction use the lagged actual speed.
Only numpy required.

Real-data provenance (deploy/s1_hal/params.py, DJI EP official = S1 base platform):
  motor M3508I brushless FOC, 1000 rpm / 0.25 N m / 19 W (official); wheel radius 0.05754 m
  (cad_sim). max_rad_s=18 ~= 172 rpm wheel ~= 1.0 m/s, a conservative sim envelope; the
  motor-side 1000 rpm maps through a gearbox ratio that is flagged estimated pending bench.
  tau=0.05 s and max_accel=80 rad/s^2 are engineering estimates of the FOC speed loop +
  torque/inertia limit, to be bench-verified (see CALIBRATION.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MotorConfig:
    enable: bool = False
    dt: float = 0.002            # sim timestep (s)
    tau: float = 0.05            # electromechanical time constant (s)
    max_rad_s: float = 18.0      # speed cap
    max_accel: float = 80.0      # torque-limited angular accel (rad/s^2)
    deadzone: float = 0.20       # stiction band (rad/s)
    bemf_droop: float = 0.05     # fractional speed droop at full speed (load proxy)
    jitter: bool = True          # per-episode parameter randomization (DR)


class MotorModel:
    """Per-wheel motor state; call update(w_targets) once per sim step."""

    def __init__(self, cfg: MotorConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or MotorConfig()
        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(4, dtype=np.float64)
        self.randomize()

    def randomize(self) -> None:
        c = self.cfg
        j = c.jitter

        def u(a: float, b: float) -> float:
            return float(self.rng.uniform(a, b)) if j else 1.0

        self.tau = c.tau * u(0.7, 1.4)
        self.max_accel = c.max_accel * u(0.7, 1.3)
        self.deadzone = c.deadzone * u(0.5, 1.5)
        self.droop = c.bemf_droop * u(0.5, 1.5)
        self.w = np.zeros(4, dtype=np.float64)

    def update(self, w_targets) -> np.ndarray:
        c = self.cfg
        dt = c.dt
        tgt = np.clip(np.asarray(w_targets, dtype=np.float64), -c.max_rad_s, c.max_rad_s)
        # Stiction deadzone applies to the COMMAND, not the integrated state (zeroing the
        # state each step would trap the ramp below the per-step accel increment forever).
        tgt = np.where(np.abs(tgt) < self.deadzone, 0.0, tgt)
        # Back-EMF / load droop is a steady-state effect on the effective command, not a
        # per-step multiplicative decay on the state (that would accumulate into a large error).
        tgt = tgt * (1.0 - self.droop * np.abs(tgt) / c.max_rad_s)
        # First-order electromechanical lag toward the commanded speed.
        w_new = self.w + (tgt - self.w) * (dt / max(self.tau, 1e-4))
        # Torque limit -> clamp angular acceleration.
        dw = np.clip(w_new - self.w, -self.max_accel * dt, self.max_accel * dt)
        w_new = self.w + dw
        self.w = w_new
        return w_new.copy()

    def step_response(self, w_cmd: float, steps: int = 250) -> np.ndarray:
        """One-off probe helper: actual speed trace for a constant command."""
        self.w = np.zeros(4, dtype=np.float64)
        trace = []
        for _ in range(steps):
            trace.append(float(self.update(np.full(4, w_cmd))[0]))
        return np.asarray(trace)


__all__ = ["MotorConfig", "MotorModel"]
