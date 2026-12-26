"""RealFirstDriveProfile: conservative first-pass safety envelope for the S1.

This profile sits ON TOP of the existing SafetyLayer (it supplies the limits the
SafetyLayer clamps against). It is deliberately narrower than the real hardware
maximums so the first bench / small-field run cannot command an aggressive pose
or speed.

Envelope (first drive, bench-verify before widening):
  Chassis
    vx  forward/back  <= 1.0 m/s
    vy  lateral       <= 1.0 m/s
    wz  rotation      <= 120 deg/s
  Gimbal (canonical frame: yaw CCW+, pitch DOWN+)
    yaw   <= ±250 deg
    pitch up <= 35 deg, down <= 20 deg   (DJI reports pitch UP positive)
    gimbal rate <= 120 deg/s

Sign conversion (must be verified on the stand, see docs/07):
  The DJI gimbal reports pitch UP positive; the HAL canonical frame uses pitch
  DOWN positive. The two are related by:
      canonical_pitch = -dji_pitch
  The real controllable DJI range -20 ~ +35 deg (up+) maps to the canonical
  (down+) range [-35, +20] deg. The first-drive profile keeps the conservative
  down-20 bound and does NOT open the pitch beyond the real controllable range.

No fire/blaster command exists anywhere in this package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .safety import SafetyConfig, SafetyLayer
from .types import (
    CONTROL_DT,
    ChassisLimits,
    GimbalLimits,
)

# ── First-drive envelope numbers (bench-verify before widening) ──────────────────────
CHASSIS_VX_MAX_MPS = 1.0          # m/s, forward and backward
CHASSIS_VY_MAX_MPS = 1.0          # m/s, lateral
CHASSIS_WZ_MAX_DEG_S = 120.0      # deg/s, rotation

GIMBAL_YAW_MAX_DEG = 250.0        # deg, ±
GIMBAL_PITCH_UP_DEG = 35.0        # deg, DJI up-positive upper bound
GIMBAL_PITCH_DOWN_DEG = 20.0      # deg, conservative down bound (canonical +)
GIMBAL_RATE_MAX_DEG_S = 120.0     # deg/s, both axes

# Real hardware reference maximums (DJI S1 specs) — NOT the first-drive envelope.
REAL_CHASSIS_MAX_FWD_MPS = 3.5
REAL_CHASSIS_MAX_BACK_MPS = 2.5
REAL_CHASSIS_MAX_SIDE_MPS = 2.8
REAL_CHASSIS_MAX_ROT_DEG_S = 600.0
REAL_GIMBAL_MAX_RATE_DEG_S = 540.0


@dataclass(frozen=True)
class RealFirstDriveProfile:
    """First-pass conservative limits handed to the SafetyLayer."""

    chassis: ChassisLimits
    gimbal: GimbalLimits

    @classmethod
    def official_first_drive(cls) -> "RealFirstDriveProfile":
        """Build the default first-drive envelope.

        Gimbal pitch is expressed in the canonical DOWN-positive frame:
          up 35 deg  -> pitch_min = -35 deg
          down 20 deg -> pitch_max = +20 deg
        """
        chassis = ChassisLimits(
            vx_min=-CHASSIS_VX_MAX_MPS,
            vx_max=CHASSIS_VX_MAX_MPS,
            vy_limit=CHASSIS_VY_MAX_MPS,
            wz_limit=math.radians(CHASSIS_WZ_MAX_DEG_S),
        )
        gimbal = GimbalLimits(
            yaw_limit_rad=math.radians(GIMBAL_YAW_MAX_DEG),
            pitch_min_rad=math.radians(-GIMBAL_PITCH_UP_DEG),
            pitch_max_rad=math.radians(GIMBAL_PITCH_DOWN_DEG),
            max_rate_rad_s=math.radians(GIMBAL_RATE_MAX_DEG_S),
            max_step_rad=math.radians(GIMBAL_RATE_MAX_DEG_S) * CONTROL_DT,
        )
        return cls(chassis=chassis, gimbal=gimbal)

    def build_safety(self, cfg: SafetyConfig | None = None) -> SafetyLayer:
        """Return a SafetyLayer pre-loaded with this first-drive envelope."""
        return SafetyLayer(self.chassis, self.gimbal, cfg)

    def describe(self) -> dict:
        """Human-readable envelope description (for reports / docs)."""
        return {
            "chassis": {
                "vx_max_mps": CHASSIS_VX_MAX_MPS,
                "vy_max_mps": CHASSIS_VY_MAX_MPS,
                "wz_max_deg_s": CHASSIS_WZ_MAX_DEG_S,
            },
            "gimbal": {
                "yaw_limit_deg": GIMBAL_YAW_MAX_DEG,
                "pitch_up_deg": GIMBAL_PITCH_UP_DEG,
                "pitch_down_deg": GIMBAL_PITCH_DOWN_DEG,
                "pitch_canonical_range_deg": [-GIMBAL_PITCH_UP_DEG, GIMBAL_PITCH_DOWN_DEG],
                "max_rate_deg_s": GIMBAL_RATE_MAX_DEG_S,
            },
            "real_max_reference": {
                "chassis_fwd_mps": REAL_CHASSIS_MAX_FWD_MPS,
                "chassis_back_mps": REAL_CHASSIS_MAX_BACK_MPS,
                "chassis_side_mps": REAL_CHASSIS_MAX_SIDE_MPS,
                "chassis_rot_deg_s": REAL_CHASSIS_MAX_ROT_DEG_S,
                "gimbal_rate_deg_s": REAL_GIMBAL_MAX_RATE_DEG_S,
            },
            "note": "First-drive envelope only; real hardware maximums listed for reference. "
                    "Pitch sign (DJI up+ vs HAL down+) must be verified on the stand.",
        }


def dji_up_positive_to_canonical(dji_pitch_deg: float) -> float:
    """Convert a DJI pitch value (UP positive) to the HAL canonical frame (DOWN positive).

    Canonical pitch = - DJI pitch. This sign is a calibrated constant; do not assume
    it before the bench stand test (see docs/07, the gimbal six-axis sign calibration).
    """
    return -dji_pitch_deg


__all__ = [
    "RealFirstDriveProfile",
    "CHASSIS_VX_MAX_MPS", "CHASSIS_VY_MAX_MPS", "CHASSIS_WZ_MAX_DEG_S",
    "GIMBAL_YAW_MAX_DEG", "GIMBAL_PITCH_UP_DEG", "GIMBAL_PITCH_DOWN_DEG",
    "GIMBAL_RATE_MAX_DEG_S", "dji_up_positive_to_canonical",
]
