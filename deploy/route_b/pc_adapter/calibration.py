"""Stick-gain calibration for route B (SBus bridge).

WHY THIS EXISTS
---------------
The S1 SBus link has NO feedback, and the mapping from stick deflection to actual chassis
velocity is NOT published: ch5 only selects a discrete speed tier (slow / medium / fast).
The bridge therefore cannot know how fast the robot will actually go. Before this module
the bridge silently assumed "full stick deflection == BridgeLimits.vx_max", i.e. it
assumed a gain that nobody measured. On a real car that is an unknown speed, not a
conservative one.

This module makes the unknown explicit:
  * a `StickCalibration` holds the MEASURED full-deflection gains per ch5 speed tier;
  * `calibrated` is False until every tier has positive finite gains AND a measurement
    record (`measured_on`) is filled in;
  * the bridge uses the gains when they are present, and reports `calibrated=False`
    otherwise so the preflight can refuse a first drive.

BENCH PROCEDURE (wheels off the ground first, then a marked 1 m ground run)
---------------------------------------------------------------------------
  1. Suspend the car. For each ch5 tier, command full deflection on ONE axis at a time
     and read the wheel speed with an external tachometer / phone camera. Convert to
     body twist: vx = w * r (r = 0.050 m official wheel radius, measure it with calipers).
  2. Repeat on the ground with a 1 m marked straight run at full deflection and a
     stopwatch: vx_m_s = 1.0 / t. Do the same for strafing (vy) and for a 360 deg
     turn (wz_rad_s = 2*pi / t).
  3. Gimbal: full deflection on ch3 / ch4, time a 60 deg move:
     rate_rad_s = (pi/3) / t.
  4. Fill the three tiers below, set `measured_on` to the date + car serial, and only
     then let the preflight pass.

Nothing in this file touches hardware.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SpeedTierGain:
    """Measured full-deflection gains for one ch5 speed tier (all strictly positive)."""

    vx_m_s: float
    vy_m_s: float
    wz_rad_s: float
    pitch_rate_rad_s: float
    yaw_rate_rad_s: float

    def is_valid(self) -> bool:
        vals = (self.vx_m_s, self.vy_m_s, self.wz_rad_s,
                self.pitch_rate_rad_s, self.yaw_rate_rad_s)
        return all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0 for v in vals)


@dataclass(frozen=True)
class StickCalibration:
    """Per-tier stick gains + provenance. `measured_on` empty => NOT calibrated."""

    tiers: tuple[SpeedTierGain, SpeedTierGain, SpeedTierGain]
    measured_on: str = ""
    measured_by: str = ""
    notes: str = ""

    @property
    def calibrated(self) -> bool:
        return bool(self.measured_on.strip()) and all(t.is_valid() for t in self.tiers)

    def tier(self, level: int) -> SpeedTierGain:
        lv = max(0, min(2, int(level)))
        return self.tiers[lv]

    def problems(self) -> list[str]:
        out: list[str] = []
        if not self.measured_on.strip():
            out.append("measured_on is empty: no bench measurement recorded")
        for i, t in enumerate(self.tiers):
            if not t.is_valid():
                out.append(f"tier {i} has a non-positive or non-finite gain: {t}")
        return out

    # ── persistence ────────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        d = asdict(self)
        d["tiers"] = [asdict(t) for t in self.tiers]
        d["calibrated"] = self.calibrated
        return d

    @classmethod
    def from_dict(cls, d: dict) -> StickCalibration:
        tiers = tuple(SpeedTierGain(**t) for t in d["tiers"])
        if len(tiers) != 3:
            raise ValueError(f"expected 3 speed tiers, got {len(tiers)}")
        return cls(
            tiers=tiers,  # type: ignore[arg-type]
            measured_on=str(d.get("measured_on", "")),
            measured_by=str(d.get("measured_by", "")),
            notes=str(d.get("notes", "")),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> StickCalibration:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def uncalibrated_template() -> StickCalibration:
    """A deliberately invalid calibration, so nobody can ship a silent placeholder.

    Every gain is 0.0 and `measured_on` is empty, so `calibrated` is False and the bridge
    refuses to arm in strict mode. Replace the gains with bench numbers before use.
    """
    zero = SpeedTierGain(0.0, 0.0, 0.0, 0.0, 0.0)
    return StickCalibration(
        tiers=(zero, zero, zero),
        measured_on="",
        measured_by="",
        notes="TEMPLATE - not measured. Fill from the bench procedure in this module.",
    )


__all__ = ["SpeedTierGain", "StickCalibration", "uncalibrated_template"]
