"""robomaster.gimbal_track -- Stage C moving-target gimbal tracking (placeholder registration)."""

from __future__ import annotations

from ...registry import register
from ..common.assets import ROBOMASTER_ASSETS

register(
    id="robomaster.gimbal_track",
    assets=ROBOMASTER_ASSETS,
    description="RoboMaster S1 gimbal moving-target tracking (yaw+pitch, low-dim teacher + vision student)",
    tags=("robomaster", "gimbal", "tracking"),
)