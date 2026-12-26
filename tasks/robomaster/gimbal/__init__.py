"""robomaster.gimbal -- Stage A gimbal static-target pointing task."""

from __future__ import annotations

from ...registry import register
from ..common.assets import ROBOMASTER_ASSETS

register(
    id="robomaster.gimbal",
    assets=ROBOMASTER_ASSETS,
    description="RoboMaster S1 gimbal yaw/pitch pointing to random static 3D targets (chassis parked, 2-axis gimbal position control)",
    tags=("robomaster", "gimbal", "pointing", "stage_a"),
)
